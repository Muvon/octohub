use super::credentials::{apply_change, decode_error, decode_fields, encode_fields, Credential, CredentialChange};
use super::{
	decode_auto_map, encode_allowed_models, encode_auto_map, encode_json_column, generate_api_key, make_key_hint,
	now_unix, ApiKey, ChainLink, ListFilter, Storage, StoredCompletion, StoredEmbedding, StoredEvaluation, StoredMedia,
	TimeBucket, UsageRow, TERMINAL_MEDIA_STATUSES_SQL,
};
use anyhow::{Context, Result};
use postgres::NoTls;
use r2d2_postgres::PostgresConnectionManager;
use std::collections::HashMap;

/// PostgreSQL-backed storage implementation
pub struct PostgresStorage {
	pool: r2d2::Pool<PostgresConnectionManager<NoTls>>,
}

impl PostgresStorage {
	/// Create a new PostgreSQL storage, initializing the schema
	pub fn new(url: &str) -> Result<Self> {
		let manager = PostgresConnectionManager::new(url.parse().context("Invalid PostgreSQL DSN")?, NoTls);
		let pool = r2d2::Pool::builder()
			.max_size(10)
			.build(manager)
			.context("Failed to create PostgreSQL connection pool")?;
		let storage = Self { pool };
		storage.init_schema()?;
		Ok(storage)
	}

	fn init_schema(&self) -> Result<()> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		client.batch_execute(
			"CREATE TABLE IF NOT EXISTS api_keys (
                id BIGSERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                key TEXT NOT NULL UNIQUE,
                key_hint TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                allowed_models JSONB,
                owner TEXT,
                owner_concurrency INTEGER,
                created_at BIGINT NOT NULL
            );
            ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS allowed_models JSONB;
            ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS owner TEXT;
            ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS expires_at BIGINT;
            ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS owner_concurrency INTEGER;
            CREATE INDEX IF NOT EXISTS idx_api_keys_key ON api_keys(key);
            CREATE INDEX IF NOT EXISTS idx_api_keys_status ON api_keys(status);

            CREATE TABLE IF NOT EXISTS completions (
                id TEXT PRIMARY KEY,
                api_key_id BIGINT NOT NULL REFERENCES api_keys(id),
                session_id TEXT NOT NULL,
                previous_completion_id TEXT,
                input_model TEXT NOT NULL,
                resolved_model TEXT NOT NULL,
                provider TEXT NOT NULL,
                input JSONB NOT NULL,
                output JSONB NOT NULL,
                instructions TEXT,
                exchange JSONB NOT NULL,
                usage JSONB NOT NULL,
                created_at BIGINT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_completions_api_key ON completions(api_key_id);
            CREATE INDEX IF NOT EXISTS idx_completions_session ON completions(session_id);
            CREATE INDEX IF NOT EXISTS idx_completions_previous ON completions(previous_completion_id);
            CREATE INDEX IF NOT EXISTS idx_completions_created ON completions(created_at);

            CREATE TABLE IF NOT EXISTS embeddings (
                id TEXT PRIMARY KEY,
                api_key_id BIGINT NOT NULL REFERENCES api_keys(id),
                input_model TEXT NOT NULL,
                resolved_model TEXT NOT NULL,
                provider TEXT NOT NULL,
                input JSONB NOT NULL,
                usage JSONB NOT NULL,
                created_at BIGINT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_embeddings_api_key ON embeddings(api_key_id);
            CREATE INDEX IF NOT EXISTS idx_embeddings_created ON embeddings(created_at);

            CREATE TABLE IF NOT EXISTS evaluations (
                id TEXT PRIMARY KEY,
                api_key_id BIGINT NOT NULL REFERENCES api_keys(id),
                input_model TEXT NOT NULL,
                resolved_model TEXT NOT NULL,
                provider TEXT NOT NULL,
                request JSONB NOT NULL,
                answers JSONB NOT NULL,
                usage JSONB NOT NULL,
                created_at BIGINT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_evaluations_api_key ON evaluations(api_key_id);
            CREATE INDEX IF NOT EXISTS idx_evaluations_created ON evaluations(created_at);

            CREATE TABLE IF NOT EXISTS media (
                id TEXT PRIMARY KEY,
                api_key_id BIGINT NOT NULL REFERENCES api_keys(id),
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                input_model TEXT NOT NULL,
                resolved_model TEXT NOT NULL,
                provider TEXT NOT NULL,
                request JSONB NOT NULL,
                handle JSONB,
                result JSONB,
                usage JSONB,
                warnings JSONB,
                error JSONB,
                created_at BIGINT NOT NULL,
                completed_at BIGINT
            );
            CREATE INDEX IF NOT EXISTS idx_media_api_key ON media(api_key_id);
            CREATE INDEX IF NOT EXISTS idx_media_created ON media(created_at);
            CREATE INDEX IF NOT EXISTS idx_media_status ON media(status);

            CREATE TABLE IF NOT EXISTS owner_credentials (
                owner TEXT NOT NULL,
                provider TEXT NOT NULL,
                secret TEXT NOT NULL,
                key_hint TEXT NOT NULL,
                position BIGINT NOT NULL,
                created_at BIGINT NOT NULL,
                last_used_at BIGINT,
                last_error_at BIGINT,
                last_error_status BIGINT,
                last_error_message TEXT,
                PRIMARY KEY (owner, provider)
            );
            -- A row from before access methods holds a plain API key.
            ALTER TABLE owner_credentials ADD COLUMN IF NOT EXISTS method TEXT NOT NULL DEFAULT 'api';
            ALTER TABLE owner_credentials ADD COLUMN IF NOT EXISTS fields TEXT;

            CREATE TABLE IF NOT EXISTS owner_auto_models (
                owner TEXT PRIMARY KEY,
                map JSONB NOT NULL,
                updated_at BIGINT NOT NULL
            );",
		)?;
		Ok(())
	}
}

/// Build WHERE clause with numbered placeholders ($1, $2, ...) for PostgreSQL.
/// Returns (clause, params, next_param_index).
fn build_filter(
	key_ids: &[i64],
	since: Option<u64>,
	until: Option<u64>,
) -> (String, Vec<Box<dyn postgres::types::ToSql + Sync>>, usize) {
	let mut conditions: Vec<String> = Vec::new();
	let mut params: Vec<Box<dyn postgres::types::ToSql + Sync>> = Vec::new();
	let mut idx = 1usize;

	if !key_ids.is_empty() {
		let placeholders: Vec<String> = key_ids
			.iter()
			.map(|_| {
				let p = format!("${}", idx);
				idx += 1;
				p
			})
			.collect();
		conditions.push(format!("api_key_id IN ({})", placeholders.join(", ")));
		for &kid in key_ids {
			params.push(Box::new(kid));
		}
	}

	if let Some(s) = since {
		conditions.push(format!("created_at >= ${}", idx));
		params.push(Box::new(s as i64));
		idx += 1;
	}

	if let Some(u) = until {
		conditions.push(format!("created_at <= ${}", idx));
		params.push(Box::new(u as i64));
		idx += 1;
	}

	let clause = if conditions.is_empty() {
		String::new()
	} else {
		format!(" WHERE {}", conditions.join(" AND "))
	};

	(clause, params, idx)
}

/// Read an `ApiKey` without exposing the `key` column.
fn read_api_key_masked(row: &postgres::Row) -> Result<ApiKey> {
	let policy: Option<serde_json::Value> = row.try_get("allowed_models")?;
	Ok(ApiKey {
		id: row.get("id"),
		name: row.get("name"),
		key: String::new(),
		key_hint: row.get("key_hint"),
		status: row.get("status"),
		allowed_models: policy
			.map(serde_json::from_value)
			.transpose()
			.context("invalid api_keys.allowed_models")?,
		owner: row.get("owner"),
		owner_concurrency: row.get::<_, Option<i32>>("owner_concurrency").map(|v| v as u32),
		expires_at: row.get("expires_at"),
		created_at: row.get::<_, i64>("created_at") as u64,
	})
}

fn read_completion(row: &postgres::Row) -> StoredCompletion {
	StoredCompletion {
		id: row.get("id"),
		api_key_id: row.get("api_key_id"),
		session_id: row.get("session_id"),
		previous_completion_id: row.get("previous_completion_id"),
		input_model: row.get("input_model"),
		resolved_model: row.get("resolved_model"),
		provider: row.get("provider"),
		input: row.get("input"),
		output: row.get("output"),
		instructions: row.get("instructions"),
		exchange: row.get("exchange"),
		usage: row.get("usage"),
		created_at: row.get::<_, i64>("created_at") as u64,
	}
}

fn read_chain_link(row: &postgres::Row) -> Result<ChainLink> {
	Ok(ChainLink {
		id: row.try_get("id")?,
		previous_completion_id: row.try_get("previous_completion_id")?,
		session_id: row.try_get("session_id")?,
		provider: row.try_get("provider")?,
		input: row.try_get("input")?,
		output: row.try_get("output")?,
		instructions: row.try_get("instructions")?,
	})
}

fn read_embedding(row: &postgres::Row) -> StoredEmbedding {
	StoredEmbedding {
		id: row.get("id"),
		api_key_id: row.get("api_key_id"),
		input_model: row.get("input_model"),
		resolved_model: row.get("resolved_model"),
		provider: row.get("provider"),
		input: row.get("input"),
		usage: row.get("usage"),
		created_at: row.get::<_, i64>("created_at") as u64,
	}
}

fn read_evaluation(row: &postgres::Row) -> StoredEvaluation {
	StoredEvaluation {
		id: row.get("id"),
		api_key_id: row.get("api_key_id"),
		input_model: row.get("input_model"),
		resolved_model: row.get("resolved_model"),
		provider: row.get("provider"),
		request: row.get("request"),
		answers: row.get("answers"),
		usage: row.get("usage"),
		created_at: row.get::<_, i64>("created_at") as u64,
	}
}

fn read_media(row: &postgres::Row) -> StoredMedia {
	StoredMedia {
		id: row.get("id"),
		api_key_id: row.get("api_key_id"),
		task: row.get("task"),
		status: row.get("status"),
		input_model: row.get("input_model"),
		resolved_model: row.get("resolved_model"),
		provider: row.get("provider"),
		request: row.get("request"),
		handle: row.get("handle"),
		result: row.get("result"),
		usage: row.get("usage"),
		warnings: row.get("warnings"),
		error: row.get("error"),
		created_at: row.get::<_, i64>("created_at") as u64,
		completed_at: row.get::<_, Option<i64>>("completed_at").map(|v| v as u64),
	}
}

fn effective_limit(limit: u32) -> i64 {
	if limit == 0 {
		50
	} else {
		limit.min(1000) as i64
	}
}

fn read_credentials(client: &mut impl postgres::GenericClient, owner: &str) -> Result<Vec<Credential>> {
	client
		.query(
			"SELECT provider, secret, key_hint, position, created_at, last_used_at,
         last_error_at, last_error_status, last_error_message, method, fields
         FROM owner_credentials WHERE owner = $1 ORDER BY position",
			&[&owner],
		)?
		.into_iter()
		.map(|row| {
			Ok(Credential {
				provider: row.try_get(0)?,
				secret: row.try_get(1)?,
				key_hint: row.try_get(2)?,
				position: row.try_get(3)?,
				created_at: row.try_get(4)?,
				last_used_at: row.try_get(5)?,
				last_error: decode_error(row.try_get(6)?, row.try_get(7)?, row.try_get(8)?)?,
				method: row.try_get(9)?,
				fields: decode_fields(row.try_get(10)?)?,
			})
		})
		.collect()
}

struct RenewalLock {
	client: r2d2::PooledConnection<PostgresConnectionManager<NoTls>>,
	owner: String,
}

impl Drop for RenewalLock {
	fn drop(&mut self) {
		let released = self.client.execute(
			"SELECT pg_advisory_unlock(hashtextextended('octohub:renew:' || $1, 0))",
			&[&self.owner],
		);
		if released.is_err() {
			tracing::warn!("Releasing a session renewal lock failed; it ends with its connection");
		}
	}
}

impl Storage for PostgresStorage {
	fn has_credentials(&self) -> Result<bool> {
		Ok(self
			.pool
			.get()?
			.query_one("SELECT EXISTS(SELECT 1 FROM owner_credentials)", &[])?
			.try_get(0)?)
	}
	fn owner_credentials(&self, owner: &str) -> Result<Vec<Credential>> {
		read_credentials(&mut *self.pool.get()?, owner)
	}
	fn lock_session_renewal(&self, owner: &str) -> Result<Box<dyn Send>> {
		let mut client = self.pool.get()?;
		client.execute(
			"SELECT pg_advisory_lock(hashtextextended('octohub:renew:' || $1, 0))",
			&[&owner],
		)?;
		Ok(Box::new(RenewalLock {
			client,
			owner: owner.to_owned(),
		}))
	}
	fn update_credentials(&self, owner: &str, change: CredentialChange) -> Result<Vec<Credential>> {
		let mut client = self.pool.get()?;
		let mut tx = client.transaction()?;
		// Serialize insertion as well as updates, including owners without any rows yet.
		tx.batch_execute("LOCK TABLE owner_credentials IN SHARE ROW EXCLUSIVE MODE")?;
		let mut rows = read_credentials(&mut tx, owner)?;
		apply_change(&mut rows, change)?;
		tx.execute("DELETE FROM owner_credentials WHERE owner = $1", &[&owner])?;
		for row in &rows {
			tx.execute(
				"INSERT INTO owner_credentials (owner, provider, secret, key_hint, position, created_at,
                 last_used_at, last_error_at, last_error_status, last_error_message, method, fields)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)",
				&[
					&owner,
					&row.provider,
					&row.secret,
					&row.key_hint,
					&row.position,
					&row.created_at,
					&row.last_used_at,
					&row.last_error.as_ref().map(|e| e.at),
					&row.last_error.as_ref().map(|e| i64::from(e.status)),
					&row.last_error.as_ref().map(|e| &e.message),
					&row.method,
					&encode_fields(&row.fields)?,
				],
			)?;
		}
		tx.commit()?;
		Ok(rows)
	}

	fn create_api_key(
		&self,
		name: &str,
		allowed_models: Option<&[String]>,
		owner: Option<&str>,
		owner_concurrency: Option<u32>,
		expires_at: Option<i64>,
	) -> Result<ApiKey> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let key = generate_api_key();
		let key_hint = make_key_hint(&super::issued_key(0, key.clone(), expires_at));
		let now = now_unix() as i64;
		// Encoded as text and cast to jsonb in SQL — keeps the binding type
		// uniform with the other backends instead of two parallel code paths.
		let allowed_models_json = encode_allowed_models(allowed_models);
		let concurrency_i32 = owner_concurrency
			.map(i32::try_from)
			.transpose()
			.context("owner_concurrency exceeds PostgreSQL integer range")?;

		let row = client.query_one(
			"INSERT INTO api_keys (name, key, key_hint, status, allowed_models, owner, owner_concurrency, created_at, expires_at)
             VALUES ($1, $2, $3, 'active', $4::text::jsonb, $5, $6, $7, $8) RETURNING id",
			&[
				&name,
				&key,
				&key_hint,
				&allowed_models_json,
				&owner,
				&concurrency_i32,
				&now,
				&expires_at,
			],
		)?;
		let id: i64 = row.get(0);

		Ok(ApiKey {
			id,
			name: name.to_string(),
			key: super::issued_key(id, key, expires_at),
			key_hint,
			status: "active".to_string(),
			allowed_models: allowed_models.map(|m| m.to_vec()),
			owner: owner.map(str::to_string),
			owner_concurrency,
			expires_at,
			created_at: now as u64,
		})
	}

	fn list_api_keys(&self) -> Result<Vec<ApiKey>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let rows = client.query(
			"SELECT id, name, key_hint, status, allowed_models, owner, owner_concurrency, created_at, expires_at \
             FROM api_keys ORDER BY id",
			&[],
		)?;
		rows.iter().map(read_api_key_masked).collect()
	}

	fn get_api_key(&self, id: i64) -> Result<Option<ApiKey>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let rows = client.query(
			"SELECT id, name, key_hint, status, allowed_models, owner, owner_concurrency, created_at, expires_at \
             FROM api_keys WHERE id = $1",
			&[&id],
		)?;
		rows.first().map(read_api_key_masked).transpose()
	}

	fn revoke_api_key(&self, id: i64) -> Result<bool> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let affected = client.execute(
			"UPDATE api_keys SET status = 'revoked' WHERE id = $1 AND status = 'active'",
			&[&id],
		)?;
		Ok(affected > 0)
	}

	fn update_api_key_models(&self, id: i64, allowed_models: Option<&[String]>) -> Result<bool> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		// Text-encoded + ::jsonb cast, same shape as create_api_key.
		let allowed_models_json = encode_allowed_models(allowed_models);
		let affected = client.execute(
			"UPDATE api_keys SET allowed_models = $1::text::jsonb WHERE id = $2 AND status = 'active'",
			&[&allowed_models_json, &id],
		)?;
		Ok(affected > 0)
	}

	fn update_api_key_owner(&self, id: i64, owner: Option<&str>, owner_concurrency: Option<u32>) -> Result<bool> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let concurrency_i32 = owner_concurrency
			.map(i32::try_from)
			.transpose()
			.context("owner_concurrency exceeds PostgreSQL integer range")?;
		let affected = client.execute(
			"UPDATE api_keys SET owner = $1, owner_concurrency = $2 WHERE id = $3 AND status = 'active'",
			&[&owner, &concurrency_i32, &id],
		)?;
		Ok(affected > 0)
	}

	fn get_owner_auto_map(&self, owner: &str) -> Result<Option<std::collections::HashMap<String, String>>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let rows = client.query("SELECT map::text FROM owner_auto_models WHERE owner = $1", &[&owner])?;
		Ok(decode_auto_map(rows.first().map(|r| r.get::<_, String>(0))))
	}

	fn set_owner_auto_map(&self, owner: &str, map: Option<&std::collections::HashMap<String, String>>) -> Result<()> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		match map.filter(|m| !m.is_empty()) {
			Some(m) => {
				let json = encode_auto_map(m);
				let now = now_unix() as i64;
				client.execute(
					"INSERT INTO owner_auto_models (owner, map, updated_at) VALUES ($1, $2::text::jsonb, $3) \
                     ON CONFLICT (owner) DO UPDATE SET map = EXCLUDED.map, updated_at = EXCLUDED.updated_at",
					&[&owner, &json, &now],
				)?;
			}
			None => {
				client.execute("DELETE FROM owner_auto_models WHERE owner = $1", &[&owner])?;
			}
		}
		Ok(())
	}

	fn get_api_key_by_key(&self, key: &str) -> Result<Option<ApiKey>> {
		let Some(lookup) = super::KeyLookup::parse(key) else {
			return Ok(None);
		};
		let (raw, id) = lookup.selectors();

		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let rows = client.query(
			"SELECT id, name, key, key_hint, status, allowed_models, owner, owner_concurrency, created_at, expires_at \
             FROM api_keys WHERE (key = $1 AND expires_at IS NULL) OR (id = $2 AND expires_at > EXTRACT(EPOCH FROM clock_timestamp()))",
			&[&raw,&id],
		)?;
		let row = rows
			.first()
			.map(|r| -> Result<_> {
				let mut key = read_api_key_masked(r)?;
				key.key = r.try_get("key")?;
				Ok(key)
			})
			.transpose()?;
		Ok(lookup.verify(row, key))
	}

	fn store_completion(&self, completion: &StoredCompletion) -> Result<()> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let created_at = completion.created_at as i64;
		client.execute(
            "INSERT INTO completions (id, api_key_id, session_id, previous_completion_id, input_model, resolved_model, provider, input, output, instructions, exchange, usage, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)",
            &[
                &completion.id,
                &completion.api_key_id,
                &completion.session_id,
                &completion.previous_completion_id,
                &completion.input_model,
                &completion.resolved_model,
                &completion.provider,
                &completion.input,
                &completion.output,
                &completion.instructions,
                &completion.exchange,
                &completion.usage,
                &created_at,
            ],
        )?;
		Ok(())
	}

	fn get_completion(&self, id: &str) -> Result<Option<StoredCompletion>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let rows = client.query("SELECT * FROM completions WHERE id = $1", &[&id])?;
		Ok(rows.first().map(read_completion))
	}

	fn walk_chain(&self, id: &str) -> Result<Vec<ChainLink>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		// Single recursive CTE — one round-trip regardless of chain depth. Ordered by
		// walk depth, not created_at: two links stored in the same second would
		// otherwise replay in either order. The recursion carries ids only and the
		// replay columns are joined once at the end, so `exchange` is never read
		// (see `ChainLink`).
		let rows = client.query(
			"WITH RECURSIVE chain (id, previous_completion_id, depth) AS (\
			   SELECT id, previous_completion_id, 0 FROM completions WHERE id = $1 \
			   UNION ALL \
			   SELECT c.id, c.previous_completion_id, chain.depth + 1 FROM completions c \
			   JOIN chain ON c.id = chain.previous_completion_id \
			 ) \
			 SELECT c.id, c.previous_completion_id, c.session_id, c.provider, c.input, c.output, c.instructions \
			 FROM chain JOIN completions c ON c.id = chain.id ORDER BY chain.depth DESC",
			&[&id],
		)?;
		super::complete_chain(rows.iter().map(read_chain_link).collect::<Result<_>>()?)
	}

	fn list_completions(&self, filter: &ListFilter) -> Result<Vec<StoredCompletion>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let (where_clause, mut params, mut idx) = build_filter(&filter.key_ids, filter.since, filter.until);

		let limit = effective_limit(filter.limit);
		let offset = filter.offset as i64;

		let sql = format!(
			"SELECT * FROM completions{} ORDER BY created_at DESC LIMIT ${} OFFSET ${}",
			where_clause,
			idx,
			idx + 1
		);
		idx += 2;
		let _ = idx; // suppress unused warning

		params.push(Box::new(limit));
		params.push(Box::new(offset));

		let param_refs: Vec<&(dyn postgres::types::ToSql + Sync)> = params.iter().map(|p| p.as_ref()).collect();
		let rows = client.query(&sql, &param_refs)?;
		Ok(rows.iter().map(read_completion).collect())
	}

	fn store_embedding(&self, embedding: &StoredEmbedding) -> Result<()> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let created_at = embedding.created_at as i64;
		client.execute(
			"INSERT INTO embeddings (id, api_key_id, input_model, resolved_model, provider, input, usage, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
			&[
				&embedding.id,
				&embedding.api_key_id,
				&embedding.input_model,
				&embedding.resolved_model,
				&embedding.provider,
				&embedding.input,
				&embedding.usage,
				&created_at,
			],
		)?;
		Ok(())
	}

	fn list_embeddings(&self, filter: &ListFilter) -> Result<Vec<StoredEmbedding>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let (where_clause, mut params, mut idx) = build_filter(&filter.key_ids, filter.since, filter.until);

		let limit = effective_limit(filter.limit);
		let offset = filter.offset as i64;

		let sql = format!(
			"SELECT * FROM embeddings{} ORDER BY created_at DESC LIMIT ${} OFFSET ${}",
			where_clause,
			idx,
			idx + 1
		);
		idx += 2;
		let _ = idx;

		params.push(Box::new(limit));
		params.push(Box::new(offset));

		let param_refs: Vec<&(dyn postgres::types::ToSql + Sync)> = params.iter().map(|p| p.as_ref()).collect();
		let rows = client.query(&sql, &param_refs)?;
		Ok(rows.iter().map(read_embedding).collect())
	}

	fn store_evaluation(&self, evaluation: &StoredEvaluation) -> Result<()> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let created_at = evaluation.created_at as i64;
		client.execute(
            "INSERT INTO evaluations (id, api_key_id, input_model, resolved_model, provider, request, answers, usage, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
            &[
                &evaluation.id,
                &evaluation.api_key_id,
                &evaluation.input_model,
                &evaluation.resolved_model,
                &evaluation.provider,
                &evaluation.request,
                &evaluation.answers,
                &evaluation.usage,
                &created_at,
            ],
        )?;
		Ok(())
	}

	fn list_evaluations(&self, filter: &ListFilter) -> Result<Vec<StoredEvaluation>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let (where_clause, mut params, idx) = build_filter(&filter.key_ids, filter.since, filter.until);

		let limit = effective_limit(filter.limit);
		let offset = filter.offset as i64;

		let sql = format!(
			"SELECT * FROM evaluations{} ORDER BY created_at DESC LIMIT ${} OFFSET ${}",
			where_clause,
			idx,
			idx + 1
		);

		params.push(Box::new(limit));
		params.push(Box::new(offset));

		let param_refs: Vec<&(dyn postgres::types::ToSql + Sync)> = params.iter().map(|p| p.as_ref()).collect();
		let rows = client.query(&sql, &param_refs)?;
		Ok(rows.iter().map(read_evaluation).collect())
	}

	fn store_media(&self, record: &StoredMedia) -> Result<()> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		// Text-encoded + ::jsonb casts, same shape as create_api_key. Going
		// through encode_json_column also collapses a JSON `null` payload onto
		// SQL NULL, which a direct jsonb binding would store as `'null'::jsonb`.
		let request = serde_json::to_string(&record.request)?;
		let handle = encode_json_column(record.handle.as_ref());
		let result = encode_json_column(record.result.as_ref());
		let usage = encode_json_column(record.usage.as_ref());
		let warnings = encode_json_column(record.warnings.as_ref());
		let error = encode_json_column(record.error.as_ref());
		let created_at = record.created_at as i64;
		let completed_at = record.completed_at.map(|v| v as i64);
		client.execute(
            "INSERT INTO media (id, api_key_id, task, status, input_model, resolved_model, provider, request, handle, result, usage, warnings, error, created_at, completed_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8::text::jsonb, $9::text::jsonb, $10::text::jsonb, $11::text::jsonb, $12::text::jsonb, $13::text::jsonb, $14, $15)",
            &[
                &record.id,
                &record.api_key_id,
                &record.task,
                &record.status,
                &record.input_model,
                &record.resolved_model,
                &record.provider,
                &request,
                &handle,
                &result,
                &usage,
                &warnings,
                &error,
                &created_at,
                &completed_at,
            ],
        )?;
		Ok(())
	}

	fn update_media(&self, record: &StoredMedia) -> Result<bool> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let handle = encode_json_column(record.handle.as_ref());
		let result = encode_json_column(record.result.as_ref());
		let usage = encode_json_column(record.usage.as_ref());
		let warnings = encode_json_column(record.warnings.as_ref());
		let error = encode_json_column(record.error.as_ref());
		let completed_at = record.completed_at.map(|v| v as i64);
		// Only the mutable half is written: identity, ownership and the
		// original request are immutable once the job has been submitted.
		// The status guard makes a terminal row write-once: billing reads
		// `succeeded` rows by `completed_at`, so a second writer (poll, sweep,
		// another instance) must not touch it.
		let updated = client.execute(
			&format!(
				"UPDATE media SET status = $1, handle = $2::text::jsonb, result = $3::text::jsonb, usage = $4::text::jsonb, \
                 warnings = $5::text::jsonb, error = $6::text::jsonb, completed_at = $7 \
                 WHERE id = $8 AND status NOT IN ({TERMINAL_MEDIA_STATUSES_SQL})"
			),
			&[
				&record.status,
				&handle,
				&result,
				&usage,
				&warnings,
				&error,
				&completed_at,
				&record.id,
			],
		)?;
		Ok(updated > 0)
	}

	fn list_stale_media(&self, created_before: u64, limit: u32) -> Result<Vec<StoredMedia>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let created_before = created_before as i64;
		let limit = i64::from(limit);
		let rows = client.query(
			&format!(
				"SELECT * FROM media WHERE status NOT IN ({TERMINAL_MEDIA_STATUSES_SQL}) \
                 AND handle IS NOT NULL AND created_at < $1 ORDER BY created_at ASC LIMIT $2"
			),
			&[&created_before, &limit],
		)?;
		Ok(rows.iter().map(read_media).collect())
	}

	fn get_media(&self, id: &str, api_key_id: i64) -> Result<Option<StoredMedia>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let rows = client.query(
			"SELECT * FROM media WHERE id = $1 AND api_key_id = $2",
			&[&id, &api_key_id],
		)?;
		Ok(rows.first().map(read_media))
	}

	fn list_media(&self, filter: &ListFilter) -> Result<Vec<StoredMedia>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;
		let (where_clause, mut params, mut idx) = build_filter(&filter.key_ids, filter.since, filter.until);

		let limit = effective_limit(filter.limit);
		let offset = filter.offset as i64;

		let sql = format!(
			"SELECT * FROM media{} ORDER BY created_at DESC LIMIT ${} OFFSET ${}",
			where_clause,
			idx,
			idx + 1
		);
		idx += 2;
		let _ = idx;

		params.push(Box::new(limit));
		params.push(Box::new(offset));

		let param_refs: Vec<&(dyn postgres::types::ToSql + Sync)> = params.iter().map(|p| p.as_ref()).collect();
		let rows = client.query(&sql, &param_refs)?;
		Ok(rows.iter().map(read_media).collect())
	}

	fn get_usage(
		&self,
		key_ids: &[i64],
		bucket: Option<TimeBucket>,
		since: Option<u64>,
		until: Option<u64>,
	) -> Result<Vec<UsageRow>> {
		let mut client = self.pool.get().context("PostgreSQL connection failed")?;

		let bucket_expr = match bucket {
			Some(TimeBucket::Hour) => "(created_at / 3600) * 3600",
			Some(TimeBucket::Day) => "(created_at / 86400) * 86400",
			Some(TimeBucket::Week) => "(created_at / 604800) * 604800",
			Some(TimeBucket::Month) => "(created_at / 2592000) * 2592000",
			None => "0::bigint",
		};

		let (where_clause, filter_params, _) = build_filter(key_ids, since, until);

		let compl_sql = format!(
			"SELECT api_key_id, {bucket} AS period, \
             COUNT(*) AS cnt, \
             COALESCE(SUM((usage->>'input_tokens')::bigint), 0)::bigint AS inp, \
             COALESCE(SUM((usage->>'output_tokens')::bigint), 0)::bigint AS outp, \
             COALESCE(SUM((usage->>'cost')::double precision), 0.0) AS cost \
             FROM completions{where_clause} \
             GROUP BY api_key_id, period",
			bucket = bucket_expr,
			where_clause = where_clause,
		);

		let emb_sql = format!(
			"SELECT api_key_id, {bucket} AS period, \
             COUNT(*) AS cnt, \
             COALESCE(SUM((usage->>'input_tokens')::bigint), 0)::bigint AS inp, \
             COALESCE(SUM((usage->>'cost')::double precision), 0.0) AS cost \
             FROM embeddings{where_clause} \
             GROUP BY api_key_id, period",
			bucket = bucket_expr,
			where_clause = where_clause,
		);

		let eval_sql = format!(
			"SELECT api_key_id, {bucket} AS period, \
             COUNT(*) AS cnt, \
             COALESCE(SUM((usage->>'input_tokens')::bigint), 0)::bigint AS inp, \
             COALESCE(SUM((usage->>'output_tokens')::bigint), 0)::bigint AS outp, \
             COALESCE(SUM((usage->>'cost')::double precision), 0.0) AS cost \
             FROM evaluations{where_clause} \
             GROUP BY api_key_id, period",
			bucket = bucket_expr,
			where_clause = where_clause,
		);

		// Media rows carry cost but no tokens; an unpriced row contributes
		// nothing rather than zero-filling the total.
		let media_sql = format!(
			"SELECT api_key_id, {bucket} AS period, \
             COUNT(*) AS cnt, \
             COALESCE(SUM((usage->>'cost')::double precision), 0.0) AS cost \
             FROM media{where_clause} \
             GROUP BY api_key_id, period",
			bucket = bucket_expr,
			where_clause = where_clause,
		);

		let param_refs: Vec<&(dyn postgres::types::ToSql + Sync)> = filter_params.iter().map(|p| p.as_ref()).collect();

		type BucketKey = (i64, u64);
		let mut usage_map: HashMap<BucketKey, UsageRow> = HashMap::new();

		// Completion stats
		let compl_rows = client.query(&compl_sql, &param_refs)?;
		for row in &compl_rows {
			let key_id: i64 = row.get("api_key_id");
			let period: i64 = row.get("period");
			let period = period as u64;
			let cnt: i64 = row.get("cnt");
			let inp: i64 = row.get("inp");
			let outp: i64 = row.get("outp");
			let cost: f64 = row.get("cost");

			let entry = usage_map.entry((key_id, period)).or_insert_with(|| UsageRow {
				period: if bucket.is_some() { Some(period) } else { None },
				key_id,
				key_name: String::new(),
				completions_count: 0,
				embeddings_count: 0,
				total_input_tokens: 0,
				total_output_tokens: 0,
				media_count: 0,
				evaluations_count: 0,
				total_cost: 0.0,
			});
			entry.completions_count = cnt as u64;
			entry.total_input_tokens += inp as u64;
			entry.total_output_tokens += outp as u64;
			entry.total_cost += cost;
		}

		// Embedding stats
		let emb_rows = client.query(&emb_sql, &param_refs)?;
		for row in &emb_rows {
			let key_id: i64 = row.get("api_key_id");
			let period: i64 = row.get("period");
			let period = period as u64;
			let cnt: i64 = row.get("cnt");
			let inp: i64 = row.get("inp");
			let cost: f64 = row.get("cost");

			let entry = usage_map.entry((key_id, period)).or_insert_with(|| UsageRow {
				period: if bucket.is_some() { Some(period) } else { None },
				key_id,
				key_name: String::new(),
				completions_count: 0,
				embeddings_count: 0,
				total_input_tokens: 0,
				total_output_tokens: 0,
				media_count: 0,
				evaluations_count: 0,
				total_cost: 0.0,
			});
			entry.embeddings_count = cnt as u64;
			entry.total_input_tokens += inp as u64;
			entry.total_cost += cost;
		}

		// Evaluation stats
		let eval_rows = client.query(&eval_sql, &param_refs)?;
		for row in &eval_rows {
			let key_id: i64 = row.get("api_key_id");
			let period: i64 = row.get("period");
			let period = period as u64;
			let cnt: i64 = row.get("cnt");
			let inp: i64 = row.get("inp");
			let outp: i64 = row.get("outp");
			let cost: f64 = row.get("cost");

			let entry = usage_map.entry((key_id, period)).or_insert_with(|| UsageRow {
				period: if bucket.is_some() { Some(period) } else { None },
				key_id,
				key_name: String::new(),
				completions_count: 0,
				embeddings_count: 0,
				total_input_tokens: 0,
				total_output_tokens: 0,
				media_count: 0,
				evaluations_count: 0,
				total_cost: 0.0,
			});
			entry.evaluations_count = cnt as u64;
			entry.total_input_tokens += inp as u64;
			entry.total_output_tokens += outp as u64;
			entry.total_cost += cost;
		}

		// Media stats
		let media_rows = client.query(&media_sql, &param_refs)?;
		for row in &media_rows {
			let key_id: i64 = row.get("api_key_id");
			let period: i64 = row.get("period");
			let period = period as u64;
			let cnt: i64 = row.get("cnt");
			let cost: f64 = row.get("cost");

			let entry = usage_map.entry((key_id, period)).or_insert_with(|| UsageRow {
				period: if bucket.is_some() { Some(period) } else { None },
				key_id,
				key_name: String::new(),
				completions_count: 0,
				embeddings_count: 0,
				total_input_tokens: 0,
				total_output_tokens: 0,
				media_count: 0,
				evaluations_count: 0,
				total_cost: 0.0,
			});
			entry.media_count = cnt as u64;
			entry.total_cost += cost;
		}

		// Resolve key names
		let key_name_map: HashMap<i64, String> = {
			let rows = client.query("SELECT id, name FROM api_keys", &[])?;
			rows.iter()
				.map(|r| (r.get::<_, i64>("id"), r.get::<_, String>("name")))
				.collect()
		};

		let mut results: Vec<UsageRow> = usage_map
			.into_values()
			.map(|mut row| {
				row.key_name = key_name_map.get(&row.key_id).cloned().unwrap_or_default();
				row
			})
			.collect();

		results.sort_by(|a, b| a.period.cmp(&b.period).then(a.key_id.cmp(&b.key_id)));
		Ok(results)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use serde_json::json;

	#[test]
	#[ignore = "requires a disposable PostgreSQL database in OCTOHUB_TEST_POSTGRES_URL"]
	fn postgres_owner_policy_and_billed_usage() -> Result<()> {
		let db = PostgresStorage::new(&std::env::var("OCTOHUB_TEST_POSTGRES_URL")?)?;
		let owner = uuid::Uuid::new_v4().to_string();
		let key = db.create_api_key("usage", None, Some(&owner), Some(2), Some(now_unix() as i64 + 60))?;
		let map = HashMap::from([("chat".to_owned(), "test".to_owned())]);
		db.set_owner_auto_map(&owner, Some(&map))?;
		assert_eq!(db.get_owner_auto_map(&owner)?, Some(map));
		let mut media = StoredMedia {
			id: uuid::Uuid::new_v4().to_string(),
			api_key_id: key.id,
			task: "image_generation".into(),
			status: "pending".into(),
			input_model: "test".into(),
			resolved_model: "test".into(),
			provider: "test".into(),
			request: json!({"prompt":"image"}),
			handle: Some(json!({"id":1})),
			result: None,
			usage: None,
			warnings: None,
			error: Some(serde_json::Value::Null),
			created_at: now_unix(),
			completed_at: None,
		};
		db.store_media(&media)?;
		assert!(db.get_media(&media.id, key.id)?.unwrap().error.is_none());
		media.status = "succeeded".into();
		media.completed_at = Some(now_unix());
		media.usage = Some(json!({"cost":0.25}));
		assert!(db.update_media(&media)?);
		db.store_embedding(&StoredEmbedding {
			id: uuid::Uuid::new_v4().to_string(),
			api_key_id: key.id,
			input_model: "test".into(),
			resolved_model: "test".into(),
			provider: "test".into(),
			input: json!(["sample"]),
			usage: json!({"input_tokens":4,"cost":0.125}),
			created_at: now_unix(),
		})?;
		for bucket in [None, Some(TimeBucket::Hour)] {
			let rows = db.get_usage(&[key.id], bucket, None, None)?;
			assert_eq!(rows.len(), 1);
			assert_eq!(rows[0].total_input_tokens, 4);
			assert_eq!(rows[0].total_cost, 0.375);
		}
		Ok(())
	}
}
