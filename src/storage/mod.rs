pub mod credentials;
pub mod mysql;
pub mod postgres;
pub mod sqlite;

use anyhow::{Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::RngCore;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// A walked chain is whole only when every row's predecessor is in it. The
/// recursive walk stops at the first previous_completion_id with no row, so a
/// missing link leaves a SHORTER chain that looks valid; replaying it would
/// answer with the conversation silently cut. Every backend checks the same way.
pub(crate) fn complete_chain(chain: Vec<ChainLink>) -> Result<Vec<ChainLink>> {
	let ids: std::collections::HashSet<&str> = chain.iter().map(|c| c.id.as_str()).collect();
	if let Some((id, prev)) = chain.iter().find_map(|c| {
		c.previous_completion_id
			.as_deref()
			.filter(|prev| !ids.contains(prev))
			.map(|prev| (c.id.as_str(), prev))
	}) {
		anyhow::bail!("Chain broken: completion {id} references missing predecessor {prev}");
	}
	Ok(chain)
}

/// Parse a JSON column of a chain link. Unlike the fail-open column decoders
/// below, an unreadable value fails the walk: replaying it as `null` would drop
/// that turn from the history without a word.
pub(crate) fn decode_chain_json(id: &str, column: &str, raw: &str) -> Result<serde_json::Value> {
	serde_json::from_str(raw).with_context(|| format!("completion {id}: invalid JSON in `{column}`"))
}

/// Stored API key record
#[derive(Debug, Clone)]
pub struct ApiKey {
	/// Exclusive Unix-second deadline. Existing and ordinary keys may have no expiry.
	pub expires_at: Option<i64>,
	pub id: i64,
	pub name: String,
	/// Full key (only populated on creation)
	pub key: String,
	/// Masked hint for display (e.g., "...xY9z")
	pub key_hint: String,
	/// "active" or "revoked"
	pub status: String,
	/// Models this key may request (matched against the `model` field as
	/// sent — alias or `provider:model`). `None` means unrestricted; the
	/// admin omitted the list at creation time. An empty `Some(vec![])`
	/// is an explicit lockout (admin disabled all models).
	pub allowed_models: Option<Vec<String>>,
	/// Opaque grouping label for shared limits — e.g. the tenant/account that
	/// owns this key in the operator's own system. OctoHub attaches no
	/// semantics beyond "keys with the same owner share limits". `None` =
	/// ungrouped (behaves exactly as before the field existed).
	pub owner: Option<String>,
	/// Max in-flight proxy requests (completions + embeddings together)
	/// shared by ALL keys with the same `owner`. `None` or 0 = unlimited.
	pub owner_concurrency: Option<u32>,
	pub created_at: u64,
}

impl ApiKey {
	/// Check whether this key is permitted to call `model`. Unrestricted
	/// keys (`allowed_models == None`) pass everything through.
	pub fn is_model_allowed(&self, model: &str) -> bool {
		match &self.allowed_models {
			None => true,
			Some(list) => list.iter().any(|m| m == model),
		}
	}

	/// Whether an `allowed_models` entry `provider:*` covers this
	/// `provider:model` name. Such an entry permits the model on the owner's own
	/// provider key only, never on the platform's.
	pub fn is_own_key_model_allowed(&self, model: &str) -> bool {
		let (Some(list), Some((provider, _))) = (&self.allowed_models, model.split_once(':')) else {
			return false;
		};
		list.iter().any(|m| m.strip_suffix(":*") == Some(provider))
	}
}

/// Stored completion record from the database
#[derive(Debug, Clone)]
pub struct StoredCompletion {
	pub id: String,
	pub api_key_id: i64,
	pub session_id: String,
	pub previous_completion_id: Option<String>,
	/// Model name as sent by user (e.g., "minimax-m2.7")
	pub input_model: String,
	/// Resolved model sent to provider (e.g., "minimax-m2.7" - same as input for now)
	pub resolved_model: String,
	/// Provider name (e.g., "minimax")
	pub provider: String,
	pub input: serde_json::Value,
	pub output: serde_json::Value,
	pub instructions: Option<String>,
	pub exchange: serde_json::Value,
	pub usage: serde_json::Value,
	pub created_at: u64,
}

/// One link of a completion chain: exactly the columns history replay reads.
/// `exchange` is left out on purpose. It holds the whole upstream request of
/// that turn, so every link repeats the conversation so far, and loading it per
/// link makes one walk quadratic in the conversation length (prod 2026-10-31: a
/// 782-link chain read 600 MB per request and the process aborted on OOM).
#[derive(Debug, Clone)]
pub struct ChainLink {
	pub id: String,
	pub previous_completion_id: Option<String>,
	pub session_id: String,
	pub provider: String,
	pub input: serde_json::Value,
	pub output: serde_json::Value,
	pub instructions: Option<String>,
}

/// Stored embedding record from the database
#[derive(Debug, Clone)]
pub struct StoredEmbedding {
	pub id: String,
	pub api_key_id: i64,
	/// Model name as sent by user
	pub input_model: String,
	/// Resolved model sent to provider
	pub resolved_model: String,
	/// Provider name (e.g., "voyage")
	pub provider: String,
	/// Input texts as JSON array
	pub input: serde_json::Value,
	/// Usage stats (input_tokens, total_tokens, request_time_ms)
	pub usage: serde_json::Value,
	pub created_at: u64,
}

/// Stored evaluation record from the database
#[derive(Debug, Clone)]
pub struct StoredEvaluation {
	/// "eval_<uuid>"
	pub id: String,
	pub api_key_id: i64,
	/// Model name as sent by the client (alias or `provider:model`)
	pub input_model: String,
	/// Provider-native model actually called
	pub resolved_model: String,
	pub provider: String,
	/// `{state, questions}` as sent by the client
	pub request: serde_json::Value,
	/// One typed answer per question id
	pub answers: serde_json::Value,
	/// Usage stats (input_tokens, output_tokens, cost, request_time_ms)
	pub usage: serde_json::Value,
	pub created_at: u64,
}

/// Stored media record. A job *is* the record at an earlier status, so
/// in-flight and finished work share one row: `handle` carries the resumable
/// octolib `JobHandle` until the operation reaches a terminal state.
#[derive(Debug, Clone)]
pub struct StoredMedia {
	/// "med_<uuid>"
	pub id: String,
	pub api_key_id: i64,
	/// octolib `MediaTask`, snake_case.
	pub task: String,
	/// octolib `OperationStatus`, snake_case.
	pub status: String,
	/// Model name as sent by the client (alias or `provider:model`).
	pub input_model: String,
	/// Provider-native model actually submitted.
	pub resolved_model: String,
	pub provider: String,
	/// The client request with binary payloads redacted — base64 blobs must
	/// never reach the database.
	pub request: serde_json::Value,
	/// Serialized `JobHandle`; `None` once the operation is terminal.
	pub handle: Option<serde_json::Value>,
	/// Artifacts plus any task-specific result payload.
	pub result: Option<serde_json::Value>,
	/// `MediaUsage` plus the derived `cost` / `cost_source` fields.
	pub usage: Option<serde_json::Value>,
	pub warnings: Option<serde_json::Value>,
	/// `GenerationFailure` when the operation failed.
	pub error: Option<serde_json::Value>,
	pub created_at: u64,
	pub completed_at: Option<u64>,
}

/// SQL list of the `status` values that end a media job (octolib
/// `OperationStatus::is_terminal`). Billing drains `succeeded` rows by
/// `completed_at`, so every backend refuses to rewrite a row in one of these
/// states; a unit test pins this list to octolib's.
pub(crate) const TERMINAL_MEDIA_STATUSES_SQL: &str = "'succeeded', 'failed', 'cancelled', 'expired'";

/// Aggregated usage row for reporting
#[derive(Debug, Clone)]
pub struct UsageRow {
	/// Time bucket start (unix timestamp), None for total aggregation
	pub period: Option<u64>,
	pub key_id: i64,
	pub key_name: String,
	pub completions_count: u64,
	pub embeddings_count: u64,
	pub total_input_tokens: u64,
	pub total_output_tokens: u64,
	pub media_count: u64,
	pub evaluations_count: u64,
	/// Summed `usage.cost` across completions, embeddings, media and
	/// evaluations. Rows the
	/// provider never priced contribute nothing rather than zero-filling.
	pub total_cost: f64,
}

/// Query filters for listing completions/embeddings
#[derive(Debug, Default)]
pub struct ListFilter {
	pub key_ids: Vec<i64>,
	pub limit: u32,
	pub offset: u32,
	pub since: Option<u64>,
	pub until: Option<u64>,
}

/// Time bucket for usage aggregation
#[derive(Debug, Clone, Copy)]
pub enum TimeBucket {
	Hour,
	Day,
	Week,
	Month,
}

/// Storage trait for completion persistence
pub trait Storage: Send + Sync {
	fn has_credentials(&self) -> Result<bool>;
	fn owner_credentials(&self, owner: &str) -> Result<Vec<credentials::Credential>>;
	/// Apply a change under a database transaction, including ordering and telemetry.
	/// Call through `auth::Credentials::update`, which invalidates the routing cache.
	fn update_credentials(
		&self,
		owner: &str,
		change: credentials::CredentialChange,
	) -> Result<Vec<credentials::Credential>>;
	/// Wait until no other octohub instance renews a sign-in of this owner, and keep
	/// them out until the returned guard is dropped. Both may block.
	fn lock_session_renewal(&self, owner: &str) -> Result<Box<dyn Send>>;
	// API key management
	/// Create a new API key. `allowed_models` is persisted as-is: `None`
	/// means unrestricted, `Some(list)` restricts to that exact set.
	/// `owner`/`owner_concurrency` group the key into a shared concurrency
	/// budget (see [`ApiKey::owner`]); both optional.
	fn create_api_key(
		&self,
		name: &str,
		allowed_models: Option<&[String]>,
		owner: Option<&str>,
		owner_concurrency: Option<u32>,
		expires_at: Option<i64>,
	) -> Result<ApiKey>;
	fn list_api_keys(&self) -> Result<Vec<ApiKey>>;
	fn get_api_key(&self, id: i64) -> Result<Option<ApiKey>>;
	fn revoke_api_key(&self, id: i64) -> Result<bool>;
	/// Replace an active key's allowed-models list in place (`None` =
	/// unrestricted). The key value stays the same — this is how a plan
	/// change grants/removes models without breaking deployed credentials.
	fn update_api_key_models(&self, id: i64, allowed_models: Option<&[String]>) -> Result<bool>;
	/// Replace an active key's owner grouping + shared concurrency budget in
	/// place (same in-place contract as `update_api_key_models` — deployed
	/// credentials keep working while their limits follow the plan).
	fn update_api_key_owner(&self, id: i64, owner: Option<&str>, owner_concurrency: Option<u32>) -> Result<bool>;
	/// Look up an active API key by its raw key value (for auth)
	fn get_api_key_by_key(&self, key: &str) -> Result<Option<ApiKey>>;

	// Owner auto-model maps (virtual `auto` model, see proxy::auto)
	/// The stored purpose→alias override map for an owner group, or `None`
	/// when the owner has no override (the `[auto]` config floor applies).
	fn get_owner_auto_map(&self, owner: &str) -> Result<Option<std::collections::HashMap<String, String>>>;
	/// Replace an owner's auto map. `None` or an empty map clears the row —
	/// the owner falls back to the `[auto]` config floor.
	fn set_owner_auto_map(&self, owner: &str, map: Option<&std::collections::HashMap<String, String>>) -> Result<()>;

	// Completions
	fn store_completion(&self, completion: &StoredCompletion) -> Result<()>;
	#[cfg_attr(not(test), expect(dead_code, reason = "exercised only by the sqlite backend tests"))]
	fn get_completion(&self, id: &str) -> Result<Option<StoredCompletion>>;
	/// Walk the chain of previous_completion_id links, returning links oldest-first.
	/// A chain with a missing link or an unreadable column is an error
	/// ([`complete_chain`]), never a shorter history.
	fn walk_chain(&self, id: &str) -> Result<Vec<ChainLink>>;
	fn list_completions(&self, filter: &ListFilter) -> Result<Vec<StoredCompletion>>;

	// Embeddings
	fn store_embedding(&self, embedding: &StoredEmbedding) -> Result<()>;
	fn list_embeddings(&self, filter: &ListFilter) -> Result<Vec<StoredEmbedding>>;

	// Evaluations
	fn store_evaluation(&self, evaluation: &StoredEvaluation) -> Result<()>;
	fn list_evaluations(&self, filter: &ListFilter) -> Result<Vec<StoredEvaluation>>;

	// Media
	/// Insert a submitted media job. Called BEFORE any waiting, so a restart
	/// can still find and resume work that has already been paid for upstream.
	fn store_media(&self, record: &StoredMedia) -> Result<()>;
	/// Overwrite the mutable half of a media row after a status change, unless
	/// the row is already terminal. Returns whether the row was written: `false`
	/// means another writer (a client poll, the sweep, another instance) got
	/// there first and the stored outcome stands, `completed_at` included.
	fn update_media(&self, record: &StoredMedia) -> Result<bool>;
	/// Non-terminal rows that still carry a resumable handle and were created
	/// before `created_before`, oldest first, at most `limit`. Not scoped to a
	/// key: this feeds the abandoned-job sweep.
	fn list_stale_media(&self, created_before: u64, limit: u32) -> Result<Vec<StoredMedia>>;
	/// Fetch a media record scoped to its owning key. A different key's id
	/// reads as absent — the caller turns that into a 404, never a 403, so
	/// record ids cannot be probed across tenants.
	fn get_media(&self, id: &str, api_key_id: i64) -> Result<Option<StoredMedia>>;
	fn list_media(&self, filter: &ListFilter) -> Result<Vec<StoredMedia>>;

	// Usage
	fn get_usage(
		&self,
		key_ids: &[i64],
		bucket: Option<TimeBucket>,
		since: Option<u64>,
		until: Option<u64>,
	) -> Result<Vec<UsageRow>>;
}

// Expiring bearers never expose the backing secret that an older OctoHub would accept directly.
const LEASE_PREFIX: &str = "ohl1.";
const LEASE_DOMAIN: &[u8] = b"octohub-expiring-key-v1";

fn lease_mac(secret: &str) -> hmac::Hmac<sha2::Sha256> {
	use hmac::{KeyInit, Mac};
	let mut mac = hmac::Hmac::<sha2::Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key length");
	mac.update(LEASE_DOMAIN);
	mac
}

fn issued_key(id: i64, secret: String, expires_at: Option<i64>) -> String {
	use hmac::Mac;
	match expires_at {
		None => secret,
		Some(_) => format!(
			"{LEASE_PREFIX}{id}.{}",
			hex::encode(lease_mac(&secret).finalize().into_bytes())
		),
	}
}

enum KeyLookup<'a> {
	Direct(&'a str),
	Expiring(i64, [u8; 32]),
}

impl<'a> KeyLookup<'a> {
	fn parse(bearer: &'a str) -> Option<Self> {
		let Some(lease) = bearer.strip_prefix(LEASE_PREFIX) else {
			return Some(Self::Direct(bearer));
		};
		let (number, proof) = lease.split_once('.')?;
		let id = number.parse::<i64>().ok()?;
		if id <= 0 || number != id.to_string() || proof.len() != 64 || proof.bytes().any(|b| b.is_ascii_uppercase()) {
			return None;
		}
		let mut bytes = [0u8; 32];
		hex::decode_to_slice(proof, &mut bytes).ok()?;
		Some(Self::Expiring(id, bytes))
	}
	fn selectors(&self) -> (Option<&str>, Option<i64>) {
		match self {
			Self::Direct(key) => (Some(key), None),
			Self::Expiring(id, _) => (None, Some(*id)),
		}
	}
	fn verify(&self, row: Option<ApiKey>, bearer: &str) -> Option<ApiKey> {
		use hmac::Mac;
		let mut row = row?;
		if let Self::Expiring(_, proof) = self {
			lease_mac(&row.key).verify_slice(proof).ok()?;
			row.key = bearer.to_owned();
		}
		Some(row)
	}
}

/// Generate a cryptographically secure API key (32 random bytes, base64url-encoded)
pub(crate) fn generate_api_key() -> String {
	let mut bytes = [0u8; 32];
	rand::rngs::OsRng.fill_bytes(&mut bytes);
	URL_SAFE_NO_PAD.encode(bytes)
}

/// Build a masked hint from the last 4 characters of a key
pub(crate) fn make_key_hint(key: &str) -> String {
	let suffix: String = key
		.chars()
		.rev()
		.take(4)
		.collect::<Vec<_>>()
		.into_iter()
		.rev()
		.collect();
	format!("...{}", suffix)
}

/// Encode an `allowed_models` list into the JSON text we persist. Returns
/// `None` for the unrestricted case so the column stores SQL NULL.
pub(crate) fn encode_allowed_models(models: Option<&[String]>) -> Option<String> {
	models.map(|m| serde_json::to_string(m).unwrap_or_else(|_| "[]".to_string()))
}

/// Encode an owner auto map for persistence (JSON object). Empty maps are
/// never stored — callers clear the row instead.
pub(crate) fn encode_auto_map(map: &std::collections::HashMap<String, String>) -> String {
	serde_json::to_string(map).unwrap_or_else(|_| "{}".to_string())
}

/// Decode a stored owner auto map. Invalid JSON decodes to `None` (config
/// floor applies) — same fail-open stance as `decode_allowed_models`: a
/// hand-edited row must degrade routing, not break it.
pub(crate) fn decode_auto_map(raw: Option<String>) -> Option<std::collections::HashMap<String, String>> {
	let raw = raw?;
	match serde_json::from_str::<std::collections::HashMap<String, String>>(&raw) {
		Ok(map) if !map.is_empty() => Some(map),
		Ok(_) => None,
		Err(err) => {
			tracing::warn!(error = %err, raw = %raw, "Invalid owner auto map JSON — falling back to [auto] config");
			None
		}
	}
}

/// SQL NULL is unrestricted. A malformed policy must never grant unrestricted access.
pub(crate) fn decode_allowed_models(raw: Option<String>) -> serde_json::Result<Option<Vec<String>>> {
	raw.as_deref().map(serde_json::from_str).transpose()
}

/// Encode an optional JSON column. `None` and JSON `null` both store SQL NULL
/// so an absent value reads back identically however it was written.
pub(crate) fn encode_json_column(value: Option<&serde_json::Value>) -> Option<String> {
	match value {
		None | Some(serde_json::Value::Null) => None,
		Some(value) => serde_json::to_string(value).ok(),
	}
}

/// Decode an optional JSON column. A hand-edited unparseable row degrades to
/// `None` rather than failing the read. Authorization policies are decoded separately.
pub(crate) fn decode_json_column(raw: Option<String>) -> Option<serde_json::Value> {
	let raw = raw?;
	match serde_json::from_str(&raw) {
		Ok(value) => Some(value),
		Err(err) => {
			tracing::warn!(error = %err, "Invalid JSON in media column — treating as absent");
			None
		}
	}
}

/// A storage error's class for logs: the database's own code and state, never the
/// driver message, which can echo bound values (owner credential secrets among them).
pub(crate) fn error_class(error: &anyhow::Error) -> String {
	for cause in error.chain() {
		if let Some(::mysql::Error::MySqlError(e)) = cause.downcast_ref::<::mysql::Error>() {
			return format!("mysql {} ({})", e.code, e.state);
		}
		if let Some(code) = cause.downcast_ref::<::postgres::Error>().and_then(|e| e.code()) {
			return format!("postgres {}", code.code());
		}
		if let Some(rusqlite::Error::SqliteFailure(e, _)) = cause.downcast_ref::<rusqlite::Error>() {
			return format!("sqlite {:?}", e.code);
		}
	}
	"not a database error".to_owned()
}

/// Current unix timestamp in seconds
pub(crate) fn now_unix() -> u64 {
	SystemTime::now()
		.duration_since(UNIX_EPOCH)
		.unwrap_or_default()
		.as_secs()
}

/// Create a storage backend from a DSN URL.
///
/// Supported schemes:
/// - `sqlite://path` or bare path (backward compat) → SQLite
/// - `mysql://user:pass@host:port/db` → MySQL
/// - `postgres://user:pass@host:port/db` → PostgreSQL
pub fn from_url(url: &str) -> Result<Arc<dyn Storage>> {
	if let Some(path) = url.strip_prefix("sqlite://") {
		Ok(Arc::new(sqlite::SqliteStorage::new(path)?))
	} else if url.starts_with("mysql://") {
		Ok(Arc::new(mysql::MysqlStorage::new(url)?))
	} else if url.starts_with("postgres://") || url.starts_with("postgresql://") {
		Ok(Arc::new(postgres::PostgresStorage::new(url)?))
	} else {
		// Bare path — treat as SQLite for backward compatibility
		Ok(Arc::new(sqlite::SqliteStorage::new(url)?))
	}
}

#[cfg(test)]
mod error_class_tests {
	use super::error_class;

	#[test]
	fn names_the_database_code_never_the_message() {
		let failure = rusqlite::Error::SqliteFailure(
			rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CONSTRAINT),
			Some("UNIQUE failed: secret-value".to_owned()),
		);
		let class = error_class(&anyhow::Error::new(failure).context("storing credential"));
		assert_eq!(class, "sqlite ConstraintViolation");
		assert!(!class.contains("secret-value"));
		assert_eq!(error_class(&anyhow::anyhow!("plain")), "not a database error");
	}
}

#[cfg(test)]
mod scoped_key_tests {
	use super::*;

	fn verify(storage: &dyn Storage) -> Result<()> {
		let now = i64::try_from(now_unix())?;
		let roster = vec!["auto".to_owned()];
		let key = storage.create_api_key(
			"expiry-test",
			Some(&roster),
			Some("expiry-owner"),
			Some(2),
			Some(now + 60),
		)?;
		let active = storage.get_api_key_by_key(&key.key)?.expect("current grant");
		assert_eq!(active.id, key.id);
		assert_eq!(active.allowed_models.as_ref(), Some(&roster));
		assert_eq!(active.expires_at, Some(now + 60));
		assert_eq!(active.owner_concurrency, Some(2));
		let expired = storage.create_api_key("expired", None, None, None, Some(now))?;
		assert!(storage.get_api_key_by_key(&expired.key)?.is_none());
		assert!(storage
			.get_api_key_by_key(&format!("ohl1.{}.{}", key.id, "0".repeat(64)))?
			.is_none());
		assert!(storage.get_api_key(key.id)?.expect("admin entry").key.is_empty());
		assert!(storage.revoke_api_key(key.id)?);
		assert_eq!(
			storage.get_api_key_by_key(&key.key)?.expect("revoked record").status,
			"revoked"
		);
		Ok(())
	}

	#[test]
	fn sqlite_expiring_keys() -> Result<()> {
		verify(&sqlite::SqliteStorage::new(":memory:")?)
	}

	#[test]
	#[ignore = "requires a disposable PostgreSQL database in OCTOHUB_TEST_POSTGRES_URL"]
	fn postgres_expiring_keys() -> Result<()> {
		verify(&postgres::PostgresStorage::new(&std::env::var(
			"OCTOHUB_TEST_POSTGRES_URL",
		)?)?)
	}

	#[test]
	#[ignore = "requires a disposable MySQL database in OCTOHUB_TEST_MYSQL_URL"]
	fn mysql_expiring_keys() -> Result<()> {
		verify(&mysql::MysqlStorage::new(&std::env::var("OCTOHUB_TEST_MYSQL_URL")?)?)
	}

	#[test]
	fn malformed_model_policy_is_an_error() {
		assert!(decode_allowed_models(Some("{}".into())).is_err());
		assert!(decode_allowed_models(Some("[5]".into())).is_err());
		assert_eq!(decode_allowed_models(None).unwrap(), None);
		assert_eq!(decode_allowed_models(Some("[]".into())).unwrap(), Some(vec![]));
	}
}

#[cfg(test)]
mod credential_storage_tests {
	use super::credentials::CredentialChange;
	use super::*;
	use std::collections::BTreeMap;
	use std::sync::mpsc;
	use std::time::Duration;

	const OWNER: &str = "credential-test";

	fn put(provider: &str, method: &str, fields: &[(&str, &str)]) -> CredentialChange {
		CredentialChange::Put {
			provider: provider.into(),
			method: method.into(),
			fields: fields
				.iter()
				.map(|(id, value)| ((*id).into(), (*value).into()))
				.collect(),
			secret: "first".into(),
			key_hint: "...hint".into(),
		}
	}

	fn renew(previous: &str, secret: &str) -> CredentialChange {
		CredentialChange::Renew {
			provider: "chatgpt".into(),
			previous: previous.into(),
			secret: secret.into(),
		}
	}

	fn verify(storage: &dyn Storage) -> Result<()> {
		storage.update_credentials(OWNER, CredentialChange::Clear)?;
		storage.update_credentials(OWNER, put("chatgpt", "login", &[]))?;
		storage.update_credentials(OWNER, put("cloudflare", "api-token", &[("account_id", "023e")]))?;
		let rows = storage.owner_credentials(OWNER)?;
		assert_eq!(rows[0].method, "login");
		assert_eq!(rows[0].fields, BTreeMap::new());
		assert_eq!(rows[1].method, "api-token");
		assert_eq!(rows[1].fields["account_id"], "023e");

		storage.update_credentials(OWNER, renew("first", "second"))?;
		assert_eq!(storage.owner_credentials(OWNER)?[0].secret, "second");
		// The tokens this renewal started from are gone, so its result is too.
		storage.update_credentials(OWNER, renew("first", "third"))?;
		assert_eq!(storage.owner_credentials(OWNER)?[0].secret, "second");
		storage.update_credentials(OWNER, CredentialChange::Delete("chatgpt".into()))?;
		storage.update_credentials(OWNER, renew("second", "third"))?;
		let rows = storage.owner_credentials(OWNER)?;
		assert_eq!(rows.len(), 1, "a renewal never brings a removed sign-in back");
		assert_eq!(rows[0].provider, "cloudflare");
		storage.update_credentials(OWNER, CredentialChange::Clear)?;
		Ok(())
	}

	/// Two octohub instances are two connections to one database.
	fn verify_lock(storage: Arc<dyn Storage>) -> Result<()> {
		let held = storage.lock_session_renewal(OWNER)?;
		drop(storage.lock_session_renewal("another-owner")?);
		let (sender, receiver) = mpsc::channel();
		let waiting = storage.clone();
		let waiter = std::thread::spawn(move || {
			let lock = waiting.lock_session_renewal(OWNER);
			sender.send(lock.is_ok())
		});
		assert!(receiver.recv_timeout(Duration::from_millis(300)).is_err());
		drop(held);
		assert!(receiver.recv_timeout(Duration::from_secs(5))?);
		waiter.join().expect("the waiting thread ends")?;
		Ok(())
	}

	#[test]
	fn sqlite_access_methods() -> Result<()> {
		verify(&sqlite::SqliteStorage::new(":memory:")?)
	}

	#[test]
	#[ignore = "requires a disposable PostgreSQL database in OCTOHUB_TEST_POSTGRES_URL"]
	fn postgres_access_methods() -> Result<()> {
		let storage = Arc::new(postgres::PostgresStorage::new(&std::env::var(
			"OCTOHUB_TEST_POSTGRES_URL",
		)?)?);
		verify(storage.as_ref())?;
		verify_lock(storage)
	}

	#[test]
	#[ignore = "requires a disposable MySQL database in OCTOHUB_TEST_MYSQL_URL"]
	fn mysql_access_methods() -> Result<()> {
		let storage = Arc::new(mysql::MysqlStorage::new(&std::env::var("OCTOHUB_TEST_MYSQL_URL")?)?);
		verify(storage.as_ref())?;
		verify_lock(storage)
	}
}
