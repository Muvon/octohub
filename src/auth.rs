use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use octolib::llm::account::{access_method, account_provider, AccountCredential, SecretKind, API_KEY_METHOD};
use octolib::llm::providers::chatgpt::{AccountSession, AccountSignIn};

use crate::storage::{ApiKey, Storage};

/// Result of authenticating a client API key (from api_keys table)
pub enum ClientAuth {
	/// Authenticated with this API key
	Ok(ApiKey),
	/// No Authorization header provided
	Missing,
	/// Key not found or revoked
	Invalid,
}

/// Extract bearer token from Authorization header
fn extract_bearer(header: Option<&str>) -> Option<&str> {
	header.and_then(|h| h.strip_prefix("Bearer "))
}

/// Authenticate a client request against the api_keys table.
/// Returns the matching active ApiKey on success.
pub fn authenticate_client(auth_header: Option<&str>, storage: &Arc<dyn Storage>) -> ClientAuth {
	let Some(token) = extract_bearer(auth_header) else {
		return ClientAuth::Missing;
	};

	match storage.get_api_key_by_key(token) {
		Ok(Some(key)) if key.status == "active" => ClientAuth::Ok(key),
		_ => ClientAuth::Invalid,
	}
}

/// Authenticate an admin request against the master key from config.
/// Returns true if the token matches the configured master key.
pub fn authenticate_admin(auth_header: Option<&str>, master_key: &str) -> bool {
	let Some(token) = extract_bearer(auth_header) else {
		return false;
	};
	token == master_key
}

const CREDENTIAL_NONCE_BYTES: usize = 12;
const CREDENTIAL_TAG_BYTES: usize = 16;
// Local writes invalidate at once; the TTL bounds staleness if another octohub instance writes the same DB.
const CREDENTIAL_CACHE_TTL: Duration = Duration::from_secs(60);

/// How long a started sign-in can be finished.
const SIGN_IN_TTL_SECS: u64 = 30 * 60;

/// Each renewal holds one database connection for its lock and takes another to store
/// the new tokens. Well under the smallest pool (10), so the second is always there.
const MAX_RENEWALS_AT_ONCE: usize = 4;

/// New tokens exist nowhere else until they are stored, so one database hiccup must not lose them.
const STORE_ATTEMPTS: u32 = 3;
const STORE_RETRY_DELAY: Duration = Duration::from_secs(1);

/// A storage failure without the driver's message, which can echo what was stored.
fn storage_failure(error: anyhow::Error) -> anyhow::Error {
	anyhow::anyhow!("Session storage failed: {}", crate::storage::error_class(&error))
}

pub(crate) type Renewal = Arc<
	dyn Fn(AccountSession) -> futures_util::future::BoxFuture<'static, anyhow::Result<AccountSession>> + Send + Sync,
>;

pub struct Credentials {
	storage: Arc<dyn Storage>,
	cipher: Option<aes_gcm::Aes256Gcm>,
	cache: RwLock<CredentialCache>,
	ttl: Duration,
	/// One renewal at a time per owner. Grows with the owners that signed in.
	renewals: std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
	renewal: Renewal,
	renewal_slots: tokio::sync::Semaphore,
}

/// Decrypted credentials per owner, empty results included. Bounded by the owner count.
#[derive(Default)]
struct CredentialCache {
	entries: HashMap<String, (Instant, Arc<Vec<OwnerCredential>>)>,
	// Bumped by every invalidation so a load that read the database before a write cannot cache it.
	generation: u64,
}

// Neither this type nor the cipher is Debug/Serialize: plaintext exists only for dispatch.
pub struct OwnerCredential {
	pub record: crate::storage::credentials::Credential,
	pub account: AccountCredential,
	/// What of the credential must not show up in stored or returned text.
	pub secrets: Vec<String>,
}

impl OwnerCredential {
	pub(crate) fn new(record: crate::storage::credentials::Credential, secret: String) -> Self {
		let account = AccountCredential {
			provider: record.provider.clone(),
			method: record.method.clone(),
			secret,
			fields: record.fields.clone(),
		};
		Self {
			secrets: account.secrets(),
			record,
			account,
		}
	}

	/// The access token of a ChatGPT sign-in.
	pub fn session_token(&self) -> Option<String> {
		Some(self.account.chatgpt_session()?.access_token().to_owned())
	}

	/// Whether a request has to renew the session first.
	pub fn needs_renewal(&self) -> anyhow::Result<bool> {
		self.account
			.chatgpt_session()
			.map_or(Ok(false), |session| session.needs_refresh())
	}

	/// What the owner knows it by, such as "Z.ai Coding Plan key".
	pub fn label(&self) -> String {
		let Some(provider) = account_provider(&self.record.provider) else {
			return format!("{} key", self.record.provider);
		};
		match provider.methods.iter().find(|method| method.id == self.record.method) {
			Some(method) if method.secret == SecretKind::ChatgptLogin => format!("{} sign-in", provider.label),
			Some(method) if provider.methods.len() > 1 && method.id != API_KEY_METHOD => {
				format!("{} {} key", provider.label, method.label)
			}
			_ => format!("{} key", provider.label),
		}
	}
}

/// A started sign-in between its two requests. The caller keeps it sealed, so it
/// can be finished on any instance.
#[derive(serde::Serialize, serde::Deserialize)]
struct StartedSignIn {
	started_at: u64,
	sign_in: AccountSignIn,
}

/// Why a sign-in could not be finished.
#[derive(Debug)]
pub enum SignInError {
	Expired,
	Refused(anyhow::Error),
}

impl std::fmt::Display for SignInError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Expired => f.write_str("This sign-in is no longer valid; start it again"),
			Self::Refused(error) => write!(f, "{error:#}"),
		}
	}
}
impl std::error::Error for SignInError {}

impl Credentials {
	pub fn from_env(storage: Arc<dyn Storage>) -> anyhow::Result<Self> {
		let key = match std::env::var("OCTOHUB_CREDENTIALS_KEY") {
			Ok(key) => Some(key),
			Err(std::env::VarError::NotPresent) => None,
			Err(_) => anyhow::bail!("OCTOHUB_CREDENTIALS_KEY must be valid base64 of 32 bytes"),
		};
		Self::new(storage, key.as_deref())
	}

	pub fn new(storage: Arc<dyn Storage>, key: Option<&str>) -> anyhow::Result<Self> {
		use aes_gcm::KeyInit;
		use base64::Engine;
		// Deploy templates forward the variable even when it is unset, so an empty
		// value means "not configured": BYOK off, not a refusal to start.
		let key = key.map(str::trim).filter(|key| !key.is_empty());
		let cipher = match key {
			Some(key) => {
				let decoded = base64::engine::general_purpose::STANDARD
					.decode(key)
					.map_err(|_| anyhow::anyhow!("OCTOHUB_CREDENTIALS_KEY must be valid base64 of 32 bytes"))?;
				Some(
					aes_gcm::Aes256Gcm::new_from_slice(&decoded)
						.map_err(|_| anyhow::anyhow!("OCTOHUB_CREDENTIALS_KEY must decode to exactly 32 bytes"))?,
				)
			}
			None => {
				anyhow::ensure!(
					!storage.has_credentials()?,
					"OCTOHUB_CREDENTIALS_KEY is required while owner credentials exist"
				);
				None
			}
		};
		Ok(Self {
			storage,
			cipher,
			cache: RwLock::default(),
			ttl: CREDENTIAL_CACHE_TTL,
			renewals: Default::default(),
			renewal_slots: tokio::sync::Semaphore::new(MAX_RENEWALS_AT_ONCE),
			renewal: Arc::new(|session| Box::pin(async move { session.refreshed().await })),
		})
	}

	pub fn enabled(&self) -> bool {
		self.cipher.is_some()
	}

	/// The change that stores `credential`, which the caller has validated.
	pub fn put(
		&self,
		owner: &str,
		credential: AccountCredential,
	) -> anyhow::Result<crate::storage::credentials::CredentialChange> {
		let key = credential.secret.trim();
		let key_hint = match access_method(&credential.provider, &credential.method)?.secret {
			SecretKind::ApiKey if key.chars().count() > 4 => crate::storage::make_key_hint(key),
			// A hint must not reveal a short credential in full.
			SecretKind::ApiKey => "...".to_owned(),
			SecretKind::ServiceAccount | SecretKind::ChatgptLogin => credential.account_name().unwrap_or_default(),
		};
		Ok(crate::storage::credentials::CredentialChange::Put {
			secret: self.seal(&(owner, &credential.provider), &credential.secret)?,
			key_hint,
			provider: credential.provider,
			method: credential.method,
			fields: credential.fields,
		})
	}

	/// Encrypt `text` for one purpose; it opens only with the same `context`.
	fn seal(&self, context: &impl serde::Serialize, text: &str) -> anyhow::Result<String> {
		use aes_gcm::aead::{Aead, Generate, Payload};
		use base64::Engine;
		let cipher = self
			.cipher
			.as_ref()
			.ok_or_else(|| anyhow::anyhow!("Credentials disabled"))?;
		let nonce = aes_gcm::Nonce::generate();
		let aad = serde_json::to_vec(context)?;
		let encrypted = cipher
			.encrypt(
				&nonce,
				Payload {
					msg: text.as_bytes(),
					aad: &aad,
				},
			)
			.map_err(|_| anyhow::anyhow!("Failed to encrypt owner credential"))?;
		let mut bytes = nonce.to_vec();
		bytes.extend(encrypted);
		Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
	}

	fn open(&self, context: &impl serde::Serialize, sealed: &str) -> anyhow::Result<String> {
		use aes_gcm::aead::{Aead, Payload};
		use base64::Engine;
		let cipher = self
			.cipher
			.as_ref()
			.ok_or_else(|| anyhow::anyhow!("OCTOHUB_CREDENTIALS_KEY is required while owner credentials exist"))?;
		let bytes = base64::engine::general_purpose::STANDARD.decode(sealed)?;
		anyhow::ensure!(
			bytes.len() >= CREDENTIAL_NONCE_BYTES + CREDENTIAL_TAG_BYTES,
			"Invalid encrypted credential length"
		);
		let (nonce, ciphertext) = bytes.split_at(CREDENTIAL_NONCE_BYTES);
		let aad = serde_json::to_vec(context)?;
		let plaintext = cipher
			.decrypt(
				aes_gcm::Nonce::try_from(nonce)
					.map_err(|_| anyhow::anyhow!("Invalid credential nonce"))?
					.as_ref(),
				Payload {
					msg: ciphertext,
					aad: &aad,
				},
			)
			.map_err(|_| anyhow::anyhow!("Credential authentication failed"))?;
		Ok(String::from_utf8(plaintext)?)
	}

	/// Start signing the owner in with ChatGPT. Returns the page to open and the
	/// sealed state that [`Self::finish_sign_in`] takes back.
	pub fn begin_sign_in(&self, owner: &str, provider: &str, app_name: &str) -> anyhow::Result<(String, String)> {
		let previous = self
			.load(owner)?
			.iter()
			.find(|credential| credential.record.provider == provider)
			.and_then(|credential| credential.account.chatgpt_session());
		let sign_in = AccountSignIn::begin(previous.as_ref());
		let url = sign_in.authorize_url(app_name)?;
		let started = StartedSignIn {
			started_at: crate::storage::now_unix(),
			sign_in,
		};
		let state = self.seal(&(owner, provider, "sign-in"), &serde_json::to_string(&started)?)?;
		Ok((url, state))
	}

	/// The session behind the address the owner's browser ended up on, as the
	/// secret to store.
	pub async fn finish_sign_in(
		&self,
		owner: &str,
		provider: &str,
		state: &str,
		callback_url: &str,
	) -> Result<String, SignInError> {
		let started: StartedSignIn = self
			.open(&(owner, provider, "sign-in"), state)
			.ok()
			.and_then(|json| serde_json::from_str(&json).ok())
			.ok_or(SignInError::Expired)?;
		if crate::storage::now_unix() >= started.started_at + SIGN_IN_TTL_SECS {
			return Err(SignInError::Expired);
		}
		started
			.sign_in
			.finish(callback_url)
			.await
			.and_then(|session| session.to_secret())
			.map_err(SignInError::Refused)
	}

	/// The owner's credentials after renewing the session of `provider`, unless
	/// someone did meanwhile. `rejected` is an access token the provider refused
	/// although it had not ended.
	pub async fn renew_session(
		self: &Arc<Self>,
		owner: &str,
		provider: &str,
		rejected: Option<String>,
	) -> anyhow::Result<Arc<Vec<OwnerCredential>>> {
		let turn = self
			.renewals
			.lock()
			.unwrap()
			.entry(owner.to_owned())
			.or_default()
			.clone();
		let (this, owner, provider) = (self.clone(), owner.to_owned(), provider.to_owned());
		// In a task of its own: the old refresh token is dead as soon as the
		// provider answers, so a client that hangs up must not keep the new one
		// from being stored.
		tokio::spawn(async move {
			let _turn = turn.lock().await;
			let _slot = this.renewal_slots.acquire().await?;
			let runtime = tokio::runtime::Handle::current();
			let this = this.clone();
			tokio::task::spawn_blocking(move || {
				let _lock = this.storage.lock_session_renewal(&owner).map_err(storage_failure)?;
				this.renew_locked(&runtime, &owner, &provider, rejected.as_deref())
			})
			.await?
		})
		.await?
	}

	fn renew_locked(
		&self,
		runtime: &tokio::runtime::Handle,
		owner: &str,
		provider: &str,
		rejected: Option<&str>,
	) -> anyhow::Result<Arc<Vec<OwnerCredential>>> {
		// Another instance may have renewed it; the cache would not know.
		self.forget(owner);
		let credentials = self.load(owner).map_err(storage_failure)?;
		let Some((credential, session)) = credentials
			.iter()
			.filter(|credential| credential.record.provider == provider)
			.find_map(|credential| Some((credential, credential.account.chatgpt_session()?)))
		else {
			return Ok(credentials);
		};
		if !session.needs_refresh()? && rejected != Some(session.access_token()) {
			return Ok(credentials);
		}
		let renewed = runtime.block_on((self.renewal)(session))?;
		let secret = self.seal(&(owner, provider), &renewed.to_secret()?)?;
		let mut attempt = 1;
		while let Err(error) = self.update(
			owner,
			crate::storage::credentials::CredentialChange::Renew {
				provider: provider.to_owned(),
				previous: credential.record.secret.clone(),
				secret: secret.clone(),
			},
		) {
			let error = storage_failure(error);
			if attempt == STORE_ATTEMPTS {
				return Err(error);
			}
			tracing::warn!(attempt, error = %error, "Storing a renewed session failed; trying again");
			attempt += 1;
			std::thread::sleep(STORE_RETRY_DELAY);
		}
		self.load(owner).map_err(storage_failure)
	}

	fn forget(&self, owner: &str) {
		let mut cache = self.cache.write().unwrap();
		cache.entries.remove(owner);
		cache.generation += 1;
	}

	/// Apply an owner credential change. Every write goes through here so routing never serves
	/// a replaced, deleted or reordered key from the cache.
	pub fn update(
		&self,
		owner: &str,
		change: crate::storage::credentials::CredentialChange,
	) -> anyhow::Result<Vec<crate::storage::credentials::Credential>> {
		// Telemetry (last_used_at/last_error) does not change routing; keep the entry warm.
		let routing = !matches!(change, crate::storage::credentials::CredentialChange::Record { .. });
		let result = self.storage.update_credentials(owner, change);
		if routing {
			// Invalidate even on error: a failed write may still have committed.
			self.forget(owner);
		}
		result
	}

	/// Decrypted credentials for routing. Cached `record.last_used_at/last_error` may be stale.
	pub fn load(&self, owner: &str) -> anyhow::Result<Arc<Vec<OwnerCredential>>> {
		let generation = {
			let cache = self.cache.read().unwrap();
			if let Some((loaded, credentials)) = cache.entries.get(owner) {
				if loaded.elapsed() < self.ttl {
					return Ok(credentials.clone());
				}
			}
			cache.generation
		};
		// Decryption failures are not cached: the next request retries.
		let credentials = Arc::new(self.decrypt_all(owner)?);
		let mut cache = self.cache.write().unwrap();
		if cache.generation == generation {
			cache
				.entries
				.insert(owner.to_owned(), (Instant::now(), credentials.clone()));
		}
		Ok(credentials)
	}

	fn decrypt_all(&self, owner: &str) -> anyhow::Result<Vec<OwnerCredential>> {
		self.storage
			.owner_credentials(owner)?
			.into_iter()
			.map(|record| {
				let secret = self.open(&(owner, &record.provider), &record.secret).map_err(|_| {
					anyhow::anyhow!("Cannot decrypt owner credential for provider '{}'", record.provider)
				})?;
				Ok(OwnerCredential::new(record, secret))
			})
			.collect()
	}
}

#[cfg(test)]
impl OwnerCredential {
	/// A stored plain API key.
	pub(crate) fn plain_key(provider: &str, key: &str) -> Self {
		Self::new(
			crate::storage::credentials::Credential {
				provider: provider.to_owned(),
				method: API_KEY_METHOD.to_owned(),
				fields: Default::default(),
				secret: "ciphertext".to_owned(),
				key_hint: "...hint".to_owned(),
				position: 0,
				created_at: 1,
				last_used_at: None,
				last_error: None,
			},
			key.to_owned(),
		)
	}
}

#[cfg(test)]
impl Credentials {
	pub(crate) fn with_renewal(mut self, renewal: Renewal) -> Self {
		self.renewal = renewal;
		self
	}

	/// The change that stores a plain API key.
	pub(crate) fn put_key(
		&self,
		owner: &str,
		provider: &str,
		key: &str,
	) -> crate::storage::credentials::CredentialChange {
		self.put(
			owner,
			AccountCredential {
				provider: provider.to_owned(),
				method: API_KEY_METHOD.to_owned(),
				secret: key.to_owned(),
				fields: Default::default(),
			},
		)
		.unwrap()
	}
}

#[cfg(test)]
pub(crate) mod tests {
	use super::*;

	#[test]
	fn test_extract_bearer() {
		assert_eq!(extract_bearer(Some("Bearer abc123")), Some("abc123"));
		assert_eq!(extract_bearer(Some("abc123")), None);
		assert_eq!(extract_bearer(None), None);
	}

	#[test]
	fn test_admin_auth_no_master_key() {
		// Empty master key — only matches empty bearer token
		assert!(!authenticate_admin(Some("Bearer anything"), ""));
	}

	#[test]
	fn test_admin_auth_empty_key_match() {
		assert!(authenticate_admin(Some("Bearer "), ""));
	}

	#[test]
	fn test_admin_auth_valid() {
		assert!(authenticate_admin(Some("Bearer master-secret"), "master-secret"));
	}

	#[test]
	fn test_admin_auth_invalid() {
		assert!(!authenticate_admin(Some("Bearer wrong"), "master-secret"));
	}

	#[test]
	fn test_admin_auth_missing_header() {
		assert!(!authenticate_admin(None, "master-secret"));
	}

	fn cached_credentials(ttl: Duration) -> (Arc<dyn Storage>, Credentials) {
		use base64::Engine;
		let storage: Arc<dyn Storage> = Arc::new(crate::storage::sqlite::SqliteStorage::new(":memory:").unwrap());
		let key = base64::engine::general_purpose::STANDARD.encode([7; 32]);
		let mut credentials = Credentials::new(storage.clone(), Some(&key)).unwrap();
		credentials.ttl = ttl;
		(storage, credentials)
	}

	fn providers(loaded: &[OwnerCredential]) -> Vec<&str> {
		loaded.iter().map(|c| c.record.provider.as_str()).collect()
	}

	// Writing to storage directly bypasses the cache, so a stale load proves no storage call.
	#[test]
	fn test_credential_cache_hits_until_routing_write() {
		use crate::storage::credentials::CredentialChange;
		let (storage, credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		credentials
			.update("a", credentials.put_key("a", "zai", "first-key"))
			.unwrap();
		let first = credentials.load("a").unwrap();
		assert_eq!(first[0].account.secret, "first-key");
		storage
			.update_credentials("a", credentials.put_key("a", "ollama", "bypass-key"))
			.unwrap();
		assert!(Arc::ptr_eq(&first, &credentials.load("a").unwrap()));
		credentials
			.update(
				"a",
				CredentialChange::Record {
					provider: "zai".into(),
					secret: first[0].record.secret.clone(),
					error: None,
				},
			)
			.unwrap();
		assert!(storage.owner_credentials("a").unwrap()[0].last_used_at.is_some());
		assert!(
			Arc::ptr_eq(&first, &credentials.load("a").unwrap()),
			"telemetry must not invalidate"
		);
		credentials
			.update("a", CredentialChange::Order(vec!["ollama".into(), "zai".into()]))
			.unwrap();
		let loaded = credentials.load("a").unwrap();
		assert_eq!(providers(&loaded), ["ollama", "zai"]);
		assert_eq!(loaded[0].account.secret, "bypass-key");
		credentials
			.update("a", credentials.put_key("a", "zai", "second-key"))
			.unwrap();
		assert_eq!(credentials.load("a").unwrap()[1].account.secret, "second-key");
		credentials
			.update("a", CredentialChange::Delete("ollama".into()))
			.unwrap();
		assert_eq!(providers(&credentials.load("a").unwrap()), ["zai"]);
		credentials.update("a", CredentialChange::Clear).unwrap();
		assert!(credentials.load("a").unwrap().is_empty());
	}

	#[test]
	fn test_credential_cache_remembers_owners_without_credentials() {
		let (storage, credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		assert!(credentials.load("a").unwrap().is_empty());
		storage
			.update_credentials("a", credentials.put_key("a", "zai", "bypass-key"))
			.unwrap();
		assert!(credentials.load("a").unwrap().is_empty());
		credentials
			.update("a", credentials.put_key("a", "zai", "admin-key"))
			.unwrap();
		assert_eq!(credentials.load("a").unwrap()[0].account.secret, "admin-key");
	}

	#[test]
	fn test_credential_cache_expires_and_skips_failures() {
		use crate::storage::credentials::CredentialChange;
		let (storage, credentials) = cached_credentials(Duration::ZERO);
		assert!(credentials.load("a").unwrap().is_empty());
		storage
			.update_credentials("a", credentials.put_key("a", "zai", "bypass-key"))
			.unwrap();
		assert_eq!(credentials.load("a").unwrap()[0].account.secret, "bypass-key");

		let (storage, credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		storage
			.update_credentials(
				"a",
				CredentialChange::Put {
					provider: "zai".into(),
					method: API_KEY_METHOD.into(),
					fields: Default::default(),
					secret: "corrupt".into(),
					key_hint: "...hint".into(),
				},
			)
			.unwrap();
		assert!(credentials.load("a").is_err());
		storage
			.update_credentials("a", credentials.put_key("a", "zai", "repaired-key"))
			.unwrap();
		assert_eq!(credentials.load("a").unwrap()[0].account.secret, "repaired-key");
	}

	/// A ChatGPT session as octolib stores it.
	pub(crate) fn session(access_token: &str, expires_at: u64) -> String {
		serde_json::json!({
			"host_id": "urn:uuid:host",
			"registration": {
				"client_id": "client", "subject": "user", "email": "owner@example.com", "id_token": "id-token",
				"access_token": access_token, "refresh_token": format!("refresh-of-{access_token}"),
				"expires_at": expires_at, "scope": "",
			},
		})
		.to_string()
	}

	fn sign_in(credentials: &Credentials, secret: String) {
		sign_in_owner(credentials, "a", secret);
	}

	fn sign_in_owner(credentials: &Credentials, owner: &str, secret: String) {
		let change = credentials
			.put(
				owner,
				AccountCredential {
					provider: "chatgpt".into(),
					method: "login".into(),
					secret,
					fields: Default::default(),
				},
			)
			.unwrap();
		credentials.update(owner, change).unwrap();
	}

	pub(crate) const LATER: u64 = 4_000_000_000;

	/// Credentials whose renewals answer `outcome` and are counted.
	fn renewing(
		outcome: impl Fn() -> anyhow::Result<AccountSession> + Send + Sync + 'static,
	) -> (Arc<Credentials>, Arc<std::sync::atomic::AtomicUsize>) {
		let (_, mut credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
		let counter = calls.clone();
		let outcome = Arc::new(outcome);
		credentials.renewal = Arc::new(move |_| {
			counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
			let outcome = outcome.clone();
			Box::pin(async move {
				tokio::time::sleep(Duration::from_millis(20)).await;
				outcome()
			})
		});
		(Arc::new(credentials), calls)
	}

	fn calls(counter: &std::sync::atomic::AtomicUsize) -> usize {
		counter.load(std::sync::atomic::Ordering::SeqCst)
	}

	#[test]
	fn a_sign_in_shows_its_account_and_hides_every_token() {
		let (_, credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		sign_in(&credentials, session("access", LATER));
		let loaded = credentials.load("a").unwrap();
		assert_eq!(loaded[0].record.key_hint, "owner@example.com");
		assert_eq!(loaded[0].secrets, ["access", "refresh-of-access", "id-token"]);
		assert_eq!(loaded[0].label(), "ChatGPT sign-in");
		assert!(!loaded[0].needs_renewal().unwrap());
		assert!(!OwnerCredential::plain_key("zai", "key").needs_renewal().unwrap());
	}

	#[tokio::test]
	async fn requests_at_once_renew_an_ending_session_once() {
		let (credentials, counter) = renewing(|| AccountSession::from_secret(&session("new", LATER)));
		sign_in(&credentials, session("old", 0));
		assert!(credentials.load("a").unwrap()[0].needs_renewal().unwrap());
		let (first, second) = tokio::join!(
			credentials.renew_session("a", "chatgpt", None),
			credentials.renew_session("a", "chatgpt", None)
		);
		for renewed in [first.unwrap(), second.unwrap()] {
			assert_eq!(renewed[0].session_token().as_deref(), Some("new"));
		}
		assert_eq!(calls(&counter), 1);
	}

	#[tokio::test]
	async fn many_owners_renew_a_few_at_a_time() {
		use std::sync::atomic::{AtomicUsize, Ordering};
		let (_, mut credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		let (running, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
		let (now, peak) = (running.clone(), most.clone());
		credentials.renewal = Arc::new(move |_| {
			let (now, peak) = (now.clone(), peak.clone());
			Box::pin(async move {
				peak.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
				tokio::time::sleep(Duration::from_millis(20)).await;
				now.fetch_sub(1, Ordering::SeqCst);
				AccountSession::from_secret(&session("new", LATER))
			})
		});
		let credentials = Arc::new(credentials);
		let owners: Vec<String> = (0..3 * MAX_RENEWALS_AT_ONCE).map(|n| format!("owner-{n}")).collect();
		for owner in &owners {
			sign_in_owner(&credentials, owner, session("old", 0));
		}
		let renewals = owners
			.iter()
			.map(|owner| credentials.renew_session(owner, "chatgpt", None));
		for renewed in futures_util::future::join_all(renewals).await {
			assert_eq!(renewed.unwrap()[0].session_token().as_deref(), Some("new"));
		}
		assert_eq!(most.load(Ordering::SeqCst), MAX_RENEWALS_AT_ONCE);
	}

	#[tokio::test]
	async fn a_refused_token_is_renewed_only_while_it_is_the_current_one() {
		let (credentials, counter) = renewing(|| AccountSession::from_secret(&session("new", LATER)));
		sign_in(&credentials, session("old", LATER));
		for (rejected, expected) in [(None, 0), (Some("other"), 0), (Some("old"), 1), (Some("old"), 1)] {
			credentials
				.renew_session("a", "chatgpt", rejected.map(str::to_owned))
				.await
				.unwrap();
			assert_eq!(calls(&counter), expected, "{rejected:?}");
		}
	}

	#[tokio::test]
	async fn a_failed_renewal_keeps_the_stored_session() {
		let (credentials, _) = renewing(|| anyhow::bail!("503"));
		sign_in(&credentials, session("old", 0));
		assert!(credentials.renew_session("a", "chatgpt", None).await.is_err());
		assert_eq!(
			credentials.load("a").unwrap()[0].session_token().as_deref(),
			Some("old")
		);
	}

	/// The provider has retired the old tokens by the time the client is gone.
	#[tokio::test]
	async fn a_client_that_hangs_up_does_not_lose_the_new_tokens() {
		let (credentials, counter) = renewing(|| AccountSession::from_secret(&session("new", LATER)));
		sign_in(&credentials, session("old", 0));
		let request = tokio::time::timeout(
			Duration::from_millis(5),
			credentials.renew_session("a", "chatgpt", None),
		);
		assert!(request.await.is_err());
		let renewed = credentials.renew_session("a", "chatgpt", None).await.unwrap();
		assert_eq!(renewed[0].session_token().as_deref(), Some("new"));
		assert_eq!(calls(&counter), 1);
	}

	#[tokio::test]
	async fn a_renewal_never_replaces_what_the_owner_did_meanwhile() {
		use crate::storage::credentials::CredentialChange;
		let (credentials, _) = renewing(|| AccountSession::from_secret(&session("new", LATER)));
		sign_in(&credentials, session("old", 0));
		let (renewed, ()) = tokio::join!(credentials.renew_session("a", "chatgpt", None), async {
			tokio::time::sleep(Duration::from_millis(5)).await;
			sign_in(&credentials, session("signed-in-again", LATER));
		});
		assert_eq!(renewed.unwrap()[0].session_token().as_deref(), Some("signed-in-again"));
		sign_in(&credentials, session("old", 0));
		let (renewed, ()) = tokio::join!(credentials.renew_session("a", "chatgpt", None), async {
			tokio::time::sleep(Duration::from_millis(5)).await;
			credentials
				.update("a", CredentialChange::Delete("chatgpt".into()))
				.unwrap();
		});
		assert!(renewed.unwrap().is_empty());
	}

	#[tokio::test]
	async fn a_started_sign_in_opens_only_for_its_owner_and_in_time() {
		let (_, credentials) = cached_credentials(CREDENTIAL_CACHE_TTL);
		let (url, state) = credentials.begin_sign_in("a", "chatgpt", "octomind").unwrap();
		assert!(url.starts_with("https://"));
		let address = "http://127.0.0.1:47811/callback?code=c&state=other&client_id=c";
		for (owner, state) in [("b", state.as_str()), ("a", ""), ("a", "not base64")] {
			let error = credentials
				.finish_sign_in(owner, "chatgpt", state, address)
				.await
				.unwrap_err();
			assert!(matches!(error, SignInError::Expired), "{owner} {state}");
		}
		let error = credentials
			.finish_sign_in("a", "chatgpt", &state, address)
			.await
			.unwrap_err();
		assert!(error.to_string().contains("state does not match"), "{error}");

		let context = ("a", "chatgpt", "sign-in");
		let mut started: StartedSignIn = serde_json::from_str(&credentials.open(&context, &state).unwrap()).unwrap();
		started.started_at = crate::storage::now_unix() - SIGN_IN_TTL_SECS;
		let state = credentials
			.seal(&context, &serde_json::to_string(&started).unwrap())
			.unwrap();
		let error = credentials
			.finish_sign_in("a", "chatgpt", &state, address)
			.await
			.unwrap_err();
		assert!(matches!(error, SignInError::Expired));
	}
}
