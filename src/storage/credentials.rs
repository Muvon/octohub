use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Serialize)]
pub struct Credential {
	pub provider: String,
	/// How the owner reaches the provider: an access method id from octolib.
	pub method: String,
	/// What the method needs beside its secret, such as a region.
	pub fields: BTreeMap<String, String>,
	#[serde(skip)]
	pub secret: String,
	pub key_hint: String,
	pub position: i64,
	pub created_at: i64,
	pub last_used_at: Option<i64>,
	pub last_error: Option<CredentialError>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CredentialError {
	pub at: i64,
	pub status: u16,
	pub message: String,
}

pub enum CredentialChange {
	Put {
		provider: String,
		method: String,
		fields: BTreeMap<String, String>,
		secret: String,
		key_hint: String,
	},
	/// Store the new tokens of a sign-in in place of the ones they were made from.
	Renew {
		provider: String,
		previous: String,
		secret: String,
	},
	Delete(String),
	Clear,
	Order(Vec<String>),
	Record {
		provider: String,
		secret: String,
		error: Option<CredentialError>,
	},
}

#[derive(Debug)]
pub enum CredentialInputError {
	NotFound,
	InvalidOrder,
}

impl std::fmt::Display for CredentialInputError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(match self {
			Self::NotFound => "Credential not found",
			Self::InvalidOrder => "Order must be an exact permutation of the owner's providers",
		})
	}
}
impl std::error::Error for CredentialInputError {}

pub fn apply_change(rows: &mut Vec<Credential>, change: CredentialChange) -> Result<()> {
	match change {
		CredentialChange::Put {
			provider,
			method,
			fields,
			secret,
			key_hint,
		} => {
			if let Some(row) = rows.iter_mut().find(|r| r.provider == provider) {
				row.method = method;
				row.fields = fields;
				row.secret = secret;
				row.key_hint = key_hint;
				row.last_error = None;
			} else {
				rows.push(Credential {
					provider,
					method,
					fields,
					secret,
					key_hint,
					position: rows.len() as i64,
					created_at: super::now_unix() as i64,
					last_used_at: None,
					last_error: None,
				});
			}
		}
		CredentialChange::Renew {
			provider,
			previous,
			secret,
		} => {
			// The owner may have signed in again or removed the login meanwhile; theirs wins.
			if let Some(row) = rows.iter_mut().find(|r| r.provider == provider && r.secret == previous) {
				row.secret = secret;
			}
		}
		CredentialChange::Delete(provider) => {
			let index = rows
				.iter()
				.position(|r| r.provider == provider)
				.ok_or(CredentialInputError::NotFound)?;
			rows.remove(index);
		}
		CredentialChange::Clear => rows.clear(),
		CredentialChange::Order(order) => {
			let unique: std::collections::HashSet<_> = order.iter().collect();
			if order.len() != rows.len()
				|| unique.len() != order.len()
				|| rows.iter().any(|r| !unique.contains(&r.provider))
			{
				bail!(CredentialInputError::InvalidOrder);
			}
			for (position, provider) in order.iter().enumerate() {
				let index = rows
					.iter()
					.position(|r| &r.provider == provider)
					.expect("permutation validated");
				rows.swap(position, index);
			}
		}
		CredentialChange::Record {
			provider,
			secret,
			error,
		} => {
			// An in-flight call must not stamp an admin's replacement or resurrect a deleted key.
			if let Some(row) = rows.iter_mut().find(|r| r.provider == provider && r.secret == secret) {
				if let Some(error) = error {
					row.last_error = Some(error);
				} else {
					row.last_used_at = Some(super::now_unix() as i64);
				}
			}
		}
	}
	for (position, row) in rows.iter_mut().enumerate() {
		row.position = position as i64;
	}
	Ok(())
}

/// The `fields` column: JSON, or NULL when the method has none.
pub fn encode_fields(fields: &BTreeMap<String, String>) -> Result<Option<String>> {
	if fields.is_empty() {
		return Ok(None);
	}
	Ok(Some(serde_json::to_string(fields)?))
}

pub fn decode_fields(column: Option<String>) -> Result<BTreeMap<String, String>> {
	column.map_or_else(|| Ok(BTreeMap::new()), |json| Ok(serde_json::from_str(&json)?))
}

pub fn decode_error(at: Option<i64>, status: Option<i64>, message: Option<String>) -> Result<Option<CredentialError>> {
	match (at, status, message) {
		(None, None, None) => Ok(None),
		(Some(at), Some(status), Some(message)) => Ok(Some(CredentialError {
			at,
			status: status.try_into()?,
			message,
		})),
		_ => bail!("Invalid owner credential last_error columns"),
	}
}
