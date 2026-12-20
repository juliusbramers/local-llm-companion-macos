use std::fmt;
use std::sync::{Arc, RwLock};

use local_llm_core::{AuthStore, hash_token};
use subtle::ConstantTimeEq;

use crate::error::{ServiceError, ServiceResult};

/// Maximum accepted length (in bytes) of an `Authorization` header value.
///
/// Rejecting oversized headers before hashing prevents trivial CPU DoS against
/// SHA-256 verification.
pub const MAX_AUTH_HEADER_BYTES: usize = 512;

/// In-memory representation of the single active API key digest.
#[derive(Clone, PartialEq, Eq)]
pub struct VerifiedKey {
    pub key_id: String,
    pub digest: [u8; 32],
}

impl fmt::Debug for VerifiedKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifiedKey")
            .field("key_id", &self.key_id)
            .field("digest", &"[REDACTED]")
            .finish()
    }
}

/// Thread-safe holder for the single active API key digest.
///
/// Supports zero-downtime hot-swapping via [`ActiveKeyState::reload_from_store`].
#[derive(Clone, Default)]
pub struct ActiveKeyState {
    inner: Arc<RwLock<Option<VerifiedKey>>>,
}

impl fmt::Debug for ActiveKeyState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key_id = self.active_key_id();
        f.debug_struct("ActiveKeyState")
            .field("active_key_id", &key_id)
            .finish()
    }
}

impl ActiveKeyState {
    /// Creates a fail-closed key state with no active key loaded.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Initializes key state from an optional [`AuthStore`].
    pub fn from_store(store: Option<&AuthStore>) -> ServiceResult<Self> {
        let state = Self::empty();
        state.reload_from_store(store)?;
        Ok(state)
    }

    /// Returns the currently active key identifier, if any key is loaded.
    pub fn active_key_id(&self) -> Option<String> {
        let guard = self.inner.read().ok()?;
        guard.as_ref().map(|k| k.key_id.clone())
    }

    /// Verifies an HTTP `Authorization` header value in constant time.
    ///
    /// Returns `Some(key_id)` on a valid match and `None` on missing, malformed,
    /// mismatched, oversized, or unloaded key states (fail-closed).
    pub fn verify_header(&self, auth_header: Option<&str>) -> Option<String> {
        let raw_header = auth_header?;
        let token = parse_bearer_token(raw_header)?;
        let candidate_digest = hash_token(token);

        let guard = self.inner.read().ok()?;
        let active = guard.as_ref()?;

        if bool::from(active.digest.ct_eq(&candidate_digest)) {
            Some(active.key_id.clone())
        } else {
            None
        }
    }

    /// Atomically swaps the in-memory active key with zero downtime.
    ///
    /// Passing `None` clears the active key (returning the gateway to fail-closed
    /// authentication). If decoding `store` fails, the previous key remains intact.
    pub fn reload_from_store(&self, store: Option<&AuthStore>) -> ServiceResult<()> {
        let next = match store {
            Some(auth_store) => {
                let digest = auth_store.decode_digest_hex()?;
                Some(VerifiedKey {
                    key_id: auth_store.key_id.clone(),
                    digest,
                })
            }
            None => None,
        };

        let mut guard = self
            .inner
            .write()
            .map_err(|_| ServiceError::Gateway("active key lock poisoned".to_string()))?;
        *guard = next;
        Ok(())
    }
}

/// Parses an RFC 9110 `Authorization: Bearer <token>` header value.
///
/// - Rejects headers larger than [`MAX_AUTH_HEADER_BYTES`] bytes before hashing.
/// - Matches the `Bearer` authentication scheme case-insensitively.
/// - Trims surrounding ASCII whitespace and rejects empty tokens or tokens
///   containing internal whitespace.
pub fn parse_bearer_token(header_val: &str) -> Option<&str> {
    if header_val.len() > MAX_AUTH_HEADER_BYTES {
        return None;
    }

    let trimmed = header_val.trim();
    let (scheme, rest) = trimmed.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }

    let token = rest.trim();
    if token.is_empty() || token.chars().any(char::is_whitespace) {
        return None;
    }

    Some(token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use local_llm_core::generate_api_key;

    #[test]
    fn parse_bearer_token_handles_case_and_whitespace() {
        assert_eq!(
            parse_bearer_token("Bearer sk-local-abc"),
            Some("sk-local-abc")
        );
        assert_eq!(
            parse_bearer_token("bearer sk-local-abc"),
            Some("sk-local-abc")
        );
        assert_eq!(
            parse_bearer_token("BEARER   sk-local-abc  "),
            Some("sk-local-abc")
        );
        assert_eq!(
            parse_bearer_token("  bEaReR\tsk-local-abc\t"),
            Some("sk-local-abc")
        );
    }

    #[test]
    fn parse_bearer_token_rejects_malformed_and_oversized() {
        assert_eq!(parse_bearer_token(""), None);
        assert_eq!(parse_bearer_token("Bearer"), None);
        assert_eq!(parse_bearer_token("Bearer   "), None);
        assert_eq!(parse_bearer_token("Basic dXNlcjpwYXNz"), None);
        assert_eq!(parse_bearer_token("Bearer tok1 tok2"), None);

        let oversized = format!("Bearer {}", "a".repeat(MAX_AUTH_HEADER_BYTES));
        assert!(oversized.len() > MAX_AUTH_HEADER_BYTES);
        assert_eq!(parse_bearer_token(&oversized), None);
    }

    #[test]
    fn verify_header_fail_closed_and_hot_reload() {
        let state = ActiveKeyState::empty();
        let (raw1, store1) = generate_api_key();
        let (raw2, store2) = generate_api_key();

        let header1 = format!("Bearer {raw1}");
        let header2 = format!("bearer {raw2}");

        // Fail-closed when no key is loaded.
        assert_eq!(state.verify_header(Some(&header1)), None);
        assert_eq!(state.verify_header(None), None);

        // Load key 1.
        state.reload_from_store(Some(&store1)).expect("load key 1");
        assert_eq!(
            state.verify_header(Some(&header1)),
            Some(store1.key_id.clone())
        );
        assert_eq!(state.verify_header(Some(&header2)), None);
        assert_eq!(state.verify_header(Some("Bearer wrong-key")), None);

        // Hot-swap to key 2 immediately invalidates key 1.
        state.reload_from_store(Some(&store2)).expect("load key 2");
        assert_eq!(state.verify_header(Some(&header1)), None);
        assert_eq!(
            state.verify_header(Some(&header2)),
            Some(store2.key_id.clone())
        );

        // Clearing store returns to fail-closed.
        state.reload_from_store(None).expect("clear key");
        assert_eq!(state.verify_header(Some(&header2)), None);
        assert_eq!(state.active_key_id(), None);
    }

    #[test]
    fn debug_output_redacts_digest() {
        let (_, store) = generate_api_key();
        let digest = store.decode_digest_hex().expect("digest");
        let verified = VerifiedKey {
            key_id: store.key_id.clone(),
            digest,
        };
        let rendered = format!("{verified:?}");
        assert!(rendered.contains("REDACTED"));
        assert!(!rendered.contains(&store.sha256_hex));
    }
}
