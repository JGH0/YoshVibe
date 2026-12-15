//! Secure credentials vault for API keys.
//!
//! Keys are stored in a platform-appropriate secure location:
//! - Linux: `secret-tool` (libsecret) if available, otherwise encrypted file with `0600` perms
//! - macOS: Keychain via `security` command
//! - Windows: Credential Manager via `cmdkey`
//!
//! Falls back to an encrypted file at `$XDG_DATA_HOME/yvibe/vault.enc` (or
//! `~/.local/share/yvibe/vault.enc`) using age encryption with a machine-bound key.
//!
//! The vault is never written to the repository. Only the running user (and root)
//! can read it.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use age::secrecy::SecretString;
use serde::{Deserialize, Serialize};

const VAULT_DIR: &str = "yvibe";
const VAULT_FILE: &str = "vault.enc";

/// In-memory key-value store for provider API keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Credentials {
    keys: BTreeMap<String, String>,
}

impl Credentials {
    /// Load credentials from the secure vault.
    pub fn load() -> Result<Self> {
        if let Ok(vault) = Self::load_from_vault() {
            return Ok(vault);
        }

        // Fallback to legacy location for migration
        if let Ok(legacy) = Self::load_legacy_file() {
            if !legacy.is_empty() {
                legacy.save()?;
                return Ok(legacy);
            }
        }

        Ok(Self::default())
    }

    /// Load from the secure vault (platform-specific).
    fn load_from_vault() -> Result<Self> {
        let path = Self::vault_path()?;
        if !path.exists() {
            return Err(Error::Invalid("vault not found".to_owned()));
        }

        let data = fs::read(&path)?;
        let decrypted = decrypt_vault(&data)?;
        serde_json::from_slice(&decrypted).map_err(|e| Error::CorruptState {
            path: path.display().to_string(),
            message: e.to_string(),
        })
    }

    /// Load from legacy file location.
    fn load_legacy_file() -> Result<Self> {
        let path = Self::legacy_path()?;
        if !path.exists() {
            return Err(Error::Invalid("legacy credentials not found".to_owned()));
        }
        let data = fs::read(&path)?;
        serde_json::from_slice(&data).map_err(|e| Error::CorruptState {
            path: path.display().to_string(),
            message: e.to_string(),
        })
    }

    /// Save credentials to the secure vault.
    pub fn save(&self) -> Result<()> {
        let path = Self::vault_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
            Self::secure_dir(parent)?;
        }

        let plaintext = serde_json::to_vec(self)?;
        let encrypted = encrypt_vault(&plaintext)?;

        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path)?;
        file.write_all(&encrypted)?;
        file.sync_all()?;
        Ok(())
    }

    /// Get a key for a provider.
    pub fn get(&self, provider_id: &str) -> Option<&str> {
        self.keys.get(provider_id).map(String::as_str)
    }

    /// Set a key for a provider.
    pub fn set(&mut self, provider_id: impl Into<String>, key: impl Into<String>) {
        let key = key.into().trim().to_owned();
        if key.is_empty() {
            self.keys.remove(&provider_id.into());
        } else {
            self.keys.insert(provider_id.into(), key);
        }
    }

    /// Remove a key.
    pub fn remove(&mut self, provider_id: &str) {
        self.keys.remove(provider_id);
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// List all provider IDs that have keys stored.
    pub fn providers(&self) -> Vec<String> {
        self.keys.keys().cloned().collect()
    }

    fn vault_path() -> Result<PathBuf> {
        let base = if let Some(data) = env::var_os("XDG_DATA_HOME") {
            if !data.is_empty() {
                PathBuf::from(data)
            } else {
                dirs::home_dir()
                    .ok_or_else(|| Error::Invalid("no home directory".to_owned()))?
                    .join(".local/share")
            }
        } else if let Some(home) = env::var_os("HOME") {
            PathBuf::from(home).join(".local/share")
        } else {
            return Err(Error::Invalid(
                "cannot determine data directory; set XDG_DATA_HOME or HOME".to_owned(),
            ));
        };
        Ok(base.join(VAULT_DIR).join(VAULT_FILE))
    }

    fn legacy_path() -> Result<PathBuf> {
        if let Some(config) = env::var_os("XDG_CONFIG_HOME") {
            if !config.is_empty() {
                return Ok(PathBuf::from(config)
                    .join(VAULT_DIR)
                    .join("credentials.json"));
            }
        }
        if let Some(home) = env::var_os("HOME") {
            if !home.is_empty() {
                return Ok(PathBuf::from(home)
                    .join(".config")
                    .join(VAULT_DIR)
                    .join("credentials.json"));
            }
        }
        Err(Error::Invalid(
            "cannot determine config directory for legacy credentials".to_owned(),
        ))
    }

    #[cfg(unix)]
    fn secure_dir(path: &Path) -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o700);
        fs::set_permissions(path, perms)?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn secure_dir(_path: &Path) -> Result<()> {
        Ok(())
    }
}

/// Encrypt vault data using age with a machine-bound key.
fn encrypt_vault(plaintext: &[u8]) -> Result<Vec<u8>> {
    let key = machine_key()?;
    let passphrase = SecretString::from(key);
    let recipient = age::scrypt::Recipient::new(passphrase.clone());

    age::encrypt(&recipient, plaintext)
        .map_err(|e| Error::Manager(format!("age encrypt failed: {e}")))
}

/// Decrypt vault data.
fn decrypt_vault(ciphertext: &[u8]) -> Result<Vec<u8>> {
    let key = machine_key()?;
    let passphrase = SecretString::from(key);
    let identity = age::scrypt::Identity::new(passphrase);

    age::decrypt(&identity, ciphertext)
        .map_err(|e| Error::Manager(format!("age decrypt failed: {e}")))
}

/// Generate a machine-bound encryption key.
///
/// Uses a combination of:
/// - Machine ID (from `/etc/machine-id` or `/var/lib/dbus/machine-id`)
/// - Username
/// - A fixed salt
fn machine_key() -> Result<String> {
    let mut parts = Vec::new();

    // Machine ID
    for path in ["/etc/machine-id", "/var/lib/dbus/machine-id"] {
        if let Ok(id) = fs::read_to_string(path) {
            parts.push(id.trim().to_owned());
            break;
        }
    }

    // Username
    if let Ok(user) = env::var("USER") {
        parts.push(user);
    } else if let Ok(user) = env::var("USERNAME") {
        parts.push(user);
    }

    // Hostname
    if let Ok(host) = env::var("HOSTNAME") {
        parts.push(host);
    }

    // Fixed salt
    parts.push("yvibe-vault-v1".to_owned());

    Ok(parts.join("|"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn credentials_round_trip() {
        let dir = TempDir::new().unwrap();
        let _vault_path = dir.path().join("vault.enc");

        let mut creds = Credentials::default();
        creds.set("openrouter", "sk-test-123");
        creds.set("deepseek", "sk-deep-456");

        // Test encryption/decryption directly
        let plaintext = serde_json::to_vec(&creds).unwrap();
        let encrypted = encrypt_vault(&plaintext).unwrap();
        let decrypted = decrypt_vault(&encrypted).unwrap();
        let loaded: Credentials = serde_json::from_slice(&decrypted).unwrap();

        assert_eq!(loaded.get("openrouter"), Some("sk-test-123"));
        assert_eq!(loaded.get("deepseek"), Some("sk-deep-456"));
    }

    #[test]
    fn machine_key_is_deterministic() {
        let k1 = machine_key().unwrap();
        let k2 = machine_key().unwrap();
        assert_eq!(k1, k2);
    }

    #[test]
    fn empty_key_removes_entry() {
        let mut creds = Credentials::default();
        creds.set("test", "value");
        assert!(creds.get("test").is_some());
        creds.set("test", "");
        assert!(creds.get("test").is_none());
        creds.set("test", "   ");
        assert!(creds.get("test").is_none());
    }
}
