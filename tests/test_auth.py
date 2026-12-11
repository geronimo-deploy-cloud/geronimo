"""Tests for geronimo.serving.auth module."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from geronimo.serving.auth.keys import APIKey, APIKeyManager
from geronimo.serving.auth.config import AuthConfig


class TestAPIKey:
    """Tests for APIKey dataclass."""

    def test_api_key_creation(self):
        """Test creating an API key."""
        key = APIKey(
            key_id="abc123",
            name="test-key",
            key_hash="hash123",
            scopes=["predict"],
        )
        assert key.key_id == "abc123"
        assert key.name == "test-key"
        assert key.enabled is True

    def test_api_key_is_valid(self):
        """Test key validity checks."""
        key = APIKey(
            key_id="abc",
            name="test",
            key_hash="hash",
            scopes=["predict"],
        )
        assert key.is_valid() is True

    def test_api_key_disabled(self):
        """Test disabled key is not valid."""
        key = APIKey(
            key_id="abc",
            name="test",
            key_hash="hash",
            enabled=False,
        )
        assert key.is_valid() is False

    def test_api_key_expired(self):
        """Test expired key is not valid."""
        key = APIKey(
            key_id="abc",
            name="test",
            key_hash="hash",
            expires_at=datetime.now(timezone.utc) - timedelta(days=1),
        )
        assert key.is_valid() is False

    def test_api_key_has_scope(self):
        """Test scope checking."""
        key = APIKey(
            key_id="abc",
            name="test",
            key_hash="hash",
            scopes=["predict", "batch"],
        )
        assert key.has_scope("predict") is True
        assert key.has_scope("batch") is True
        assert key.has_scope("admin") is False

    def test_api_key_wildcard_scope(self):
        """Test wildcard scope."""
        key = APIKey(
            key_id="abc",
            name="test",
            key_hash="hash",
            scopes=["*"],
        )
        assert key.has_scope("anything") is True

    def test_api_key_to_dict(self):
        """Test serialization to dict."""
        key = APIKey(
            key_id="abc",
            name="test",
            key_hash="hash",
            scopes=["predict"],
        )
        d = key.to_dict()
        assert d["key_id"] == "abc"
        assert d["name"] == "test"
        assert d["scopes"] == ["predict"]

    def test_api_key_from_dict(self):
        """Test deserialization from dict."""
        d = {
            "key_id": "xyz",
            "name": "loaded",
            "key_hash": "hash",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": None,
            "scopes": ["predict"],
            "enabled": True,
        }
        key = APIKey.from_dict(d)
        assert key.key_id == "xyz"
        assert key.name == "loaded"


class TestAPIKeyManager:
    """Tests for APIKeyManager."""

    def test_create_key(self, temp_dir: Path):
        """Test creating a new API key."""
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        
        raw_key, api_key = manager.create_key("test-key", scopes=["predict"])
        
        assert raw_key.startswith("gdc_")
        assert api_key.name == "test-key"
        assert api_key.scopes == ["predict"]
        assert keys_file.exists()

    def test_validate_key(self, temp_dir: Path):
        """Test validating a key."""
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        
        raw_key, _ = manager.create_key("test-key")
        validated = manager.validate(raw_key)
        
        assert validated is not None
        assert validated.name == "test-key"

    def test_validate_invalid_key(self, temp_dir: Path):
        """Test that invalid keys are rejected."""
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        
        assert manager.validate("invalid") is None
        assert manager.validate("gdc_invalid") is None
        assert manager.validate("grn_legacy_key") is None
        assert manager.validate("") is None
        assert manager.validate(None) is None

    def test_revoke_key(self, temp_dir: Path):
        """Test revoking a key."""
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        
        raw_key, api_key = manager.create_key("test-key")
        manager.revoke(api_key.key_id)
        
        # Key should no longer validate
        assert manager.validate(raw_key) is None

    def test_delete_key(self, temp_dir: Path):
        """Test deleting a key."""
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        
        _, api_key = manager.create_key("test-key")
        assert len(manager.list_keys()) == 1
        
        manager.delete(api_key.key_id)
        assert len(manager.list_keys()) == 0

    def test_list_keys(self, temp_dir: Path):
        """Test listing all keys."""
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        
        manager.create_key("key1")
        manager.create_key("key2")
        manager.create_key("key3")
        
        keys = manager.list_keys()
        assert len(keys) == 3

    def test_persistence(self, temp_dir: Path):
        """Test keys persist across manager instances."""
        keys_file = temp_dir / "keys.json"
        
        # Create keys with first manager
        manager1 = APIKeyManager(str(keys_file))
        raw_key, _ = manager1.create_key("persistent-key")
        
        # Load with new manager
        manager2 = APIKeyManager(str(keys_file))
        validated = manager2.validate(raw_key)
        
        assert validated is not None
        assert validated.name == "persistent-key"

    def test_hot_reload_on_external_update(self, temp_dir: Path):
        """Test validate() picks up keys added or removed externally on disk."""
        keys_file = temp_dir / "keys.json"
        writer = APIKeyManager(str(keys_file))
        raw_key1, key1 = writer.create_key("key-1")

        # Reader loads initial state
        reader = APIKeyManager(str(keys_file))
        assert reader.validate(raw_key1) is not None

        # External writer adds a second key
        raw_key2, _ = writer.create_key("key-2")
        validated2 = reader.validate(raw_key2)
        assert validated2 is not None
        assert validated2.name == "key-2"

        # External writer deletes the first key
        writer.delete(key1.key_id)
        assert reader.validate(raw_key1) is None
        assert reader.validate(raw_key2) is not None

    def test_hot_reload_on_k8s_symlink_swap(self, temp_dir: Path):
        """Test validate() reloads when keys.json target changes via atomic symlink swap."""
        v1_dir = temp_dir / "..v1"
        v2_dir = temp_dir / "..v2"
        v1_dir.mkdir()
        v2_dir.mkdir()

        # Populate v1 keys.json
        v1_manager = APIKeyManager(str(v1_dir / "keys.json"))
        raw_key1, _ = v1_manager.create_key("v1-key")

        # Populate v2 keys.json with a different key
        v2_manager = APIKeyManager(str(v2_dir / "keys.json"))
        raw_key2, _ = v2_manager.create_key("v2-key")

        # Mimic kubelet layout: ..data -> ..v1, keys.json -> ..data/keys.json
        data_link = temp_dir / "..data"
        data_link.symlink_to(v1_dir)
        keys_link = temp_dir / "keys.json"
        keys_link.symlink_to(data_link / "keys.json")

        reader = APIKeyManager(str(keys_link))
        assert reader.validate(raw_key1) is not None
        assert reader.validate(raw_key2) is None

        # Atomic symlink swap: ..data -> ..v2
        tmp_link = temp_dir / "..data_tmp"
        tmp_link.symlink_to(v2_dir)
        tmp_link.replace(data_link)

        assert reader.validate(raw_key1) is None
        validated2 = reader.validate(raw_key2)
        assert validated2 is not None
        assert validated2.name == "v2-key"

    def test_hot_reload_handles_missing_and_invalid_file_safely(self, temp_dir: Path):
        """Test validate() handles file appearing later, disappearing briefly, or corrupt JSON."""
        keys_file = temp_dir / "keys.json"

        # Starts with no file present
        reader = APIKeyManager(str(keys_file))
        assert reader.validate("gdc_nonexistent") is None

        # File appears later
        writer = APIKeyManager(str(keys_file))
        raw_key, _ = writer.create_key("late-key")
        assert reader.validate(raw_key) is not None

        # File temporarily removed — keeps last known-good keys without crashing
        keys_file.unlink()
        assert reader.validate(raw_key) is not None

        # File momentarily contains invalid JSON — keeps last known-good keys
        keys_file.write_text("{corrupt")
        assert reader.validate(raw_key) is not None


class TestAuthConfig:
    """Tests for AuthConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = AuthConfig()
        assert config.enabled is False
        assert config.method == "api_key"
        assert config.header_name == "X-API-Key"

    def test_enabled_config(self):
        """Test enabled configuration."""
        config = AuthConfig(enabled=True, method="api_key")
        assert config.enabled is True
        assert config.method == "api_key"

    def test_jwt_config(self):
        """Test JWT configuration."""
        config = AuthConfig(
            enabled=True,
            method="jwt",
            jwt_secret="secret123",
        )
        assert config.method == "jwt"
        assert config.jwt_secret == "secret123"
