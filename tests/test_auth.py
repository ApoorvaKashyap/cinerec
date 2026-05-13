"""Tests for JWT and password hashing utilities in src.app.auth."""

import jwt
import pytest

from src.app.auth import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from src.constants import ALGORITHM, SECRET_KEY


class TestPasswordHashing:
    """Tests for hash_password() and verify_password()."""

    def test_hash_produces_non_empty_string(self):
        """Hashing a password should return a non-empty string."""
        hashed = hash_password("mysecretpassword")
        assert isinstance(hashed, str)
        assert len(hashed) > 0

    def test_hash_differs_from_plaintext(self):
        """The hash should not equal the original password."""
        pw = "mysecretpassword"
        assert hash_password(pw) != pw

    def test_two_hashes_of_same_password_differ(self):
        """Each hash call should produce a unique salt, so hashes differ."""
        pw = "samepassword"
        assert hash_password(pw) != hash_password(pw)

    def test_verify_correct_password_returns_true(self):
        """verify_password should return True for the correct password."""
        pw = "correcthorsebatterystaple"
        hashed = hash_password(pw)
        assert verify_password(pw, hashed) is True

    def test_verify_wrong_password_returns_false(self):
        """verify_password should return False for an incorrect password."""
        hashed = hash_password("correctpassword")
        assert verify_password("wrongpassword", hashed) is False

    def test_verify_empty_password_returns_false(self):
        """verify_password should return False for an empty password."""
        hashed = hash_password("somepassword")
        assert verify_password("", hashed) is False


class TestJWTTokens:
    """Tests for create_access_token(), create_refresh_token(), and decode_token()."""

    def test_create_access_token_returns_string(self):
        """create_access_token should return a non-empty string."""
        token = create_access_token(user_id=1, role="user")
        assert isinstance(token, str)
        assert len(token) > 0

    def test_access_token_contains_correct_sub(self):
        """Decoded access token should have the correct user ID as 'sub'."""
        token = create_access_token(user_id=42, role="user")
        payload = decode_token(token)
        assert payload["sub"] == "42"

    def test_access_token_contains_role(self):
        """Decoded access token should contain the user's role."""
        token = create_access_token(user_id=1, role="admin")
        payload = decode_token(token)
        assert payload["role"] == "admin"

    def test_access_token_type_is_access(self):
        """Decoded access token should have 'type': 'access'."""
        token = create_access_token(user_id=1, role="user")
        payload = decode_token(token)
        assert payload["type"] == "access"

    def test_create_refresh_token_returns_string(self):
        """create_refresh_token should return a non-empty string."""
        token = create_refresh_token(user_id=1)
        assert isinstance(token, str)
        assert len(token) > 0

    def test_refresh_token_type_is_refresh(self):
        """Decoded refresh token should have 'type': 'refresh'."""
        token = create_refresh_token(user_id=5)
        payload = decode_token(token)
        assert payload["type"] == "refresh"

    def test_refresh_token_contains_correct_sub(self):
        """Decoded refresh token should have the correct user ID as 'sub'."""
        token = create_refresh_token(user_id=99)
        payload = decode_token(token)
        assert payload["sub"] == "99"

    def test_decode_invalid_token_raises(self):
        """decode_token should raise on a clearly invalid token."""
        with pytest.raises(jwt.InvalidTokenError):
            decode_token("this.is.not.a.valid.jwt")

    def test_decode_expired_token_raises(self):
        """decode_token should raise ExpiredSignatureError on an expired token."""
        from datetime import UTC, datetime, timedelta

        payload = {
            "sub": "1",
            "type": "access",
            "exp": datetime.now(UTC) - timedelta(seconds=1),
        }
        expired_token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
        with pytest.raises(jwt.ExpiredSignatureError):
            decode_token(expired_token)

    def test_decode_token_with_wrong_secret_raises(self):
        """Tokens signed with a different secret should fail decoding."""
        payload = {"sub": "1", "type": "access"}
        token = jwt.encode(
            payload, "wrong_secret_key_that_is_32bytes!", algorithm=ALGORITHM
        )
        with pytest.raises(jwt.InvalidTokenError):
            decode_token(token)
