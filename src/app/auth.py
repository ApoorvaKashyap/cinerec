"""Authentication utilities for the FastAPI application.

This module provides functions for hashing and verifying passwords,
as well as generating and decoding JSON Web Tokens (JWT) for authentication.
"""

from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash

from src.constants import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    ALGORITHM,
    REFRESH_TOKEN_EXPIRE_DAYS,
    SECRET_KEY,
)

password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Hashes a plaintext password.

    Args:
        password: The plaintext password to hash.

    Returns:
        str: The hashed password string.
    """
    return password_hash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    """Verifies a plaintext password against a hashed password.

    Args:
        password: The plaintext password to verify.
        hashed_password: The hashed password string to compare against.

    Returns:
        bool: True if the password matches the hash, False otherwise.
    """
    return password_hash.verify(password, hashed_password)


def create_access_token(user_id: int, role: str) -> str:
    """Creates a short-lived JWT access token for a user.

    Args:
        user_id: The ID of the user.
        role: The role of the user (e.g., 'user', 'admin').

    Returns:
        str: The encoded JWT access token string.
    """
    expire = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": str(user_id),
        "role": role,
        "exp": expire,
        "type": "access",
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def create_refresh_token(user_id: int) -> str:
    """Creates a long-lived JWT refresh token for a user.

    Args:
        user_id: The ID of the user.

    Returns:
        str: The encoded JWT refresh token string.
    """
    expire = datetime.now(UTC) + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    payload = {
        "sub": str(user_id),
        "exp": expire,
        "type": "refresh",
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """Decodes and validates a JWT.

    Args:
        token: The JWT string to decode.

    Returns:
        dict: The decoded token payload.

    Raises:
        jwt.ExpiredSignatureError: If the token has expired.
        jwt.InvalidTokenError: If the token is invalid or malformed.
    """
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
