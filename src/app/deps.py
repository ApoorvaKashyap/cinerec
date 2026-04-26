"""Dependencies for the FastAPI application.

This module provides FastAPI dependency functions for authentication
and authorization, such as retrieving the current user from a token
and enforcing admin role requirements.
"""

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select

from src.app.auth import decode_token
from src.database.connection import SessionDep
from src.database.models import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/users/token", auto_error=False)


def get_current_user(
    request: Request,
    session: SessionDep,
    header_token: str | None = Depends(oauth2_scheme),  # noqa: B008
) -> User:
    """Retrieves the current authenticated user.

    This dependency extracts the JWT access token from either the Authorization
    header (Bearer token) or the "access_token" cookie. It then decodes the
    token, validates it, and fetches the corresponding active user from the
    database.

    Args:
        request: The current FastAPI request object.
        session: The database session dependency.
        header_token: The token extracted from the Authorization header by OAuth2PasswordBearer.

    Returns:
        User: The authenticated and active user object.

    Raises:
        HTTPException: If the token is missing, expired, invalid, or if the user is not found or deactivated.
    """
    token = header_token or request.cookies.get("access_token")

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_token(token)
        user_id = int(payload["sub"])
    except jwt.ExpiredSignatureError as err:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from err
    except (jwt.InvalidTokenError, KeyError) as err:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from err

    user = session.execute(select(User).where(User.id == user_id)).scalar_one_or_none()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated",
        )

    return user


def require_admin(user: User = Depends(get_current_user)) -> User:  # noqa: B008
    """Ensures the current user has administrative privileges.

    This dependency builds upon `get_current_user` and further validates
    that the authenticated user's role is set to "admin".

    Args:
        user: The currently authenticated user, resolved via `get_current_user`.

    Returns:
        User: The authenticated user object if they have admin privileges.

    Raises:
        HTTPException: If the user is not an admin (403).
    """
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admins only",
        )
    return user
