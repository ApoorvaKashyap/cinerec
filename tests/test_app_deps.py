"""Tests for app dependencies."""

import pytest
from fastapi import HTTPException, Request
from unittest.mock import MagicMock

from src.app.deps import get_current_user, require_admin
from src.app.auth import create_access_token
from src.database.models import User


@pytest.fixture
def mock_request():
    request = MagicMock(spec=Request)
    request.cookies = {}
    return request


@pytest.fixture
def active_user(db_session):
    user = User(
        email="active@example.com",
        name="Active User",
        password_hash="hash",
        is_active=True,
        role="user",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


@pytest.fixture
def inactive_user(db_session):
    user = User(
        email="inactive@example.com",
        name="Inactive User",
        password_hash="hash",
        is_active=False,
        role="user",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


@pytest.fixture
def admin_user(db_session):
    user = User(
        email="admin@example.com",
        name="Admin User",
        password_hash="hash",
        is_active=True,
        role="admin",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


def test_get_current_user_no_token(mock_request, db_session):
    with pytest.raises(HTTPException) as exc:
        get_current_user(request=mock_request, session=db_session, header_token=None)
    assert exc.value.status_code == 401
    assert exc.value.detail == "Not authenticated"


def test_get_current_user_invalid_token(mock_request, db_session):
    with pytest.raises(HTTPException) as exc:
        get_current_user(
            request=mock_request, session=db_session, header_token="invalid.token.here"
        )
    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid token"


def test_get_current_user_expired_token(mock_request, db_session, active_user):
    from datetime import datetime, UTC, timedelta
    import jwt
    from src.constants import SECRET_KEY, ALGORITHM

    # Create an expired token manually
    expire = datetime.now(UTC) - timedelta(minutes=10)
    payload = {
        "sub": str(active_user.id),
        "role": active_user.role,
        "exp": expire,
        "type": "access",
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    with pytest.raises(HTTPException) as exc:
        get_current_user(request=mock_request, session=db_session, header_token=token)
    assert exc.value.status_code == 401
    assert exc.value.detail == "Token has expired"


def test_get_current_user_user_not_found(mock_request, db_session):
    token = create_access_token(user_id=999, role="user")
    with pytest.raises(HTTPException) as exc:
        get_current_user(request=mock_request, session=db_session, header_token=token)
    assert exc.value.status_code == 401
    assert exc.value.detail == "User not found"


def test_get_current_user_inactive(mock_request, db_session, inactive_user):
    token = create_access_token(user_id=inactive_user.id, role=inactive_user.role)
    with pytest.raises(HTTPException) as exc:
        get_current_user(request=mock_request, session=db_session, header_token=token)
    assert exc.value.status_code == 403
    assert exc.value.detail == "Account is deactivated"


def test_get_current_user_success(mock_request, db_session, active_user):
    token = create_access_token(user_id=active_user.id, role=active_user.role)
    user = get_current_user(
        request=mock_request, session=db_session, header_token=token
    )
    assert user.id == active_user.id
    assert user.email == active_user.email


def test_require_admin_not_admin(active_user):
    with pytest.raises(HTTPException) as exc:
        require_admin(user=active_user)
    assert exc.value.status_code == 403
    assert exc.value.detail == "Admins only"


def test_require_admin_success(admin_user):
    user = require_admin(user=admin_user)
    assert user.id == admin_user.id
