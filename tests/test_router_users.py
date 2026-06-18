"""Tests for users router."""

from src.database.models import User
from src.app.auth import hash_password


def test_register_user(client, db_session):
    response = client.post(
        "/api/v1/users/signup",
        json={
            "email": "newuser@example.com",
            "password": "password123",
            "name": "New User",
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert "access_token" in data
    assert "user" in data
    assert data["user"]["email"] == "newuser@example.com"

    # Check if user exists in db
    user = db_session.query(User).filter_by(email="newuser@example.com").first()
    assert user is not None


def test_register_existing_user(client, db_session):
    user = User(email="exist@example.com", name="Exist", password_hash="hash")
    db_session.add(user)
    db_session.commit()

    response = client.post(
        "/api/v1/users/signup",
        json={
            "email": "exist@example.com",
            "password": "password123",
            "name": "New User",
        },
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "An account with this email already exists"


def test_login_success(client, db_session):
    user = User(
        email="login@example.com",
        name="Login",
        password_hash=hash_password("password123"),
    )
    db_session.add(user)
    db_session.commit()

    response = client.post(
        "/api/v1/users/login",
        json={"email": "login@example.com", "password": "password123"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert "refresh_token" in data
    assert data["token_type"] == "bearer"


def test_login_invalid_password(client, db_session):
    user = User(
        email="login2@example.com",
        name="Login2",
        password_hash=hash_password("password123"),
    )
    db_session.add(user)
    db_session.commit()

    response = client.post(
        "/api/v1/users/login",
        json={"email": "login2@example.com", "password": "wrongpassword"},
    )
    assert response.status_code == 401
    assert "Invalid email or password" in response.json()["detail"]


def test_login_nonexistent_user(client):
    response = client.post(
        "/api/v1/users/login",
        json={"email": "nobody@example.com", "password": "password123"},
    )
    assert response.status_code == 401


def test_refresh_token(client, db_session):
    from src.app.auth import create_refresh_token

    user = User(email="refresh@example.com", name="Refresh", password_hash="hash")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    token = create_refresh_token(user_id=user.id)

    response = client.post("/api/v1/users/refresh", cookies={"refresh_token": token})
    assert response.status_code == 200
    assert "access_token" in response.json()


def test_get_me(client, db_session):
    from src.app.auth import create_access_token

    user = User(email="me@example.com", name="Me", password_hash="hash")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    token = create_access_token(user_id=user.id, role="user")

    response = client.get(
        "/api/v1/users/profile", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert response.status_code == 200
    assert response.json()["email"] == "me@example.com"


def test_update_user_me(client, db_session):
    from src.app.auth import create_access_token

    user = User(email="upd@example.com", name="Upd", password_hash="hash")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    token = create_access_token(user_id=user.id, role="user")
    response = client.patch(
        "/api/v1/users/profile",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "NewName"},
    )
    assert response.status_code == 200
    assert response.json()["name"] == "NewName"


def test_update_preferences(client, db_session):
    from src.app.auth import create_access_token

    user = User(
        email="pref@example.com", name="Pref", password_hash="hash", theme_preference=0
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    token = create_access_token(user_id=user.id, role="user")
    response = client.patch(
        "/api/v1/users/preferences",
        headers={"Authorization": f"Bearer {token}"},
        json={"theme_preference": 1, "top_genres": ["Action", "Comedy"]},
    )
    assert response.status_code == 200
    assert response.json()["theme_preference"] == 1


def test_change_password(client, db_session):
    from src.app.auth import create_access_token, hash_password

    user = User(
        email="pass@example.com", name="Pass", password_hash=hash_password("oldpass")
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    token = create_access_token(user_id=user.id, role="user")
    response = client.post(
        "/api/v1/users/change-password",
        headers={"Authorization": f"Bearer {token}"},
        json={"current_password": "oldpass", "new_password": "newpass!"},
    )
    assert response.status_code == 200


def test_upload_avatar(client, db_session):
    from src.app.auth import create_access_token

    user = User(email="ava@example.com", name="Ava", password_hash="hash")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    token = create_access_token(user_id=user.id, role="user")
    response = client.post(
        "/api/v1/users/avatar",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("avatar.jpg", b"dummy image")},
    )
    assert response.status_code == 200
    assert "avatar_url" in response.json()


def test_delete_account(client, db_session):
    from src.app.auth import create_access_token, hash_password

    user = User(email="del@a.com", name="User", password_hash=hash_password("oldpass"))
    db_session.add(user)
    db_session.commit()
    token = create_access_token(user_id=user.id, role="user")
    response = client.request(
        "DELETE",
        "/api/v1/users/account",
        headers={"Authorization": f"Bearer {token}"},
        json={"password": "oldpass"},
    )
    assert response.status_code == 200


def test_login_deactivated(client, db_session):
    from src.app.auth import hash_password

    user = User(
        email="deact@a.com",
        name="Deact",
        password_hash=hash_password("pass"),
        is_active=False,
    )
    db_session.add(user)
    db_session.commit()
    response = client.post(
        "/api/v1/users/login", json={"email": "deact@a.com", "password": "pass"}
    )
    assert response.status_code == 403


def test_token_endpoint(client, db_session):
    from src.app.auth import hash_password

    user = User(email="tok@a.com", name="Tok", password_hash=hash_password("pass"))
    db_session.add(user)
    db_session.commit()
    response = client.post(
        "/api/v1/users/token", data={"username": "tok@a.com", "password": "wrong"}
    )
    assert response.status_code == 401
    response = client.post(
        "/api/v1/users/token", data={"username": "tok@a.com", "password": "pass"}
    )
    assert response.status_code == 200


def test_update_profile_empty_name(client, db_session):
    from src.app.auth import create_access_token

    user = User(email="empty@a.com", name="User", password_hash="h")
    db_session.add(user)
    db_session.commit()
    token = create_access_token(user_id=user.id, role="user")
    response = client.patch(
        "/api/v1/users/profile",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": ""},
    )
    assert response.status_code == 400


def test_upload_avatar_errors(client, db_session):
    from src.app.auth import create_access_token

    user = User(email="avaerr@a.com", name="User", password_hash="h")
    db_session.add(user)
    db_session.commit()
    token = create_access_token(user_id=user.id, role="user")

    # Invalid file type
    response = client.post(
        "/api/v1/users/avatar",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("test.txt", b"text", "text/plain")},
    )
    assert response.status_code == 400

    # File too large
    response = client.post(
        "/api/v1/users/avatar",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("test.jpg", b"a" * (2 * 1024 * 1024 + 1), "image/jpeg")},
    )
    assert response.status_code == 413


def test_change_password_wrong(client, db_session):
    from src.app.auth import create_access_token, hash_password

    user = User(
        email="passerr@a.com", name="Pass", password_hash=hash_password("oldpass")
    )
    db_session.add(user)
    db_session.commit()
    token = create_access_token(user_id=user.id, role="user")
    response = client.post(
        "/api/v1/users/change-password",
        headers={"Authorization": f"Bearer {token}"},
        json={"current_password": "wrong", "new_password": "newpass!"},
    )
    assert response.status_code == 401
