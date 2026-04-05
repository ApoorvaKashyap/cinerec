from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.security import OAuth2PasswordRequestForm
from loguru import logger
from sqlalchemy import delete, select

from src.app.auth import (
    create_access_token,
    create_refresh_token,
    hash_password,
    verify_password,
)
from src.app.deps import get_current_user
from src.app.schemas import (
    AuthResponse,
    ChangePasswordRequest,
    DeleteAccountRequest,
    LoginRequest,
    SignUpRequest,
    UpdatePreferencesRequest,
    UpdateProfileRequest,
    UserProfile,
)
from src.constants import ALLOWED_IMAGE_TYPES, AVATAR_DIR, MAX_AVATAR_SIZE
from src.database.connection import SessionDep
from src.database.models import (
    QuestionnaireResponse,
    Rating,
    User,
    WatchHistory,
    Watchlist,
)
from src.database.movies import get_all_genres
from src.utils.time import TimeUtils

router = APIRouter(prefix="/users", tags=["users"])


@router.post(
    "/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED
)
async def signup(body: SignUpRequest, session: SessionDep) -> AuthResponse:
    # Check if email already exists
    existing = session.execute(
        select(User).where(User.email == body.email)
    ).scalar_one_or_none()
    if existing:
        logger.warning(f"User {body.email} attempted to sign up with an existing email")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    user = User(
        name=body.name,
        email=body.email,
        password_hash=hash_password(body.password),
        created_at=TimeUtils.get_current_time(),
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    logger.info(f"User {user.id} signed up successfully")

    return AuthResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id),
        user={
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "avatar_url": user.avatar_url,
        },
    )


@router.post("/login", response_model=AuthResponse)
async def login(body: LoginRequest, session: SessionDep) -> AuthResponse:
    user = session.execute(
        select(User).where(User.email == body.email)
    ).scalar_one_or_none()

    # Same error for wrong email or wrong password — don't leak which one
    if not user or not verify_password(body.password, user.password_hash):
        logger.warning(
            f"User {body.email} attempted to log in with invalid credentials"
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password"
        )

    if not user.is_active:
        logger.warning(f"User {user.id} attempted to log in but is deactivated")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Account is deactivated"
        )

    user.last_login = TimeUtils.get_current_time()
    session.add(user)
    session.commit()

    logger.info(f"User {user.id} logged in successfully")

    return AuthResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id),
        user={
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "avatar_url": user.avatar_url,
        },
    )


@router.post("/token", include_in_schema=False)
def token(
    form: OAuth2PasswordRequestForm = Depends(),  # noqa: B008
    session: SessionDep = None,
) -> dict:
    """OAuth2 compatible token endpoint for Swagger UI only."""
    user = session.execute(
        select(User).where(User.email == form.username)
    ).scalar_one_or_none()

    if not user or not verify_password(form.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    return {
        "access_token": create_access_token(user.id, user.role),
        "token_type": "bearer",
    }


@router.get("/profile", response_model=UserProfile)
async def get_profile(current_user: User = Depends(get_current_user)) -> UserProfile:  # noqa: B008
    return UserProfile(
        id=current_user.id,
        name=current_user.name,
        email=current_user.email,
        role=current_user.role,
        theme_preference=current_user.theme_preference,
        avatar_url=current_user.avatar_url,
        top_genres=current_user.top_genres.split(",")
        if current_user.top_genres
        else [],
        created_at=current_user.created_at.isoformat(),
    )


@router.patch("/profile", response_model=UserProfile)
async def update_profile(
    body: UpdateProfileRequest,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> UserProfile:
    if not body.name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Name cannot be empty",
        )

    current_user.name = body.name.strip()
    session.add(current_user)
    session.commit()
    session.refresh(current_user)

    logger.info(f"User {current_user.id} updated profile")

    return UserProfile(
        id=current_user.id,
        name=current_user.name,
        email=current_user.email,
        role=current_user.role,
        theme_preference=current_user.theme_preference,
        avatar_url=current_user.avatar_url,
        top_genres=current_user.top_genres.split(",")
        if current_user.top_genres
        else [],
        created_at=current_user.created_at.isoformat(),
    )


@router.post("/avatar", status_code=status.HTTP_200_OK)
async def upload_avatar(
    file: UploadFile = File(...),  # noqa: B008
    session: SessionDep = None,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        logger.warning(
            f"User {current_user.id} uploaded an invalid avatar file "
            f"type: {file.content_type}"
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File type not allowed. Use: {', '.join(ALLOWED_IMAGE_TYPES)}",
        )

    contents = await file.read()
    if len(contents) > MAX_AVATAR_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File size too large. Maximum size is 2MB.",
        )

    for old_file in AVATAR_DIR.glob(f"{current_user.id}_*"):
        old_file.unlink(missing_ok=True)
        logger.info(f"Deleted old avatar: {old_file.name}")

    ext = file.content_type.split("/")[1]
    filename = f"{current_user.id}_{uuid.uuid4().hex[:8]}.{ext}"
    avatar_path = AVATAR_DIR / filename

    with avatar_path.open("wb") as f:
        f.write(contents)

    avatar_url = f"/media/avatars/{filename}"
    current_user.avatar_url = avatar_url
    session.add(current_user)
    session.commit()

    logger.info(f"User {current_user.id} updated avatar")

    return {"avatar_url": avatar_url}


@router.patch("/preferences", response_model=UserProfile)
async def update_preferences(
    body: UpdatePreferencesRequest,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> UserProfile:
    if len(body.top_genres) > 3:
        logger.warning(f"User {current_user.id} tried to set more than 3 top genres")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 3 top genres allowed.",
        )

    available = get_all_genres()
    invalid = [g for g in body.top_genres if g not in available]
    if invalid:
        logger.warning(
            f"User {current_user.id} tried to set invalid genres: {', '.join(invalid)}"
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid genres: {', '.join(invalid)}.",
        )

    if body.theme_preference not in {0, 1, 2}:
        logger.warning(
            f"User {current_user.id} tried to set an invalid theme "
            f"preference: {body.theme_preference}"
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid theme preference. Allowed values are 0, 1, or 2.",
        )

    current_user.top_genres = ",".join(body.top_genres)
    current_user.theme_preference = body.theme_preference
    session.add(current_user)
    session.commit()
    session.refresh(current_user)

    logger.info(f"User {current_user.id} updated preferences")
    return UserProfile(
        id=current_user.id,
        name=current_user.name,
        email=current_user.email,
        role=current_user.role,
        theme_preference=current_user.theme_preference,
        avatar_url=current_user.avatar_url,
        top_genres=current_user.top_genres.split(",")
        if current_user.top_genres
        else [],
        created_at=current_user.created_at.isoformat(),
    )


@router.post("/change-password", status_code=status.HTTP_200_OK)
async def change_password(
    body: ChangePasswordRequest,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict:
    if not verify_password(body.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Current password is incorrect",
        )

    if len(body.new_password) < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be at least 8 characters",
        )

    if body.current_password == body.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from current password",
        )

    current_user.password_hash = hash_password(body.new_password)
    session.add(current_user)
    session.commit()

    logger.info(f"User {current_user.id} changed password")

    return {"message": "Password changed successfully"}


@router.delete("/account", status_code=status.HTTP_200_OK)
async def delete_account(
    body: DeleteAccountRequest,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict:
    if not verify_password(body.password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect password",
        )

    if current_user.avatar_url:
        avatar_path = Path(current_user.avatar_url.lstrip("/"))
        avatar_path.unlink(missing_ok=True)

    session.execute(delete(Rating).where(Rating.user_id == current_user.id))
    session.execute(delete(WatchHistory).where(WatchHistory.user_id == current_user.id))
    session.execute(delete(Watchlist).where(Watchlist.user_id == current_user.id))
    session.execute(
        delete(QuestionnaireResponse).where(
            QuestionnaireResponse.user_id == current_user.id
        )
    )

    session.delete(current_user)
    session.commit()

    logger.info(f"User {current_user.id} deleted account")

    return {"message": "Account deleted successfully"}
