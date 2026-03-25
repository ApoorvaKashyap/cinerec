from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from src.app.auth import (
    create_access_token,
    create_refresh_token,
    hash_password,
    verify_password,
)
from src.app.schemas import AuthResponse, LoginRequest, SignUpRequest
from src.database.connection import SessionDep
from src.database.models import User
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

    return AuthResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id),
        user={"id": user.id, "name": user.name, "email": user.email, "role": user.role},
    )


@router.post("/login", response_model=AuthResponse)
async def login(body: LoginRequest, session: SessionDep) -> AuthResponse:
    user = session.execute(
        select(User).where(User.email == body.email)
    ).scalar_one_or_none()

    # Same error for wrong email or wrong password — don't leak which one
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password"
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Account is deactivated"
        )

    user.last_login = TimeUtils.get_current_time()
    session.add(user)
    session.commit()

    return AuthResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id),
        user={"id": user.id, "name": user.name, "email": user.email, "role": user.role},
    )
