from fastapi import APIRouter
from pydantic import EmailStr

from src.database.connection import SessionDep
from src.database.models import User
from src.utils.time import TimeUtils

router = APIRouter()


@router.post("/signup/", tags=["users"])
async def signup_user(user: User, session: SessionDep) -> dict:
    try:
        user.created_at = TimeUtils.get_current_time()
        session.add(user)
        session.commit()
        session.refresh(user)
        return {
            "message": "User created successfully",
            "user": {"id": user.id, "email": user.email, "name": user.name},
        }
    except Exception as e:
        session.rollback()
        return {"message": str(e), "user": None}


@router.post("/login/", tags=["users"])
async def login_user(user: User, session: SessionDep) -> dict:
    try:
        with session.begin():
            user_db = session.query(User).filter(User.email == user.email).first()
            if not user_db:
                return {"message": "User not found", "user": None}
            if user.password != user_db.password:
                return {"message": "Incorrect password", "user": None}
            user_db.last_login = TimeUtils.get_current_time()
            session.add(user_db)
            session.commit()
            session.refresh(user_db)
            return {"message": "User logged in successfully", "user": user_db}
    except Exception as e:
        session.rollback()
        return {"message": str(e), "user": None}


@router.get("/", tags=["users"])
async def get_user(email: str, session: SessionDep) -> dict:
    try:
        with session.begin():
            user_db = session.query(User).filter(User.email == email).first()
            if not user_db:
                return {"message": "User not found", "user": None}
            return {
                "message": "User found",
                "user": {
                    "id": user_db.id,
                    "email": user_db.email,
                    "name": user_db.name,
                },
            }
    except Exception as e:
        return {"message": str(e), "user": None}


@router.get("/prefs", tags=["users"])
async def get_user_prefs(email: EmailStr, session: SessionDep) -> dict:
    try:
        with session.begin():
            user_db = session.query(User).filter(User.email == email).first()
            if not user_db:
                return {"message": "User not found", "user": None}
            return {
                "message": "User found",
                "user": {
                    "id": user_db.id,
                    "theme_preference": user_db.theme_preference,
                },
            }
    except Exception as e:
        return {"message": str(e), "user": None}
