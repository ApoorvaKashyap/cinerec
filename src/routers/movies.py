from fastapi import APIRouter

from src.database.movies import get_all_genres

router = APIRouter(prefix="/movies", tags=["movies"])


@router.get("/genres", response_model=list[str])
async def list_genres() -> list[str]:
    return get_all_genres()
