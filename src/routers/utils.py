from fastapi import APIRouter, UploadFile

from src.database.ingestion import convert_to_parquet

router = APIRouter(tags=["utils"])


@router.get("/")
async def utils() -> dict[str, list[str]]:
    return {"available": ["ingestion"]}


@router.post("/ingestion")
async def create_upload_file(file: UploadFile) -> dict[str, str]:
    if await convert_to_parquet(file):
        return {"status": "error"}
    return {"status": "success"}
