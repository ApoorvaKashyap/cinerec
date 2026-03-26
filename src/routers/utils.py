from fastapi import APIRouter, UploadFile
from loguru import logger

from src.database.ingestion import convert_to_parquet

router = APIRouter(tags=["utils"])


@router.get("/")
async def utils() -> dict[str, list[str]]:
    return {"available": ["ingestion"]}


@router.post("/ingestion")
async def create_upload_file(file: UploadFile) -> dict[str, str]:
    if await convert_to_parquet(file):
        logger.warning(f"Failed to convert file {file.filename} to parquet")
        return {"status": "error"}
    logger.info(f"File {file.filename} converted to parquet successfully")
    return {"status": "success"}
