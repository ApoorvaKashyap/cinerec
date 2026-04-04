from fastapi import APIRouter, Request
from loguru import logger
from rq.worker import Worker

router = APIRouter(tags=["utils"])


@router.get("/")
async def utils() -> dict[str, list[str]]:
    return {"available": ["redis", "workers"]}


@router.get("/redis")
async def redis_health(request: Request) -> dict[str, str]:
    """Check Redis connection status."""
    try:
        conn = request.app.state.queue.connection
        conn.ping()
        logger.info("Redis connection healthy")
        return {"status": "healthy"}
    except Exception as e:
        logger.error(f"Redis connection failed: {e}")
        return {"status": "unhealthy", "error": str(e)}


@router.get("/workers")
async def worker_status(request: Request) -> dict:
    """List all active RQ workers and their current jobs."""
    try:
        conn = request.app.state.queue.connection
        workers = Worker.all(connection=conn)
        return {
            "count": len(workers),
            "workers": [
                {
                    "name": w.name,
                    "state": w.get_state(),
                    "current_job": w.get_current_job_id(),
                    "queues": [q.name for q in w.queues],
                }
                for w in workers
            ],
        }
    except Exception as e:
        logger.error(f"Failed to fetch worker status: {e}")
        return {"count": 0, "workers": [], "error": str(e)}
