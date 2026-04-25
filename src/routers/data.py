import asyncio
import json
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, Request, UploadFile
from fastapi.responses import StreamingResponse
from loguru import logger
from rq.job import Job

from src.app.deps import require_admin
from src.constants import PARQUET_DIR
from src.database.ingestion import convert_to_parquet
from src.database.models import User
from src.ml.tasks.worker import run_pipeline_rebuild

router = APIRouter(tags=["data"])

POLL_INTERVAL = 2  # seconds between job status polls


@router.post("/ingestion")
async def create_upload_file(
    file: UploadFile,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict[str, str]:
    exit_code = await convert_to_parquet(file)
    if exit_code == 0:
        logger.warning(
            f"Failed to convert file {file.filename} to parquet by {user.id}"
        )
        return {"status": "error"}
    logger.info(f"File {file.filename} converted to parquet successfully by {user.id}")
    return {"status": "success"}


@router.post("/pipeline/rebuild")
async def trigger_pipeline_rebuild(
    request: Request,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict[str, str]:
    """
    Enqueue a full ML pipeline rebuild via RQ.
    Returns immediately while the rebuild runs in the background.
    """
    queue = request.app.state.queue
    job = queue.enqueue(run_pipeline_rebuild)
    logger.info(f"Pipeline rebuild enqueued by {user.id} — job ID: {job.id}")
    return {"status": "enqueued", "job_id": job.id}


EVAL_BATCH_SIZE = 100  # users per batch — tune based on worker count


@router.post("/evaluation/run")
async def trigger_evaluation(
    request: Request,
    movielens_dir: str,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict[str, str]:
    """
    Split evaluation into batches, enqueue one RQ job per batch,
    then enqueue an aggregator job that depends on all batches.
    Returns the aggregator job_id to use with the SSE stream endpoint.
    """
    from src.ml.evaluation.metrics import load_indexes, sample_users
    from src.ml.evaluation.movielens import load_movielens
    from src.ml.tasks.worker import run_evaluation_aggregate, run_evaluation_batch

    queue = request.app.state.queue

    ratings = load_movielens(movielens_dir)
    user_ids = sample_users(ratings)
    _, _, catalog_size = load_indexes()

    # Split users into batches
    batches = [
        user_ids[i : i + EVAL_BATCH_SIZE]
        for i in range(0, len(user_ids), EVAL_BATCH_SIZE)
    ]
    logger.info(f"Evaluation: {len(user_ids)} users across {len(batches)} batches")

    # Enqueue one job per batch
    batch_jobs = [
        queue.enqueue(run_evaluation_batch, batch_id, batch, movielens_dir)
        for batch_id, batch in enumerate(batches)
    ]

    # Enqueue aggregator — runs only after all batch jobs complete
    output_path = str((PARQUET_DIR / "evaluation_results.json").absolute())
    aggregator_job = queue.enqueue(
        run_evaluation_aggregate,
        [job.id for job in batch_jobs],
        catalog_size,
        output_path,
        depends_on=batch_jobs,
    )

    logger.info(
        f"Evaluation enqueued — {len(batch_jobs)} batches, "
        f"aggregator job: {aggregator_job.id}"
    )
    logger.info(f"Evaluation triggered by {user.id}")
    return {
        "status": "enqueued",
        "job_id": aggregator_job.id,
        "batch_count": str(len(batch_jobs)),
    }


async def _evaluation_event_generator(job_id: str, request: Request) -> AsyncGenerator:
    redis_conn = request.app.state.queue.connection
    last_status = None

    while True:
        if await request.is_disconnected():
            logger.info(f"SSE client disconnected for job {job_id}")
            break

        try:
            job = Job.fetch(job_id, connection=redis_conn)
            current_status = job.get_status().value

            if current_status != last_status:
                yield _sse_event({"status": current_status})
                last_status = current_status

            if current_status == "finished":
                results_path = PARQUET_DIR / "evaluation_results.json"
                if results_path.exists():
                    with open(results_path) as f:
                        metrics = json.load(f)
                else:
                    metrics = {}
                yield _sse_event({"status": "finished", "results": metrics})
                break

            if current_status == "failed":
                error = str(job.exc_info) if job.exc_info else "Unknown error"
                yield _sse_event({"status": "failed", "error": error})
                break

        except Exception as e:
            yield _sse_event({"status": "error", "error": str(e)})
            break

        await asyncio.sleep(POLL_INTERVAL)


@router.get("/evaluation/stream/{job_id}")
async def stream_evaluation(
    job_id: str,
    request: Request,
    user: User = Depends(require_admin),  # noqa: B008
) -> StreamingResponse:
    """
    SSE endpoint — poll RQ job status every 2 seconds and stream
    progress events to the client. Sends final metrics on completion.
    """
    logger.info(f"Evaluation stream requested by {user.id}")
    return StreamingResponse(
        _evaluation_event_generator(job_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _sse_event(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"
