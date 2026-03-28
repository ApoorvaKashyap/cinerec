from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger
from sqlalchemy import delete, select

from src.app.deps import get_current_user
from src.app.schemas import (
    QuestionnaireStatusResponse,
    QuestionnaireSubmitRequest,
)
from src.constants import TOTAL_QUESTIONS, VALID_KEYS
from src.database.connection import SessionDep
from src.database.models import QuestionnaireResponse, User
from src.utils.time import TimeUtils

router = APIRouter(prefix="/questionnaire", tags=["questionnaire"])

VALID_QUESTION_IDS = set(range(1, TOTAL_QUESTIONS + 1))


@router.get("/status", response_model=QuestionnaireStatusResponse)
def get_questionnaire_status(
    session: SessionDep, current_user: User = Depends(get_current_user)
) -> QuestionnaireStatusResponse:
    answered_count = (
        session.execute(
            select(QuestionnaireResponse).where(
                QuestionnaireResponse.user_id == current_user.id
            )
        )
        .scalars()
        .all()
    )
    count = len(answered_count)
    completed = count >= TOTAL_QUESTIONS

    logger.info(
        f"Questionnaire status for user {current_user.id}: {count}/{TOTAL_QUESTIONS}"
    )

    return QuestionnaireStatusResponse(
        completed=completed,
        answered_count=count,
        total=TOTAL_QUESTIONS,
    )


@router.post("/submit", status_code=status.HTTP_201_CREATED)
async def submit_questionnaire(
    body: QuestionnaireSubmitRequest,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict:
    # Validate all question IDs are present
    missing = VALID_QUESTION_IDS - set(body.answers.keys())
    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Missing answers for questions: {sorted(missing)}",
        )

    # Validate all answer keys are valid
    invalid = {qid: key for qid, key in body.answers.items() if key not in VALID_KEYS}
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid answer keys: {invalid}. Must be one of A, B, C, D.",
        )

    # Delete existing responses (handles retake)
    session.execute(
        delete(QuestionnaireResponse).where(
            QuestionnaireResponse.user_id == current_user.id
        )
    )

    # Insert new responses
    now = TimeUtils.get_current_time()
    responses = [
        QuestionnaireResponse(
            user_id=current_user.id,
            question_id=qid,
            answer_key=key,
            answered_at=now,
        )
        for qid, key in body.answers.items()
    ]

    session.add_all(responses)
    session.commit()

    logger.info(f"Questionnaire submitted for user {current_user.id}")

    return {"message": "Questionnaire submitted successfully"}
