"""User onboarding questionnaire API router.

This module provides endpoints for submitting the initial ML
preference questionnaire, retrieving submitted answers, and checking
the completion status.
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from loguru import logger
from sqlalchemy import select

from src.app.deps import get_current_user
from src.app.schemas import (
    QuestionnaireAnswersResponse,
    QuestionnaireStatusResponse,
    QuestionnaireSubmitRequest,
)
from src.constants import TOTAL_QUESTIONS
from src.database.connection import SessionDep
from src.database.models import QuestionnaireAnswer, QuestionnaireResponse, User
from src.ml.engine.questionnaire import submit_questionnaire

router = APIRouter(prefix="/questionnaire", tags=["questionnaire"])

VALID_QUESTION_IDS = set(range(1, TOTAL_QUESTIONS + 1))


@router.get("/status", response_model=QuestionnaireStatusResponse)
def get_questionnaire_status(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> QuestionnaireStatusResponse:
    """Checks whether the user has completed the onboarding questionnaire.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        QuestionnaireStatusResponse: The completion status and question counts.
    """
    active_response = session.execute(
        select(QuestionnaireResponse).where(
            QuestionnaireResponse.user_id == current_user.id,
            QuestionnaireResponse.is_active == True,  # noqa: E712
        )
    ).scalar_one_or_none()

    completed = active_response is not None
    logger.info(
        f"Questionnaire status for user {current_user.id}: completed={completed}"
    )
    return QuestionnaireStatusResponse(
        completed=completed,
        answered_count=TOTAL_QUESTIONS if completed else 0,
        total=TOTAL_QUESTIONS,
    )


@router.get("/answers", response_model=QuestionnaireAnswersResponse)
def get_questionnaire_answers(
    session: SessionDep, current_user: User = Depends(get_current_user)
) -> QuestionnaireAnswersResponse:  # noqa: B008
    """Retrieves the user's currently active questionnaire answers.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        QuestionnaireAnswersResponse: A dictionary mapping question IDs to
                                      lists of selected answer keys.
    """
    active_response = session.execute(
        select(QuestionnaireResponse).where(
            QuestionnaireResponse.user_id == current_user.id,
            QuestionnaireResponse.is_active == True,  # noqa: E712
        )
    ).scalar_one_or_none()
    if active_response is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active questionnaire found",
        )
    answer_rows = (
        session.execute(
            select(QuestionnaireAnswer).where(
                QuestionnaireAnswer.response_id == active_response.id,
            )
        )
        .scalars()
        .all()
    )
    answers = {row.question_id: row.answer_keys for row in answer_rows}
    return QuestionnaireAnswersResponse(answers=answers)


@router.post("/submit", status_code=status.HTTP_201_CREATED)
def submit_questionnaire_route(
    body: QuestionnaireSubmitRequest,
    request: Request,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict:
    """Submits or updates the user's questionnaire answers.

    Args:
        body: The submitted answers payload.
        request: The FastAPI request object.
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        dict: A success message.
    """
    # Validate all question IDs are present
    missing = VALID_QUESTION_IDS - set(body.answers.keys())
    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Missing answers for questions: {sorted(missing)}",
        )

    # Validate all answer keys — each question must have at least one
    # valid key and no unknown keys
    valid_keys = {"A", "B", "C", "D"}
    invalid = {
        qid: keys
        for qid, keys in body.answers.items()
        if not keys or not all(k in valid_keys for k in keys)
    }
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid answer keys: {invalid}. "
            "Each question needs at least one of A, B, C, D.",
        )

    submit_questionnaire(
        session=session,
        user_id=current_user.id,
        answers=body.answers,
    )

    logger.info(f"Questionnaire submitted for user {current_user.id}")
    return {"message": "Questionnaire submitted successfully"}
