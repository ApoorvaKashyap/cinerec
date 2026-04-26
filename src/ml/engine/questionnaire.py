"""Questionnaire processing and preference embedding.

This module handles the submission of user questionnaires, constructs
a textual representation of their preferences, and generates embedding
vectors. It also manages state updates for questionnaire retakes.
"""

import json

from sqlalchemy.orm import Session

from src.constants import QUESTIONNAIRE_PATH
from src.database.models import (
    QuestionnaireAnswer,
    QuestionnaireResponse,
    QuestionnaireRetake,
    UserMLState,
)
from src.ml.config import RETAKE_CONFIDENCE_PENALTY
from src.ml.engine.search import get_model


def _load_question_map() -> dict[int, dict[str, str]]:
    """Loads the questionnaire JSON mapping.

    Returns:
        dict[int, dict[str, str]]: A mapping of question IDs to answer options.
    """
    with open(QUESTIONNAIRE_PATH) as f:
        raw = json.load(f)
    # JSON keys are strings — convert question IDs to int
    return {int(qid): options for qid, options in raw.items()}


def _build_preference_text(
    answers: dict[int, list[str]],
    question_map: dict[int, dict[str, str]],
) -> str:
    """Constructs a descriptive text string based on user answers.

    Args:
        answers: A dictionary mapping question IDs to selected option keys.
        question_map: The loaded questionnaire mapping.

    Returns:
        str: A concatenated string describing the user's preferences.
    """
    phrases: list[str] = []
    for question_id in sorted(answers.keys()):
        keys = answers[question_id]
        question_phrases = [
            question_map[question_id][key]
            for key in keys
            if key in question_map.get(question_id, {})
        ]
        phrases.extend(question_phrases)

    if not phrases:
        return ""

    return "The user enjoys films with " + ", ".join(phrases) + "."


def embed_preference_text(preference_text: str) -> list[float]:
    """Embeds a preference text string using the cached model.

    Args:
        preference_text: The constructed preference string.

    Returns:
        list[float]: The 384-dimensional embedding vector.
    """
    model = get_model()
    vector = model.encode(preference_text, show_progress_bar=False)
    return vector.tolist()


def submit_questionnaire(
    session: Session,
    user_id: int,
    answers: dict[int, list[str]],
) -> QuestionnaireResponse:
    """Processes a questionnaire submission.

    Handles both first-time submissions and retakes. On retake, marks the
    previous response inactive, applies a confidence penalty to the user's
    ML state, and logs the retake event.

    Args:
        session: The SQLAlchemy database session.
        user_id: The ID of the submitting user.
        answers: A dict mapping question_id to a list of selected keys.

    Returns:
        QuestionnaireResponse: The newly created response record.
    """
    question_map = _load_question_map()
    preference_text = _build_preference_text(answers, question_map)
    embedding_vector = embed_preference_text(preference_text)

    previous = (
        session.query(QuestionnaireResponse)
        .filter_by(user_id=user_id, is_active=True)
        .first()
    )

    new_response = QuestionnaireResponse(
        user_id=user_id,
        preference_text=preference_text,
        embedding_vector=embedding_vector,
        is_active=True,
    )
    session.add(new_response)
    session.flush()

    answer_rows = [
        QuestionnaireAnswer(
            response_id=new_response.id,
            question_id=question_id,
            answer_keys=keys,
        )
        for question_id, keys in answers.items()
    ]
    session.add_all(answer_rows)

    if previous is not None:
        previous.is_active = False

        state = session.query(UserMLState).filter_by(user_id=user_id).first()
        confidence_before = state.behaviour_confidence if state else 0.0
        confidence_after = confidence_before * RETAKE_CONFIDENCE_PENALTY

        if state is not None:
            state.behaviour_confidence = confidence_after
            # Scale down weighted_signal_count proportionally so future signals
            # grow confidence from the penalised baseline
            state.weighted_signal_count *= RETAKE_CONFIDENCE_PENALTY

        retake = QuestionnaireRetake(
            user_id=user_id,
            previous_response_id=previous.id,
            new_response_id=new_response.id,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
        )
        session.add(retake)

    session.commit()
    return new_response
