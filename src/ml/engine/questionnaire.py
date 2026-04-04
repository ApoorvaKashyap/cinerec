from sqlalchemy.orm import Session

from src.database.models import (
    QuestionnaireAnswer,
    QuestionnaireResponse,
    QuestionnaireRetake,
    UserMLState,
)
from src.ml.config import RETAKE_CONFIDENCE_PENALTY
from src.ml.engine.search import get_model

# Maps each question ID to its options and corresponding natural language phrases.
# Each option key maps to a phrase that gets included in the preference description
# when the user selects it.
# TODO: Shift to json
QUESTION_MAP: dict[int, dict[str, str]] = {
    1: {
        "A": "person vs. self, driven by internal conflict and self-discovery",
        "B": "person vs. society, challenging systems, institutions, or norms",
        "C": "person vs. nature, survival against elemental or environmental forces",
        "D": "person vs. the unknown, confronting mystery, the supernatural, or the unknowable",
    },
    2: {
        "A": "linear storytelling that unfolds chronologically",
        "B": "non-linear structure with timelines that shift and interweave",
        "C": "fragmented narrative told through disconnected pieces",
        "D": "circular structure where the ending mirrors or returns to the beginning",
    },
    3: {
        "A": "slow burn pacing that builds tension gradually",
        "B": "steady pacing with a clear narrative build",
        "C": "fast-paced storytelling with constant momentum",
        "D": "erratic pacing that shifts unpredictably",
    },
    4: {
        "A": "a single central character whose perspective anchors the story",
        "B": "an ensemble where multiple characters share the spotlight",
        "C": "an omniscient view that moves freely across people and places",
        "D": "an unreliable narrator whose account cannot be fully trusted",
    },
    5: {
        "A": "deeply immersive world-building with rich detail and internal rules",
        "B": "lightly sketched settings that serve the characters rather than dominate them",
        "C": "grounded real-world settings with no fantastical elements",
        "D": "surreal or dreamlike environments that blur reality and imagination",
    },
    6: {
        "A": "redemption arcs where characters overcome their flaws or past",
        "B": "decline arcs where characters deteriorate or fall",
        "C": "characters who remain fundamentally unchanged by events",
        "D": "radical transformation where a character becomes someone entirely different",
    },
    7: {
        "A": "plot twists that recontextualise everything that came before",
        "B": "twists that feel earned and foreshadowed in hindsight",
        "C": "stories without twists that derive power from inevitability",
        "D": "subverted expectations where the anticipated twist is deliberately avoided",
    },
    8: {
        "A": "emotional catharsis and release",
        "B": "sustained tension and unease",
        "C": "wonder, awe, and a sense of the sublime",
        "D": "a lingering feeling of dread or existential discomfort",
    },
    9: {
        "A": "clear moral frameworks with defined heroes and villains",
        "B": "moral grey areas where right and wrong are genuinely ambiguous",
        "C": "stories with no explicit moral framing at all",
        "D": "deliberately provocative moral territory that challenges the audience",
    },
    10: {
        "A": "fully resolved endings that provide closure",
        "B": "ambiguous endings that leave interpretation open",
        "C": "bittersweet endings that mix resolution with loss",
        "D": "tragic endings where things do not work out",
    },
}


def _build_preference_text(answers: dict[int, list[str]]) -> str:
    """
    Assemble selected answer phrases into a natural language preference paragraph.

    Args:
        answers: dict mapping question_id to list of selected option keys

    Returns:
        Natural language description of the user's narrative preferences.
    """
    phrases: list[str] = []

    for question_id in sorted(answers.keys()):
        keys = answers[question_id]
        question_phrases = [
            QUESTION_MAP[question_id][key]
            for key in keys
            if key in QUESTION_MAP.get(question_id, {})
        ]
        phrases.extend(question_phrases)

    if not phrases:
        return ""

    return "The user enjoys films with " + ", ".join(phrases) + "."


def embed_preference_text(preference_text: str) -> list[float]:
    """Embed a preference text string using the cached sentence-transformer model."""
    model = get_model()
    vector = model.encode(preference_text)
    return vector.tolist()


def submit_questionnaire(
    session: Session,
    user_id: int,
    answers: dict[int, list[str]],
) -> QuestionnaireResponse:
    """
    Process a questionnaire submission — handles both first-time submissions
    and retakes.

    On retake:
        - Marks previous response inactive
        - Applies 25% confidence penalty to UserMLState
        - Logs event to QuestionnaireRetake

    Args:
        session:  SQLAlchemy session
        user_id:  ID of the submitting user
        answers:  dict mapping question_id (1-10) to list of selected option keys

    Returns:
        The newly created QuestionnaireResponse
    """
    preference_text = _build_preference_text(answers)
    embedding_vector = embed_preference_text(preference_text)

    # Check for existing active response — if present this is a retake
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
    session.flush()  # get new_response.id before committing

    answer_rows = [
        QuestionnaireAnswer(
            response_id=new_response.id, question_id=question_id, anwer_keys=keys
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
        # Reduce weighted_signal_count proportionally so future signals
        # continue to grow confidence from the penalised baseline
        state.weighted_signal_count *= RETAKE_CONFIDENCE_PENALTY

        retake = QuestionnaireRetake(
            user_id=user_id,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            previous_response_id=previous.id if previous else None,
            new_response_id=new_response.id,
        )
        session.add(retake)

    session.commit()
    return new_response
