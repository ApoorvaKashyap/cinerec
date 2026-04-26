"""Tests for Pydantic schemas in src.app.schemas."""

import pytest
from pydantic import ValidationError

from src.app.schemas import (
    COMPLETION_MAP,
    MovieCard,
    RatingSubmitRequest,
    SignUpRequest,
    WatchCompletion,
)


class TestSignUpRequest:
    """Tests for the SignUpRequest Pydantic schema."""

    def test_valid_signup_request(self):
        """A valid signup request should be parsed without errors."""
        req = SignUpRequest(
            email="user@example.com",
            password="securepassword",
            name="Alice",
        )
        assert req.email == "user@example.com"
        assert req.name == "Alice"

    def test_invalid_email_raises_validation_error(self):
        """An invalid email should raise a Pydantic ValidationError."""
        with pytest.raises(ValidationError):
            SignUpRequest(email="not-an-email", password="pw", name="Bob")

    def test_missing_name_raises_validation_error(self):
        """Omitting the 'name' field should raise a ValidationError."""
        with pytest.raises(ValidationError):
            SignUpRequest(email="user@example.com", password="pw")


class TestRatingSubmitRequest:
    """Tests for the RatingSubmitRequest Pydantic schema."""

    def test_valid_rating(self):
        """A rating within the [0.5, 5.0] range should be accepted."""
        req = RatingSubmitRequest(movie_id=1, rating_value=4.0)
        assert req.rating_value == 4.0

    def test_rating_too_low_raises(self):
        """A rating below 0.5 should raise a ValidationError."""
        with pytest.raises(ValidationError):
            RatingSubmitRequest(movie_id=1, rating_value=0.0)

    def test_rating_too_high_raises(self):
        """A rating above 5.0 should raise a ValidationError."""
        with pytest.raises(ValidationError):
            RatingSubmitRequest(movie_id=1, rating_value=5.5)

    def test_boundary_values_accepted(self):
        """Boundary values 0.5 and 5.0 should be accepted."""
        low = RatingSubmitRequest(movie_id=1, rating_value=0.5)
        high = RatingSubmitRequest(movie_id=1, rating_value=5.0)
        assert low.rating_value == 0.5
        assert high.rating_value == 5.0

    def test_optional_review_defaults_to_none(self):
        """The 'review' field should default to None if not provided."""
        req = RatingSubmitRequest(movie_id=1, rating_value=3.5)
        assert req.review is None


class TestMovieCard:
    """Tests for the MovieCard Pydantic schema."""

    def test_minimal_movie_card(self):
        """A MovieCard should be created with all required fields; optional fields default to None."""
        card = MovieCard(
            id=1,
            title="Inception",
            vote_average=None,
            vote_count=None,
            release_date=None,
            runtime=None,
            overview=None,
            tagline=None,
            genres=None,
            poster_url=None,
            backdrop_url=None,
            original_language=None,
            popularity=None,
            imdb_id=None,
        )
        assert card.id == 1
        assert card.title == "Inception"
        assert card.vote_average is None
        assert card.poster_url is None

    def test_full_movie_card(self):
        """All fields should be correctly assigned."""
        card = MovieCard(
            id=10,
            title="The Matrix",
            vote_average=8.7,
            vote_count=1500000,
            release_date="1999-03-31",
            runtime=136,
            overview="A hacker learns the truth.",
            tagline="Welcome to the Real World.",
            genres="Action, Science Fiction",
            poster_url="https://example.com/poster.jpg",
            backdrop_url="https://example.com/backdrop.jpg",
            original_language="en",
            popularity=95.5,
            imdb_id="tt0133093",
        )
        assert card.genres == "Action, Science Fiction"
        assert card.imdb_id == "tt0133093"


class TestWatchCompletion:
    """Tests for the WatchCompletion enum and COMPLETION_MAP."""

    def test_all_completion_variants_in_map(self):
        """Every WatchCompletion variant should have a corresponding entry in COMPLETION_MAP."""
        for variant in WatchCompletion:
            assert variant in COMPLETION_MAP

    def test_completed_maps_to_high_pct(self):
        """'completed' should map to a completion percentage of 1.0."""
        signal_type, pct = COMPLETION_MAP[WatchCompletion.completed]
        assert pct == 1.0
        assert signal_type == "watch_high"

    def test_left_midway_maps_to_mid_pct(self):
        """'left_midway' should map to 'watch_mid' signal."""
        signal_type, pct = COMPLETION_MAP[WatchCompletion.left_midway]
        assert signal_type == "watch_mid"
        assert 0.4 <= pct <= 0.8

    def test_just_the_beginning_maps_to_low_pct(self):
        """'just_the_beginning' should map to 'watch_low' signal."""
        signal_type, pct = COMPLETION_MAP[WatchCompletion.just_the_beginning]
        assert signal_type == "watch_low"
        assert pct < 0.4
