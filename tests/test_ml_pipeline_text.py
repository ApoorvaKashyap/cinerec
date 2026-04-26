"""Tests for the profile text generation logic in src.ml.pipeline.text."""

from src.ml.pipeline.text import _build_profile_text


class TestBuildProfileText:
    """Tests for the _build_profile_text() private helper."""

    def test_basic_output_contains_title(self):
        """The profile text should include the movie title."""
        text = _build_profile_text(
            title="Inception",
            genres="Sci-Fi, Action",
            release_year=2010,
            overview="A thief who steals corporate secrets.",
            keywords=None,
            tagline=None,
        )
        assert "Inception" in text

    def test_basic_output_contains_genres(self):
        """The profile text should include the movie's genres."""
        text = _build_profile_text(
            title="The Matrix",
            genres="Action, Science Fiction",
            release_year=1999,
            overview="A hacker discovers reality is a simulation.",
            keywords=None,
            tagline=None,
        )
        assert "Action, Science Fiction" in text

    def test_release_year_included_when_provided(self):
        """The profile text should mention the release year when provided."""
        text = _build_profile_text(
            title="Parasite",
            genres="Thriller",
            release_year=2019,
            overview="A poor family schemes to become employed by a rich family.",
            keywords=None,
            tagline=None,
        )
        assert "2019" in text

    def test_no_release_year_when_none(self):
        """The profile text should not mention a year when release_year is None."""
        text = _build_profile_text(
            title="Unknown Film",
            genres="Drama",
            release_year=None,
            overview="A story about nothing.",
            keywords=None,
            tagline=None,
        )
        assert "released in" not in text

    def test_tagline_included_when_provided(self):
        """The profile text should contain the tagline when provided."""
        text = _build_profile_text(
            title="Alien",
            genres="Horror, Sci-Fi",
            release_year=1979,
            overview="The crew of a spaceship encounter a deadly alien.",
            keywords=None,
            tagline="In space no one can hear you scream.",
        )
        assert "In space no one can hear you scream." in text

    def test_tagline_excluded_when_none(self):
        """The profile text should not contain a tagline section when tagline is None."""
        text = _build_profile_text(
            title="A Movie",
            genres="Drama",
            release_year=2000,
            overview="An overview.",
            keywords=None,
            tagline=None,
        )
        # Since tagline is None, no extra tagline line is added
        assert text.count("A Movie") == 1

    def test_keywords_included_when_provided(self):
        """The profile text should include keywords under the 'Themes include' line."""
        text = _build_profile_text(
            title="Dune",
            genres="Sci-Fi",
            release_year=2021,
            overview="A noble family becomes embroiled in a war for the desert planet.",
            keywords="desert, prophecy, spice",
            tagline=None,
        )
        assert "Themes include" in text
        assert "desert" in text

    def test_keywords_excluded_when_none(self):
        """The profile text should not include 'Themes include' when keywords is None."""
        text = _build_profile_text(
            title="A Movie",
            genres="Drama",
            release_year=2000,
            overview="An overview.",
            keywords=None,
            tagline=None,
        )
        assert "Themes include" not in text

    def test_duplicate_keywords_are_deduplicated(self):
        """Duplicate keywords (case-insensitive) should appear only once."""
        text = _build_profile_text(
            title="Test",
            genres="Drama",
            release_year=2000,
            overview="An overview.",
            keywords="love, friendship, Love, FRIENDSHIP, hope",
            tagline=None,
        )
        # Count occurrences — 'love' and 'friendship' should appear only once each
        lower_text = text.lower()
        assert lower_text.count("love") == 1
        assert lower_text.count("friendship") == 1
        assert "hope" in lower_text

    def test_result_is_stripped_string(self):
        """The result should be a stripped (no leading/trailing whitespace) string."""
        text = _build_profile_text(
            title="Test",
            genres="Drama",
            release_year=2000,
            overview="An overview.",
            keywords=None,
            tagline=None,
        )
        assert text == text.strip()

    def test_overview_whitespace_is_stripped(self):
        """Leading/trailing whitespace in the overview should be stripped."""
        text = _build_profile_text(
            title="Test",
            genres="Drama",
            release_year=2000,
            overview="   Padded overview.   ",
            keywords=None,
            tagline=None,
        )
        assert "   Padded" not in text
        assert "Padded overview." in text
