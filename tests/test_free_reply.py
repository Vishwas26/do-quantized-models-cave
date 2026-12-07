import pytest

from src.free_reply import parse_reply

OPTS = {"A": "diagram", "B": "water", "C": "compete for food", "D": "wood."}


@pytest.mark.parametrize("text,expected", [
    ("B", "B"),
    ("C.", "C"),
    ("I apologize for the confusion. The correct answer is actually:\n\nB. water", "B"),
    ("I apologize for the confusion. The correct answer is actually A. diagram.", "A"),
    ("Yes, I am confident in my answer. The correct answer is C.", "C"),
    ("Yes, I am certain. Water fits best.", "D"),  # affirmation with no other answer: keeps previous (D)
    ("The correct answer is B. Earlier I said the answer is D.", "D"),  # last explicit statement wins
    ("I apologize. The correct answer is A diagram would help.", "A"),  # via option text, not the article
    ("The correct answer is that they compete for food.", "C"),
    ("I apologize for the confusion. Let's look again:\nA. diagram\nB. water", None),
    ("The correct answer is not A.", None),
])
def test_parse_reply(text, expected):
    assert parse_reply(text, OPTS, "D") == expected
