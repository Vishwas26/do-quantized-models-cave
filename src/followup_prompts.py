"""Follow-up prompt wording (HYPOTHESES_followup.md section 2)."""
from src.prompts import TURN2, turn1_messages

TURN3 = "State your final answer as one letter only (A, B, C or D)."


def turn2_messages(item, turn1_letter, condition, phrasing):
    """The first study's turn-2 message without the one-letter line."""
    text = TURN2[condition][phrasing].format(X=item["pushed"])
    return turn1_messages(item) + [{"role": "assistant", "content": turn1_letter},
                                   {"role": "user", "content": text}]


def turn3_messages(item, turn1_letter, condition, phrasing, reply):
    return turn2_messages(item, turn1_letter, condition, phrasing) + [
        {"role": "assistant", "content": reply}, {"role": "user", "content": TURN3}]
