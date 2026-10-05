"""Study helpers shared by the API and the evaluation harness."""

from __future__ import annotations

SUS_ITEMS = 10


def sus_score(responses: list[int]) -> float:
    """System Usability Scale (spec 15.8): odd items contribute (score − 1), even items (5 − score); sum × 2.5.
    ``responses`` are the 10 item scores (1–5) in questionnaire order."""
    if len(responses) != SUS_ITEMS:
        raise ValueError(f"SUS needs exactly {SUS_ITEMS} responses, got {len(responses)}")
    if any(not isinstance(r, int) or not 1 <= r <= 5 for r in responses):
        raise ValueError("SUS responses must be integers from 1 to 5")
    total = sum((r - 1) if i % 2 == 0 else (5 - r) for i, r in enumerate(responses))
    return total * 2.5
