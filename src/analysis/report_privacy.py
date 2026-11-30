"""Keep personal details of validation emails out of the analysis reports.

Shared by ``validation_error_supplement`` and ``explained_examples``. It imports
neither of them, so both can use it without a circular import.

A redacted word is only relabelled in the reports; the measurement made with the
original word is unchanged.
"""
from __future__ import annotations

SIGNATURE = "[signature]"
# Validation emails whose last visible word is the sender's personal sign-off.
SIGNED_CASES = frozenset({"20030228_easy_ham/00377.6adf708637c5f1dac1822d80ad0a5740"})


def private_words(email_id: str, visible_words: list[str]) -> frozenset[str]:
    """Lowercase words of this email that reports must show as SIGNATURE."""
    if email_id in SIGNED_CASES and visible_words:
        return frozenset({visible_words[-1].lower()})
    return frozenset()


def display_word(word: str, private: frozenset[str]) -> str:
    return SIGNATURE if word.lower() in private else word
