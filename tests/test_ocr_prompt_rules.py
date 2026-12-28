"""R11: the OCR prompt's new Markdown-output rules (A10, A11).

These can only be verified by checking the prompt's wording offline — there is
no way to confirm, without a real vision-model call, that the model actually
follows a rule. See plan.md step 1 / Risks.
"""
from __future__ import annotations

from qalam.services.ocr_service import PROMPT


def test_prompt_requires_footnote_dash_convention() -> None:
    """A10 (R11): the prompt instructs a literal '---' line before a page's footnotes."""
    assert "---" in PROMPT
    assert "footnote" in PROMPT.lower()
    # The dash line must be tied explicitly to the footnotes, not just the
    # page separator convention (which lives in ocr.py, not this prompt).
    footnote_sentence = next(
        line for line in PROMPT.split("\n") if "footnote" in line.lower() and "---" in line
    )
    assert "'---'" in footnote_sentence or '"---"' in footnote_sentence


def test_prompt_folds_chapter_cover_pages() -> None:
    """A11 (R11): a chapter-cover page's sections are never re-listed as separate headings."""
    assert "chapter" in PROMPT.lower()
    cover_sentence = next(
        line
        for line in PROMPT.split("\n")
        if "chapter" in line.lower() and "cover" in line.lower()
    )
    assert "never re-list" in cover_sentence or "never re-list" in cover_sentence.lower()


def test_prompt_requires_numbered_sections_to_become_real_headings() -> None:
    """Bug found running the real end-to-end check (2026-11-25): a book with no
    Arabic chapter/section wording at all (an English academic paper numbered
    '2.3. Title', '3. Methodology') came back from OCR with zero '#' headings,
    so the chunk-tree pass can never validate a single path against it. The
    existing heading rule above only names Arabic terms (الفصل، المبحث)."""
    sentence = next(
        line for line in PROMPT.split("\n") if "numbered section heading" in line.lower()
    )
    assert "language" in sentence.lower()
