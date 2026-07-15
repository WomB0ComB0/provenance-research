"""
Deterministic context trimming for the synthesizer.

Once iterative deepening (deepen.py) produces multiple rounds and read_source
(fulltext.py) pulls real paper text, the synthesizer's context can overflow the
model window. This is the analogue of dzhng/deep-research's `trimPrompt` and
gpt-researcher's context compression — but kept deterministic so the offline
--mock path stays byte-stable.

Token estimation is a cheap chars/4 heuristic by default (optionally `tiktoken`
if installed). Trimming cuts on paragraph/line boundaries, keeping the head
(the question + highest-ranked findings, which callers place first), so a
load-bearing early finding is never dropped before lower-ranked trailing
material.

Called by: roles.py (build_context).
"""

from __future__ import annotations

DEFAULT_MAX_TOKENS = 12000
_CHARS_PER_TOKEN = 4
_TRUNCATION_NOTE = (
    "\n\n[context trimmed to fit the synthesis budget — full evidence remains in the ledger]"
)


def estimate_tokens(text: str) -> int:
    """Cheap, deterministic token estimate (optionally exact via tiktoken)."""
    try:
        import tiktoken  # optional; only if the user has it

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text) // _CHARS_PER_TOKEN)


def trim_to_budget(text: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
    """
    Return `text` unchanged if it fits the budget; otherwise keep as many leading
    paragraphs as fit and append a truncation note. Deterministic for a given input.
    """
    if estimate_tokens(text) <= max_tokens:
        return text

    budget_chars = max(0, max_tokens * _CHARS_PER_TOKEN - len(_TRUNCATION_NOTE))
    paragraphs = text.split("\n\n")
    kept, used = [], 0
    for para in paragraphs:
        remaining = budget_chars - used
        if remaining <= 0:
            break
        if len(para) + 2 <= remaining:  # whole paragraph fits
            kept.append(para)
            used += len(para) + 2
        elif not kept:  # first paragraph alone too big
            kept.append(para[:remaining])  # keep its head, truncated
            break
        else:  # later paragraph won't fit — stop
            break
    return "\n\n".join(kept) + _TRUNCATION_NOTE
