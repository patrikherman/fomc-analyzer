"""
Semantic diff engine for consecutive FOMC statements.

This is the core of the product. Given two FOMC statements, it:
1. Splits them into sentences
2. Aligns sentences across statements using embedding similarity
3. Classifies each sentence as: unchanged, modified, added, or removed
4. Highlights the most significant changes

The insight: market-moving information in FOMC statements is almost never
in the absolute language — it's in what changed from last time.

Usage:
    from diff_statements import StatementDiffer
    
    differ = StatementDiffer()
    result = differ.diff(old_text, new_text)
"""

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from scipy.optimize import linear_sum_assignment


# Thresholds — tuned by eyeballing a few diffs. You'll want to adjust these.
MATCH_THRESHOLD = 0.85       # above this = "unchanged" (cosmetic edits only)
MODIFIED_THRESHOLD = 0.55    # between this and MATCH = "modified"
                              # below this = "added" / "removed"


@dataclass
class SentenceDiff:
    """A single sentence-level diff result."""
    status: str                     # "unchanged", "modified", "added", "removed"
    new_sentence: Optional[str]        # the sentence in the new statement
    old_sentence: Optional[str]      # the matched sentence in the old statement
    similarity: float               # cosine similarity (0 if added/removed)
    change_magnitude: float         # 1 - similarity, higher = bigger change


@dataclass
class StatementDiffResult:
    """Full diff result between two consecutive statements."""
    old_date: str
    new_date: str
    diffs: list[SentenceDiff]
    summary_stats: dict = field(default_factory=dict)

    @property
    def additions(self) -> list[SentenceDiff]:
        return [d for d in self.diffs if d.status == "added"]

    @property
    def removals(self) -> list[SentenceDiff]:
        return [d for d in self.diffs if d.status == "removed"]

    @property
    def modifications(self) -> list[SentenceDiff]:
        return [d for d in self.diffs if d.status == "modified"]

    @property
    def unchanged(self) -> list[SentenceDiff]:
        return [d for d in self.diffs if d.status == "unchanged"]

    @property
    def change_score(self) -> float:
        """
        Overall change score: 0 = identical, 1 = completely different.
        Weighted by the magnitude of individual changes.
        """
        if not self.diffs:
            return 0.0
        total = len(self.diffs)
        changed = len(self.additions) + len(self.removals)
        modified_weight = sum(d.change_magnitude for d in self.modifications)
        return (changed + modified_weight) / total


def split_into_sentences(text: str) -> list[str]:
    """
    Split statement text into sentences.
    
    FOMC statements have a specific structure — mostly clean prose, 
    sometimes with vote listings at the end. We strip the vote listing
    since it's not part of the policy language.
    """
    # Remove the voting section (starts with "Voting for" or "voting for")
    vote_pattern = re.compile(
        r"Voting\s+for\s+.*$", re.IGNORECASE | re.DOTALL
    )
    text = vote_pattern.sub("", text).strip()

    # Split on sentence boundaries
    # The Fed writes in clean English, so this works well enough
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)

    # Clean up and filter
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences


class StatementDiffer:
    """
    Computes semantic diffs between FOMC statements.
    
    Uses sentence embeddings + Hungarian matching to align sentences
    across two statements, then classifies each pair.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Args:
            model_name: sentence-transformers model to use.
                'all-MiniLM-L6-v2' is fast and good enough for English.
                For better quality, try 'all-mpnet-base-v2'.
        """
        self.model = SentenceTransformer(model_name)

    def _embed(self, sentences: list[str]) -> np.ndarray:
        """Embed a list of sentences. Returns (n, dim) array."""
        return self.model.encode(
            sentences,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,  # so dot product = cosine similarity
        )

    def _align_sentences(
        self,
        old_sentences: list[str],
        new_sentences: list[str],
        old_embeddings: np.ndarray,
        new_embeddings: np.ndarray,
    ) -> list[SentenceDiff]:
        """
        Align sentences between old and new statements using the
        Hungarian algorithm on the cosine similarity matrix.
        
        This finds the optimal 1-to-1 matching that maximizes total
        similarity, then classifies unmatched / poorly-matched sentences.
        """
        # Cosine similarity matrix (embeddings are already normalized)
        sim_matrix = old_embeddings @ new_embeddings.T  # (old, new)

        n_old, n_new = len(old_sentences), len(new_sentences)

        # Pad to square matrix for Hungarian (which needs square input)
        size = max(n_old, n_new)
        cost_matrix = np.zeros((size, size))
        cost_matrix[:n_old, :n_new] = 1.0 - sim_matrix  # Hungarian minimizes cost
        # Padding rows/cols get cost 1.0 (= similarity 0), so they'll be
        # matched last and treated as additions/removals

        row_idx, col_idx = linear_sum_assignment(cost_matrix)

        # Build results
        diffs = []
        matched_old = set()
        matched_new = set()

        for r, c in zip(row_idx, col_idx):
            if r >= n_old or c >= n_new:
                continue  # padding match, handle below

            sim = sim_matrix[r, c]
            matched_old.add(r)
            matched_new.add(c)

            if sim >= MATCH_THRESHOLD:
                status = "unchanged"
            elif sim >= MODIFIED_THRESHOLD:
                status = "modified"
            else:
                # Poor match — treat as separate add/remove
                continue

            diffs.append(SentenceDiff(
                status=status,
                new_sentence=new_sentences[c],
                old_sentence=old_sentences[r],
                similarity=float(sim),
                change_magnitude=float(1 - sim),
            ))

        # Sentences in old but not well-matched → removed
        for i in range(n_old):
            if i not in matched_old:
                diffs.append(SentenceDiff(
                    status="removed",
                    new_sentence=None,
                    old_sentence=old_sentences[i],
                    similarity=0.0,
                    change_magnitude=1.0,
                ))
            elif i in matched_old:
                # Check if the match was too poor (below MODIFIED_THRESHOLD)
                pass  # already handled above

        # Sentences in new but not well-matched → added
        for i in range(n_new):
            if i not in matched_new:
                diffs.append(SentenceDiff(
                    status="added",
                    new_sentence=new_sentences[i],
                    old_sentence=None,
                    similarity=0.0,
                    change_magnitude=1.0,
                ))

        # Re-check: poorly matched pairs that we skipped above
        # should be treated as separate removals and additions
        for r, c in zip(row_idx, col_idx):
            if r >= n_old or c >= n_new:
                continue
            sim = sim_matrix[r, c]
            if sim < MODIFIED_THRESHOLD and r in matched_old and c in matched_new:
                diffs.append(SentenceDiff(
                    status="removed",
                    new_sentence=None,
                    old_sentence=old_sentences[r],
                    similarity=0.0,
                    change_magnitude=1.0,
                ))
                diffs.append(SentenceDiff(
                    status="added",
                    new_sentence=new_sentences[c],
                    old_sentence=None,
                    similarity=0.0,
                    change_magnitude=1.0,
                ))

        return diffs

    def diff(
        self,
        old_text: str,
        new_text: str,
        old_date: str = "",
        new_date: str = "",
    ) -> StatementDiffResult:
        """
        Compute semantic diff between two FOMC statements.
        
        Args:
            old_text: the previous statement's full text
            new_text: the current statement's full text
            old_date: date string for the old statement
            new_date: date string for the new statement
            
        Returns:
            StatementDiffResult with aligned, classified sentence diffs
        """
        old_sents = split_into_sentences(old_text)
        new_sents = split_into_sentences(new_text)

        if not old_sents or not new_sents:
            return StatementDiffResult(
                old_date=old_date,
                new_date=new_date,
                diffs=[],
                summary_stats={"error": "Could not parse sentences"},
            )

        old_emb = self._embed(old_sents)
        new_emb = self._embed(new_sents)

        diffs = self._align_sentences(old_sents, new_sents, old_emb, new_emb)

        result = StatementDiffResult(
            old_date=old_date,
            new_date=new_date,
            diffs=diffs,
            summary_stats={
                "old_sentences": len(old_sents),
                "new_sentences": len(new_sents),
                "unchanged": len([d for d in diffs if d.status == "unchanged"]),
                "modified": len([d for d in diffs if d.status == "modified"]),
                "added": len([d for d in diffs if d.status == "added"]),
                "removed": len([d for d in diffs if d.status == "removed"]),
            },
        )

        return result


def print_diff(result: StatementDiffResult):
    """Pretty-print a diff result to the terminal."""
    print(f"\n{'=' * 80}")
    print(f"FOMC Statement Diff: {result.old_date} → {result.new_date}")
    print(f"Overall change score: {result.change_score:.3f}")
    print(f"Stats: {result.summary_stats}")
    print(f"{'=' * 80}\n")

    for d in result.diffs:
        if d.status == "unchanged":
            print(f"  ● {d.new_sentence[:100]}...")
        elif d.status == "modified":
            print(f"  ✎ MODIFIED (sim={d.similarity:.2f}):")
            print(f"    OLD: {d.old_sentence}")
            print(f"    NEW: {d.new_sentence}")
        elif d.status == "added":
            print(f"  + ADDED: {d.new_sentence}")
        elif d.status == "removed":
            print(f"  - REMOVED: {d.old_sentence}")
        print()


# Quick test with dummy data
if __name__ == "__main__":
    old = (
        "Recent indicators suggest that economic activity has been expanding "
        "at a solid pace. Job gains have been strong, and the unemployment "
        "rate has remained low. Inflation has eased over the past year but "
        "remains somewhat elevated. The Committee seeks to achieve maximum "
        "employment and inflation at the rate of 2 percent over the longer run."
    )

    new = (
        "Recent indicators suggest that economic activity has continued to "
        "expand at a solid pace. The unemployment rate has stabilized at a "
        "low level in recent months, and labor market conditions remain solid. "
        "Inflation remains somewhat elevated. The Committee seeks to achieve "
        "maximum employment and inflation at the rate of 2 percent over the "
        "longer run."
    )

    differ = StatementDiffer()
    result = differ.diff(old, new, "2024-12-18", "2025-01-29")
    print_diff(result)
