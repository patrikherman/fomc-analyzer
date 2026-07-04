"""
Hawkish/Dovish tone scorer for FOMC statements.

Fast version: dictionary-based using curated word lists from
Loughran-McDonald financial sentiment lexicon + Fed-specific terms
compiled from the academic literature.

The score is a simple normalized count:
    score = (hawkish_count - dovish_count) / total_scored_words
    range: roughly -1 (very dovish) to +1 (very hawkish)

This is the BASELINE. The fine-tuned model should beat this.

References:
    - Loughran & McDonald (2011), "When is a liability not a liability?"
    - Apel & Blix Grimaldi (2014), "How informative are central bank minutes?"
"""

import re
from dataclasses import dataclass
from typing import List


# Curated word lists for FOMC statement language.
# These are NOT generic sentiment words — they're specific to monetary policy.
# "Strong" doesn't mean positive here; it means hawkish (strong economy → tighten).
HAWKISH_TERMS = {
    # Economic strength (→ tighten)
    "strong", "solid", "robust", "vigorous", "brisk", "firm",
    "expanding", "expansion", "accelerat",  # prefix match
    # Inflation concerns
    "inflation", "inflationary", "elevated", "pressures", "overheating",
    "above", "exceeds", "higher",
    # Tightening language
    "tighten", "tightening", "restrictive", "raise", "raising",
    "increase", "increasing", "hike",
    "remove accommodation", "reduce accommodation",
    "normalize", "normalization",
    # Confidence in action
    "determined", "committed", "vigilant", "attentive",
    "appropriate to raise", "further increases",
    "upside risks",
}

DOVISH_TERMS = {
    # Economic weakness (→ ease)
    "slow", "slowing", "slowdown", "weak", "weakness", "soft",
    "subdued", "moderate", "moderat",  # prefix match
    "contraction", "contracting", "decline", "declining",
    "deteriorat", "downturn",
    # Labor market slack
    "unemployment", "underemployment", "slack", "underutilization",
    # Easing language
    "accommodat", "accommodation", "easing", "ease",
    "lower", "cut", "reduce", "reducing",
    "support", "supportive", "stimulus",
    "maintain", "patient", "gradual", "carefully",
    # Uncertainty / caution
    "uncertain", "uncertainty", "downside risks", "monitor",
    "evolving", "data-dependent", "transitory",
    "below target", "below 2 percent",
}

# Phrases that override single-word scoring (order matters)
HAWKISH_PHRASES = [
    "continued to expand",
    "remains strong",
    "remains solid",
    "labor market remains tight",
    "inflation remains elevated",
    "inflation remains somewhat elevated",
    "further tightening",
    "additional firming",
    "upside risks to inflation",
    "above 2 percent",
    "exceeded expectations",
]

DOVISH_PHRASES = [
    "has slowed",
    "has moderated",
    "growth has slowed",
    "activity has slowed",
    "labor market has eased",
    "inflation has eased",
    "downside risks",
    "risks to the outlook",
    "prepared to adjust",
    "below maximum",
    "maintain the target range",
    "decided to maintain",
    "decided to lower",
    "below 2 percent",
    "data dependent",
]


@dataclass
class ToneScore:
    """Result of scoring a single statement."""
    score: float               # -1 (dovish) to +1 (hawkish)
    hawkish_count: int
    dovish_count: int
    hawkish_matches: List[str]  # which terms matched
    dovish_matches: List[str]
    label: str                 # "Hawkish", "Dovish", "Neutral"

    @property
    def label_with_strength(self) -> str:
        abs_score = abs(self.score)
        if abs_score < 0.02:
            return "Neutral"
        strength = "Slightly" if abs_score < 0.05 else "Moderately" if abs_score < 0.10 else "Strongly"
        direction = "Hawkish" if self.score > 0 else "Dovish"
        return f"{strength} {direction}"


def score_statement(text: str) -> ToneScore:
    """
    Score a statement's hawkish/dovish tone.
    
    Args:
        text: full statement text
        
    Returns:
        ToneScore with the score and matched terms
    """
    text_lower = text.lower()
    words = re.findall(r"\b[a-z]+\b", text_lower)
    total_words = len(words)

    if total_words == 0:
        return ToneScore(0.0, 0, 0, [], [], "Neutral")

    hawkish_matches = []
    dovish_matches = []

    # Phase 1: phrase matching (higher signal)
    for phrase in HAWKISH_PHRASES:
        count = text_lower.count(phrase)
        if count > 0:
            hawkish_matches.extend([phrase] * count)

    for phrase in DOVISH_PHRASES:
        count = text_lower.count(phrase)
        if count > 0:
            dovish_matches.extend([phrase] * count)

    # Phase 2: term matching (prefix-aware)
    for term in HAWKISH_TERMS:
        for word in words:
            if word == term or word.startswith(term):
                hawkish_matches.append(word)

    for term in DOVISH_TERMS:
        for word in words:
            if word == term or word.startswith(term):
                dovish_matches.append(word)

    # Deduplicate while preserving count information
    h_count = len(hawkish_matches)
    d_count = len(dovish_matches)

    # Normalize by total words to make scores comparable across
    # statements of different lengths
    if h_count + d_count == 0:
        score = 0.0
    else:
        score = (h_count - d_count) / total_words

    # Determine label
    if abs(score) < 0.02:
        label = "Neutral"
    elif score > 0:
        label = "Hawkish"
    else:
        label = "Dovish"

    return ToneScore(
        score=round(score, 4),
        hawkish_count=h_count,
        dovish_count=d_count,
        hawkish_matches=list(set(hawkish_matches)),
        dovish_matches=list(set(dovish_matches)),
        label=label,
    )


def score_tone_shift(old_text: str, new_text: str) -> dict:
    """
    Score the tone SHIFT between two consecutive statements.
    This is more informative than the absolute score.
    
    Returns dict with old_score, new_score, shift, and interpretation.
    """
    old = score_statement(old_text)
    new = score_statement(new_text)
    shift = new.score - old.score

    if abs(shift) < 0.01:
        interpretation = "No meaningful tone shift"
    elif shift > 0.05:
        interpretation = "Significant hawkish shift"
    elif shift > 0:
        interpretation = "Slight hawkish shift"
    elif shift < -0.05:
        interpretation = "Significant dovish shift"
    else:
        interpretation = "Slight dovish shift"

    return {
        "old_score": old.score,
        "new_score": new.score,
        "shift": round(shift, 4),
        "old_label": old.label_with_strength,
        "new_label": new.label_with_strength,
        "interpretation": interpretation,
    }


if __name__ == "__main__":
    # Quick test with real statement excerpts
    jan_2025 = (
        "Recent indicators suggest that economic activity has continued to "
        "expand at a solid pace. The unemployment rate has stabilized at a "
        "low level in recent months, and labor market conditions remain solid. "
        "Inflation remains somewhat elevated."
    )

    mar_2025 = (
        "Recent indicators suggest that economic activity has continued to "
        "expand at a solid pace. The unemployment rate has stabilized at a "
        "low level in recent months, and labor market conditions remain solid. "
        "Inflation remains somewhat elevated. Uncertainty about the economic "
        "outlook has increased."
    )

    s1 = score_statement(jan_2025)
    s2 = score_statement(mar_2025)
    print(f"Jan 2025: {s1.label_with_strength} ({s1.score:+.4f})")
    print(f"  Hawkish: {s1.hawkish_matches}")
    print(f"  Dovish:  {s1.dovish_matches}")
    print()
    print(f"Mar 2025: {s2.label_with_strength} ({s2.score:+.4f})")
    print(f"  Hawkish: {s2.hawkish_matches}")
    print(f"  Dovish:  {s2.dovish_matches}")
    print()

    shift = score_tone_shift(jan_2025, mar_2025)
    print(f"Shift: {shift['shift']:+.4f} → {shift['interpretation']}")
