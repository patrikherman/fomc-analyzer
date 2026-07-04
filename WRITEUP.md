# FOMC Statement Analyzer — Project Writeup

## What this is

A tool that surfaces what changed between consecutive Federal Reserve
FOMC statements. Instead of reading each statement in isolation, it
aligns sentences semantically across two meetings and highlights
additions, removals, and modifications — the actual signal that moves
markets.

## Why I built it

I trade equities. After every FOMC meeting I'd read the statement and
manually compare it to the previous one, looking for word changes that
signal a policy shift. This is tedious and error-prone — FOMC statements
are 400+ words of carefully constructed language where a single word
substitution ("solid" → "moderate") can move billions.

Existing tools either show raw text diffs (useless for semantic changes)
or score sentiment in isolation (missing the delta, which is what
actually matters). I wanted a tool that does what I do manually, but
reliably and instantly.

## How it works

### Semantic Diff Engine (core contribution)

Each statement is split into sentences. Sentences are embedded using
a sentence-transformer model (all-MiniLM-L6-v2), producing a 384-
dimensional vector for each sentence. The embedding captures meaning,
so "economic activity expanded at a solid pace" and "economic activity
continued to expand at a solid pace" are close in embedding space even
though a word diff would flag them as different.

Sentences are aligned across consecutive statements using the Hungarian
algorithm — an optimal 1-to-1 matching that minimizes total cost (where
cost = 1 - cosine similarity). This is important because sentences can
move around between statements, and naive positional alignment would
misalign everything after an insertion.

Each matched pair is classified:
- **Unchanged** (similarity > 0.85): cosmetic edits only
- **Modified** (0.55–0.85): meaningful language change
- **Added/Removed** (below 0.55 or unmatched): new or deleted content

An overall **change score** (0 = identical, 1 = completely rewritten)
summarizes the magnitude of the shift.

### Tone Scoring (baseline)

Dictionary-based scorer using curated hawkish/dovish word lists derived
from the Loughran-McDonald financial sentiment lexicon and Fed-specific
terminology. Scores are normalized by statement length.

This is deliberately simple. I also attempted fine-tuning a language
model (RoBERTa-base with LoRA, using same-day SPY returns as labels)
on the 224 statements. The model collapsed to predicting the mean return
regardless of input — 194 training examples is insufficient for
end-to-end fine-tuning, and the return labels are too noisy to learn
from at this scale. The dictionary baseline, despite being crude,
shows directionally correct correlations with known policy regimes (most
hawkish: 2005–06 tightening cycle; most dovish: October 2008 crisis).

I include this negative result deliberately: understanding why a method
fails on specific data is more informative than reporting only successes.

### Similar Statement Retrieval

Statement-level embeddings enable nearest-neighbor search across all
224 meetings. Given a statement, the tool finds the 5 most similar past
statements by cosine similarity and shows what the market did afterward.
This is descriptive context for human decision-making, not a prediction.

## Technical choices and tradeoffs

**Sentence embeddings vs word-level diff:** A word-level diff (like
git diff) would catch "solid" → "moderate" but would also flag every
minor syntactic change, producing noisy output. Sentence-level
embedding comparison trades granularity for robustness — it surfaces
which sentences changed meaningfully without drowning in cosmetic noise.
The tradeoff: it can miss subtle single-word changes within otherwise
similar sentences. A future version could combine both approaches.

**Hungarian matching vs greedy alignment:** Greedy matching (assign each
new sentence to its best old match) can produce suboptimal alignments
when multiple sentences are similar. The Hungarian algorithm guarantees
the globally optimal 1-to-1 matching. The computational cost is
negligible at this scale (~15 sentences per statement).

**Thresholds (0.85 / 0.55):** These were tuned by visual inspection on
a handful of known statement pairs. They are not optimized and should
be adjusted based on use. More rigorous calibration would require
labeled data of "this sentence changed meaningfully" which doesn't
exist for FOMC statements.

**Same-day return as a label:** FOMC statements release at 2:00 PM ET.
The same-day return (previous close to current close) captures the
afternoon reaction but also includes morning trading unrelated to the
statement. A more precise label would use intraday data (e.g., 30-minute
window post-release), which requires a paid data source. I use daily
data and acknowledge the noise.

## What I learned

1. Small datasets fundamentally limit what deep learning can do. 224
   statements over 25 years is a tiny dataset. Methods that work well
   here — dictionaries, embeddings from pre-trained models, simple
   classifiers — are the ones that bring their own knowledge rather
   than trying to learn everything from the data.

2. The interesting question in financial NLP is rarely "positive or
   negative sentiment." It's "what changed and why does it matter in
   context." The same word can be hawkish or dovish depending on the
   macroeconomic backdrop. Dictionary approaches miss this; larger
   models might capture it but need far more data than exists for
   central bank communications.

3. Honest evaluation matters more than good numbers. A model that
   "achieves 70% directional accuracy" on a randomly shuffled split
   of 224 samples is meaningless — temporal leakage makes any such
   number untrustworthy. Reporting the mean-collapse failure honestly
   is more credible than engineering a misleading positive result.

## What I'd do with more time

- Add ECB, CNB, and BOJ statements for cross-central-bank analysis
- Use FOMC meeting minutes (much longer documents) in addition to
  statements — the minutes contain richer information but are released
  with a 3-week delay
- Incorporate press conference transcripts (available since 2011) where
  the Chair's tone often diverges from the committee statement
- Try FinBERT embeddings + simple classifier instead of end-to-end
  fine-tuning — likely more appropriate for this data size
- Build a proper evaluation set with human-labeled "important changes"
  to calibrate the diff thresholds rigorously

## Stack

Python, sentence-transformers, scikit-learn, scipy (Hungarian matching),
pandas, matplotlib, Gradio. Data from the Federal Reserve website.
Market data from Yahoo Finance.

## Links

- [Live Demo]https://huggingface.co/spaces/prherman/FOMC_sentiment_analysis
