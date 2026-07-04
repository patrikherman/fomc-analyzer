# FOMC Statement Analyzer

A semantic diff and tone-scoring tool for Federal Reserve FOMC statements. Instead of reading statements in isolation, this tool surfaces *what changed* between consecutive meetings — the actual signal traders and analysts care about.

**[Live Demo →](TODO)**

## Why this exists

FOMC statements are among the most carefully worded documents in finance. Markets move not on what the statement says, but on what it says *differently* from last time. A single word change ("solid" → "moderate") can move billions. Existing sentiment tools miss this entirely because they score each statement independently rather than measuring the delta.

This tool:
- **Diffs consecutive statements** at the sentence level using embedding-based alignment
- **Scores hawkish/dovish tone** and tracks the trajectory across meetings
- **Finds historically similar statements** so you can see what the market did in comparable past contexts

## Project Structure

```
fomc-analyzer/
├── data/
│   ├── communications_raw.csv  # Raw data from vtasca/fed-statement-scraping
│   └── statements.csv          # Cleaned, statements-only dataset (224 rows)
├── src/
│   ├── scrape_statements.py    # Custom FOMC statement scraper (backup)
│   ├── prepare_data.py         # Cleans raw CSV into analysis-ready format
│   ├── diff_statements.py      # Semantic diff engine (core product)
│   └── tone_scorer.py          # Dictionary-based hawkish/dovish scoring
├── models/                     # Fine-tuned model weights [TODO]
├── notebooks/                  # Exploration & evaluation [TODO]
├── app/
│   └── demo.py                 # Gradio demo with 3 tabs
├── requirements.txt
└── README.md
```

## Method

### Semantic Diffing
Sentences are embedded using `all-MiniLM-L6-v2`, then aligned across consecutive statements using the Hungarian algorithm (optimal 1-to-1 matching on cosine similarity). Each sentence pair is classified as **unchanged** (sim > 0.85), **modified** (0.55–0.85), **added**, or **removed**. An overall *change score* summarizes the magnitude of the shift.

### Tone Scoring (Baseline)
Dictionary-based scorer using curated hawkish/dovish term lists derived from the Loughran-McDonald financial sentiment lexicon and Fed-specific language. Scores are normalized by statement length. This serves as the baseline for the fine-tuned model.

Validation: the scorer correctly identifies the 2005–2006 tightening cycle as the most hawkish period and the October 2008 crisis statement as the most dovish. 224 statements scored, distribution centered near zero with appropriate tails.

### Tone Scoring (Fine-tuned) [TODO]
LoRA fine-tune of a small encoder using market reaction as a weak label.

### Similar Statements [TODO]
Nearest-neighbor retrieval by embedding similarity.

## Results

Baseline dictionary scorer on 224 statements (2000–2026):
- Most hawkish: 2006-01-31 (+0.051), 2005-12-13 (+0.050) — peak of tightening cycle ✓
- Most dovish: 2008-10-29 (-0.056) — height of financial crisis ✓
- Score correlates with known policy regimes, providing face validity

[TODO: Evaluation against market reactions, comparison with fine-tuned model]

## Limitations & Honest Assessment

- ~200 statements is a very small dataset for fine-tuning. Results should be interpreted with appropriate skepticism.
- Market reactions are noisy labels — the 30-minute post-release window captures statement impact but also noise from simultaneous data releases and positioning.
- This is a measurement tool, not a prediction system. It helps you read statements faster and notice what changed; it does not tell you what to trade.

## Setup

```bash
git clone https://huggingface.co/spaces/prherman/FOMC_sentiment_analysis
cd fomc-analyzer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Data is pre-included. To refresh from source:
python src/prepare_data.py

# Run the demo
python app/demo.py
# Opens at http://localhost:7860
# Add --share for a public link
```

## License

MIT
