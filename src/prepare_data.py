"""
Prepare the FOMC statements dataset from the vtasca/fed-statement-scraping CSV.
Filters to statements only, cleans text, sorts chronologically.

Usage:
    python src/prepare_data.py
    
Output:
    data/statements.csv
"""

import pandas as pd
from pathlib import Path


def prepare():
    data_dir = Path(__file__).parent.parent / "data"
    raw = pd.read_csv(data_dir / "communications_raw.csv")

    # Filter to statements only
    stmts = raw[raw["Type"] == "Statement"].copy()
    stmts["date"] = pd.to_datetime(stmts["Date"])
    stmts = stmts.sort_values("date").reset_index(drop=True)

    # Clean text: normalize whitespace, strip leading/trailing
    stmts["text"] = stmts["Text"].str.replace(r"\s+", " ", regex=True).str.strip()

    # Keep relevant columns
    out = stmts[["date", "text"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["num_words"] = out["text"].str.split().str.len()

    # Add previous statement date for easy pairing
    out["prev_date"] = out["date"].shift(1)

    out.to_csv(data_dir / "statements.csv", index=False)
    print(f"Saved {len(out)} statements to data/statements.csv")
    print(f"Date range: {out['date'].iloc[0]} to {out['date'].iloc[-1]}")
    print(f"Avg words: {out['num_words'].mean():.0f}")
    return out


if __name__ == "__main__":
    prepare()
