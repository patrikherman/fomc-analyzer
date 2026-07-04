"""
Fetch market reaction data for each FOMC statement.

Uses SPY daily data from Yahoo Finance. For each statement:
- FOMC releases at 2:00 PM ET
- We compute the return from previous close to statement-day close
  (this captures the afternoon move after the release)
- Also compute next-day return and 2-day return for comparison

The return becomes the label for fine-tuning:
- Positive return → market read it as dovish (easing = stocks up)
- Negative return → market read it as hawkish (tightening = stocks down)

Note: this is a NOISY label. Other things move markets on FOMC days.
That's fine — we acknowledge it in the writeup.

Usage:
    pip install yfinance
    python src/market_data.py

Output:
    data/statements_with_returns.csv
"""

import pandas as pd
import yfinance as yf
from pathlib import Path


def fetch_spy_data(start_date, end_date):
    """Fetch SPY daily OHLCV data."""
    spy = yf.download("SPY", start=start_date, end=end_date, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy.index = pd.to_datetime(spy.index)
    return spy


def compute_returns(statements, spy):
    """
    For each FOMC statement date, compute market returns.

    Returns are computed as:
    - return_0d: prev close → statement day close (captures 2PM release)
    - return_1d: prev close → next day close
    - return_2d: prev close → 2 days later close
    """
    spy_close = spy["Close"].copy()
    spy_close.index = spy_close.index.tz_localize(None)

    results = []
    for _, row in statements.iterrows():
        date = pd.Timestamp(row["date"])

        trading_days = spy_close.index[spy_close.index >= date]
        if len(trading_days) == 0:
            results.append({**row.to_dict(), "return_0d": None,
                           "return_1d": None, "return_2d": None})
            continue

        stmt_day = trading_days[0]

        prev_days = spy_close.index[spy_close.index < stmt_day]
        if len(prev_days) == 0:
            results.append({**row.to_dict(), "return_0d": None,
                           "return_1d": None, "return_2d": None})
            continue

        prev_day = prev_days[-1]
        prev_close = spy_close[prev_day]

        return_0d = (spy_close[stmt_day] - prev_close) / prev_close

        future_days = spy_close.index[spy_close.index > stmt_day]
        return_1d = None
        return_2d = None

        if len(future_days) >= 1:
            return_1d = (spy_close[future_days[0]] - prev_close) / prev_close
        if len(future_days) >= 2:
            return_2d = (spy_close[future_days[1]] - prev_close) / prev_close

        results.append({
            **row.to_dict(),
            "return_0d": round(float(return_0d), 6),
            "return_1d": round(float(return_1d), 6) if return_1d is not None else None,
            "return_2d": round(float(return_2d), 6) if return_2d is not None else None,
        })

    return pd.DataFrame(results)


def main():
    data_dir = Path(__file__).parent.parent / "data"
    statements = pd.read_csv(data_dir / "statements.csv")

    print(f"Loaded {len(statements)} statements")
    print(f"Date range: {statements['date'].min()} to {statements['date'].max()}")

    print("Fetching SPY data from Yahoo Finance...")
    spy = fetch_spy_data("1999-12-01", "2026-12-31")
    print(f"Got {len(spy)} trading days of SPY data")

    print("Computing returns around each FOMC statement...")
    df = compute_returns(statements, spy)

    missing = df["return_0d"].isna().sum()
    if missing > 0:
        print(f"Warning: {missing} statements without return data")

    output_path = data_dir / "statements_with_returns.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

    valid = df.dropna(subset=["return_0d"])
    print(f"\n=== Return Statistics (n={len(valid)}) ===")
    print(f"Same-day return:  mean={valid['return_0d'].mean():.4%}, "
          f"std={valid['return_0d'].std():.4%}")
    print(f"1-day return:     mean={valid['return_1d'].mean():.4%}, "
          f"std={valid['return_1d'].std():.4%}")

    print(f"\nBiggest positive reactions (dovish surprise):")
    for _, r in valid.nlargest(3, "return_0d").iterrows():
        print(f"  {r['date']}: {r['return_0d']:+.4%}")

    print(f"\nBiggest negative reactions (hawkish surprise):")
    for _, r in valid.nsmallest(3, "return_0d").iterrows():
        print(f"  {r['date']}: {r['return_0d']:+.4%}")


if __name__ == "__main__":
    main()