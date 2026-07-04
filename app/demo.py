"""
FOMC Statement Analyzer — Gradio Demo

Three tabs:
1. Statement Diff: pick two dates, see what changed
2. Tone Timeline: hawkish/dovish score across all meetings 
3. Similar Statements: find past statements with similar language

Fast version — dictionary scorer, no fine-tuned model yet.

Usage:
    python app/demo.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import gradio as gr
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

from tone_scorer import score_statement, score_tone_shift
from diff_statements import StatementDiffer, split_into_sentences

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent.parent / "data"
statements = pd.read_csv(DATA_DIR / "statements.csv")
statements["date"] = pd.to_datetime(statements["date"])
dates = statements["date"].dt.strftime("%Y-%m-%d").tolist()

# Pre-compute tone scores for all statements
print("Scoring all statements...")
tone_scores = []
for _, row in statements.iterrows():
    ts = score_statement(row["text"])
    tone_scores.append({
        "date": row["date"],
        "score": ts.score,
        "label": ts.label_with_strength,
        "hawkish_count": ts.hawkish_count,
        "dovish_count": ts.dovish_count,
    })
tone_df = pd.DataFrame(tone_scores)

# Lazy-load the differ (needs sentence-transformers model download)
_differ = None

def get_differ():
    global _differ
    if _differ is None:
        print("Loading sentence-transformer model (first time only)...")
        _differ = StatementDiffer("all-MiniLM-L6-v2")
    return _differ


# ---------------------------------------------------------------------------
# Tab 1: Diff View
# ---------------------------------------------------------------------------
def format_diff_html(old_date: str, new_date: str) -> str:
    """Generate an HTML diff view between two statements."""
    old_row = statements[statements["date"] == pd.Timestamp(old_date)]
    new_row = statements[statements["date"] == pd.Timestamp(new_date)]

    if old_row.empty or new_row.empty:
        return "<p>Statement not found for selected date.</p>"

    old_text = old_row.iloc[0]["text"]
    new_text = new_row.iloc[0]["text"]

    differ = get_differ()
    result = differ.diff(old_text, new_text, old_date, new_date)

    # Also get tone shift
    shift = score_tone_shift(old_text, new_text)

    # Build HTML
    html = f"""
    <div style="font-family: 'Inter', system-ui, sans-serif; max-width: 800px;">
        <div style="display: flex; gap: 16px; margin-bottom: 20px; flex-wrap: wrap;">
            <div style="background: #1a1a2e; color: #e0e0e0; padding: 12px 18px;
                        border-radius: 8px; flex: 1; min-width: 200px;">
                <div style="font-size: 12px; opacity: 0.7; text-transform: uppercase;
                            letter-spacing: 0.5px;">Change Score</div>
                <div style="font-size: 28px; font-weight: 700; color: {
                    '#ff6b6b' if result.change_score > 0.3 else
                    '#ffd93d' if result.change_score > 0.15 else '#6bcb77'
                };">{result.change_score:.2f}</div>
            </div>
            <div style="background: #1a1a2e; color: #e0e0e0; padding: 12px 18px;
                        border-radius: 8px; flex: 1; min-width: 200px;">
                <div style="font-size: 12px; opacity: 0.7; text-transform: uppercase;
                            letter-spacing: 0.5px;">Tone Shift</div>
                <div style="font-size: 28px; font-weight: 700; color: {
                    '#ff6b6b' if shift['shift'] > 0.02 else
                    '#6bcb77' if shift['shift'] < -0.02 else '#ffd93d'
                };">{shift['shift']:+.3f}</div>
                <div style="font-size: 13px; opacity: 0.8;">{shift['interpretation']}</div>
            </div>
            <div style="background: #1a1a2e; color: #e0e0e0; padding: 12px 18px;
                        border-radius: 8px; flex: 1; min-width: 200px;">
                <div style="font-size: 12px; opacity: 0.7; text-transform: uppercase;
                            letter-spacing: 0.5px;">Changes</div>
                <div style="font-size: 14px; margin-top: 6px;">
                    <span style="color: #6bcb77;">●</span> {result.summary_stats.get('unchanged', 0)} unchanged
                    <span style="color: #ffd93d; margin-left: 8px;">●</span> {result.summary_stats.get('modified', 0)} modified
                    <span style="color: #ff6b6b; margin-left: 8px;">●</span> {result.summary_stats.get('added', 0)} added
                    <span style="color: #888; margin-left: 8px;">●</span> {result.summary_stats.get('removed', 0)} removed
                </div>
            </div>
        </div>
        <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
                    color: #888; margin-bottom: 12px; font-weight: 600;">
            Sentence-by-sentence diff: {old_date} → {new_date}
        </div>
    """

    for d in result.diffs:
        if d.status == "unchanged":
            html += f"""
            <div style="padding: 8px 12px; margin: 4px 0; border-left: 3px solid #333;
                        color: #999; font-size: 13px; line-height: 1.5;">
                {d.new_sentence}
            </div>"""
        elif d.status == "modified":
            html += f"""
            <div style="padding: 10px 12px; margin: 6px 0; background: #2a2a1e;
                        border-left: 3px solid #ffd93d; font-size: 13px; line-height: 1.5;">
                <div style="color: #999; text-decoration: line-through; margin-bottom: 6px;">
                    {d.old_sentence}
                </div>
                <div style="color: #ffd93d;">
                    {d.new_sentence}
                </div>
                <div style="font-size: 11px; color: #666; margin-top: 4px;">
                    similarity: {d.similarity:.2f}
                </div>
            </div>"""
        elif d.status == "added":
            html += f"""
            <div style="padding: 10px 12px; margin: 6px 0; background: #1e2a1e;
                        border-left: 3px solid #6bcb77; font-size: 13px; line-height: 1.5;
                        color: #6bcb77;">
                + {d.new_sentence}
            </div>"""
        elif d.status == "removed":
            html += f"""
            <div style="padding: 10px 12px; margin: 6px 0; background: #2a1e1e;
                        border-left: 3px solid #ff6b6b; font-size: 13px; line-height: 1.5;
                        color: #ff6b6b; text-decoration: line-through;">
                − {d.old_sentence}
            </div>"""

    html += "</div>"
    return html


def on_new_date_change(new_date: str):
    """When the user picks a new date, auto-select the previous meeting."""
    idx = dates.index(new_date) if new_date in dates else -1
    if idx > 0:
        return dates[idx - 1]
    return dates[0] if dates else ""


# ---------------------------------------------------------------------------
# Tab 2: Tone Timeline
# ---------------------------------------------------------------------------
def plot_tone_timeline():
    """Plot hawkish/dovish scores across all meetings."""
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    dates_plot = tone_df["date"]
    scores = tone_df["score"]

    # Color by sign
    colors = ["#ff6b6b" if s > 0 else "#6bcb77" if s < 0 else "#888"
              for s in scores]

    ax.bar(dates_plot, scores, color=colors, width=20, alpha=0.7)

    # Add a rolling average
    rolling = scores.rolling(window=5, center=True).mean()
    ax.plot(dates_plot, rolling, color="#ffd93d", linewidth=2, alpha=0.8,
            label="5-meeting rolling avg")

    ax.axhline(y=0, color="#444", linewidth=0.5)
    ax.set_ylabel("← Dovish    Hawkish →", color="#aaa", fontsize=11)
    ax.set_xlabel("")
    ax.tick_params(colors="#888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.legend(facecolor="#0d1117", edgecolor="#333", labelcolor="#aaa")

    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()

    plt.tight_layout()
    return fig


def get_tone_table():
    """Return a styled dataframe of recent tone scores."""
    recent = tone_df.tail(20).copy()
    recent["date_str"] = recent["date"].dt.strftime("%Y-%m-%d")
    recent["score_fmt"] = recent["score"].apply(lambda x: f"{x:+.4f}")

    # Compute shift from previous
    recent["shift"] = recent["score"].diff()
    recent["shift_fmt"] = recent["shift"].apply(
        lambda x: f"{x:+.4f}" if pd.notna(x) else "—"
    )

    return recent[["date_str", "label", "score_fmt", "shift_fmt"]].rename(
        columns={
            "date_str": "Date",
            "label": "Tone",
            "score_fmt": "Score",
            "shift_fmt": "Shift",
        }
    )


# ---------------------------------------------------------------------------
# Tab 3: Custom Text Analysis
# ---------------------------------------------------------------------------
def analyze_custom_text(text: str) -> str:
    """Score arbitrary text for hawkish/dovish tone."""
    if not text.strip():
        return "Paste a statement or excerpt to analyze."

    ts = score_statement(text)

    html = f"""
    <div style="font-family: 'Inter', system-ui, sans-serif;">
        <div style="background: #1a1a2e; padding: 16px; border-radius: 8px;
                    margin-bottom: 16px; color: #e0e0e0;">
            <div style="font-size: 32px; font-weight: 700; color: {
                '#ff6b6b' if ts.score > 0 else '#6bcb77' if ts.score < 0 else '#ffd93d'
            };">{ts.label_with_strength}</div>
            <div style="font-size: 18px; color: #aaa; margin-top: 4px;">
                Score: {ts.score:+.4f}
            </div>
        </div>
        <div style="display: flex; gap: 16px; flex-wrap: wrap;">
            <div style="flex: 1; min-width: 250px;">
                <div style="font-size: 12px; text-transform: uppercase;
                            letter-spacing: 1px; color: #ff6b6b; margin-bottom: 8px;
                            font-weight: 600;">
                    Hawkish terms ({ts.hawkish_count})
                </div>
                <div style="color: #ccc; font-size: 13px; line-height: 1.8;">
                    {', '.join(sorted(set(ts.hawkish_matches))) or 'None found'}
                </div>
            </div>
            <div style="flex: 1; min-width: 250px;">
                <div style="font-size: 12px; text-transform: uppercase;
                            letter-spacing: 1px; color: #6bcb77; margin-bottom: 8px;
                            font-weight: 600;">
                    Dovish terms ({ts.dovish_count})
                </div>
                <div style="color: #ccc; font-size: 13px; line-height: 1.8;">
                    {', '.join(sorted(set(ts.dovish_matches))) or 'None found'}
                </div>
            </div>
        </div>
    </div>
    """
    return html


# ---------------------------------------------------------------------------
# Build the app
# ---------------------------------------------------------------------------
def build_app():
    with gr.Blocks(
        title="FOMC Statement Analyzer",
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css="""
            .gradio-container { max-width: 960px !important; }
            footer { display: none !important; }
        """,
    ) as app:
        gr.Markdown(
            """
            # FOMC Statement Analyzer
            Semantic diff and tone scoring for Federal Reserve statements.
            Markets move on what *changed*, not what was said.
            """
        )

        with gr.Tab("Statement Diff"):
            gr.Markdown("Compare two FOMC statements side by side. "
                        "Selecting a date auto-picks the previous meeting.")
            with gr.Row():
                new_date = gr.Dropdown(
                    choices=dates[::-1],  # most recent first
                    value=dates[-1] if dates else None,
                    label="Current Statement",
                )
                old_date = gr.Dropdown(
                    choices=dates[::-1],
                    value=dates[-2] if len(dates) > 1 else None,
                    label="Previous Statement",
                )
            diff_btn = gr.Button("Compare", variant="primary")
            diff_output = gr.HTML()

            new_date.change(
                fn=on_new_date_change,
                inputs=[new_date],
                outputs=[old_date],
            )
            diff_btn.click(
                fn=format_diff_html,
                inputs=[old_date, new_date],
                outputs=[diff_output],
            )

        with gr.Tab("Tone Timeline"):
            gr.Markdown("Hawkish/dovish tone score across all FOMC meetings "
                        "since 2000. Dictionary-based baseline scorer.")
            timeline_plot = gr.Plot()
            tone_table = gr.Dataframe(
                value=get_tone_table(),
                label="Last 20 meetings",
            )
            app.load(fn=plot_tone_timeline, outputs=[timeline_plot])

        with gr.Tab("Analyze Text"):
            gr.Markdown("Paste any text — a statement, an excerpt, your own "
                        "notes — and get a hawkish/dovish score.")
            text_input = gr.Textbox(
                lines=8,
                placeholder="Paste FOMC statement text here...",
                label="Text to analyze",
            )
            analyze_btn = gr.Button("Score", variant="primary")
            analysis_output = gr.HTML()
            analyze_btn.click(
                fn=analyze_custom_text,
                inputs=[text_input],
                outputs=[analysis_output],
            )

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(share=True)
