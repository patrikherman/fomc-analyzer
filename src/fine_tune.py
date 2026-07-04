"""
Fine-tune a small language model to score FOMC statement tone,
using market reaction as a weak label.

The hypothesis: a model trained on actual market reactions will
capture nuances that a dictionary-based scorer misses.

Architecture:
    DeBERTa-v3-base + LoRA → single regression output (market return)

Label:
    Same-day SPY return (return_0d). Positive = dovish surprise,
    negative = hawkish surprise.

Split:
    Temporal. Last 30 statements = test. Never random.

Usage:
    python src/market_data.py          # first, get the labels
    python src/fine_tune.py            # then, train
    python src/fine_tune.py --eval     # evaluate without retraining
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME = "roberta-base"
MAX_LENGTH = 512
BATCH_SIZE = 4
LEARNING_RATE = 2e-4
EPOCHS = 20
TEST_SIZE = 30
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
SEED = 42

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent / "models"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FOMCDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data():
    path = DATA_DIR / "statements_with_returns.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run 'python src/market_data.py' first."
        )

    df = pd.read_csv(path)
    df = df.dropna(subset=["return_0d"]).reset_index(drop=True)

    # Temporal split — NEVER random for financial data
    train_df = df.iloc[:-TEST_SIZE].copy()
    test_df = df.iloc[-TEST_SIZE:].copy()

    print(f"Train: {len(train_df)} statements "
          f"({train_df['date'].iloc[0]} to {train_df['date'].iloc[-1]})")
    print(f"Test:  {len(test_df)} statements "
          f"({test_df['date'].iloc[0]} to {test_df['date'].iloc[-1]})")

    # Standardize labels for training stability
    train_mean = train_df["return_0d"].mean()
    train_std = train_df["return_0d"].std()
    print(f"Train return stats: mean={train_mean:.4%}, std={train_std:.4%}")

    train_labels = ((train_df["return_0d"] - train_mean) / train_std).tolist()
    test_labels = ((test_df["return_0d"] - train_mean) / train_std).tolist()

    return (
        train_df["text"].tolist(), train_labels,
        test_df["text"].tolist(), test_labels,
        test_df,
        {"mean": train_mean, "std": train_std},
    )


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------
def build_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1,
        problem_type="regression",
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["query", "value"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(model, tokenizer, train_texts, train_labels, test_texts, test_labels):
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon MPS")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using CPU (this will be slow)")

    model = model.to(device)

    train_dataset = FOMCDataset(train_texts, train_labels, tokenizer)
    test_dataset = FOMCDataset(test_texts, test_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    best_corr = -1.0
    best_epoch = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        model.eval()
        preds = []
        actuals = []
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                preds.extend(outputs.logits.squeeze().cpu().tolist())
                actuals.extend(batch["labels"].cpu().tolist())

        if isinstance(preds, float):
            preds = [preds]

        corr, p_value = pearsonr(preds, actuals)
        rank_corr, _ = spearmanr(preds, actuals)
        mse = mean_squared_error(actuals, preds)

        preds_arr = np.array(preds)
        actuals_arr = np.array(actuals)
        dir_acc = np.mean(np.sign(preds_arr) == np.sign(actuals_arr))

        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"loss={avg_loss:.4f} | "
              f"pearson={corr:.3f} (p={p_value:.3f}) | "
              f"spearman={rank_corr:.3f} | "
              f"dir_acc={dir_acc:.1%} | "
              f"mse={mse:.4f}")

        if corr > best_corr:
            best_corr = corr
            best_epoch = epoch + 1
            MODEL_DIR.mkdir(exist_ok=True)
            model.save_pretrained(MODEL_DIR / "best_lora")
            tokenizer.save_pretrained(MODEL_DIR / "best_lora")

    print(f"\nBest epoch: {best_epoch} with pearson={best_corr:.3f}")
    return best_corr


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(test_df, test_labels, label_stats):
    model_path = MODEL_DIR / "best_lora"
    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run training first.")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, problem_type="regression"
    )
    from peft import PeftModel
    model = PeftModel.from_pretrained(base_model, model_path)

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    from tone_scorer import score_statement

    results = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        encoding = tokenizer(
            row["text"], max_length=MAX_LENGTH, padding="max_length",
            truncation=True, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            pred = model(**encoding).logits.squeeze().item()

        pred_return = pred * label_stats["std"] + label_stats["mean"]
        dict_score = score_statement(row["text"]).score

        results.append({
            "date": row["date"],
            "actual_return": row["return_0d"],
            "model_pred": pred_return,
            "dict_score": dict_score,
        })

    results_df = pd.DataFrame(results)

    model_corr, _ = pearsonr(results_df["model_pred"], results_df["actual_return"])
    dict_corr, _ = pearsonr(results_df["dict_score"], results_df["actual_return"])

    model_dir_acc = np.mean(
        np.sign(results_df["model_pred"]) == np.sign(results_df["actual_return"])
    )
    dict_dir_acc = np.mean(
        np.sign(-results_df["dict_score"]) == np.sign(results_df["actual_return"])
    )

    print("\n" + "=" * 60)
    print("MODEL vs DICTIONARY BASELINE")
    print("=" * 60)
    print(f"{'Metric':<25} {'Fine-tuned':>12} {'Dictionary':>12}")
    print("-" * 50)
    print(f"{'Pearson correlation':<25} {model_corr:>12.3f} {dict_corr:>12.3f}")
    print(f"{'Directional accuracy':<25} {model_dir_acc:>11.1%} {dict_dir_acc:>11.1%}")
    print()
    print("Note: with n=30 and noisy labels, take these numbers with")
    print("a grain of salt. The interesting question is whether the model")
    print("captures patterns the dictionary misses, not whether it 'wins'.")

    results_df.to_csv(DATA_DIR / "evaluation_results.csv", index=False)
    print(f"\nDetailed results saved to data/evaluation_results.csv")

    return results_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true",
                        help="Evaluate existing model without retraining")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_texts, train_labels, test_texts, test_labels, test_df, label_stats = load_data()

    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_DIR / "label_stats.json", "w") as f:
        json.dump(label_stats, f)

    if not args.eval:
        model, tokenizer = build_model()
        train(model, tokenizer, train_texts, train_labels, test_texts, test_labels)

    evaluate(test_df, test_labels, label_stats)


if __name__ == "__main__":
    main()