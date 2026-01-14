# prepare_data.py
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw_reviews.csv")   # your original file
OUT_PATH = Path("data/reviews.csv")       # file used by train.py

def score_to_label(score):
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

def main():
    # Read your raw CSV
    df = pd.read_csv(RAW_PATH)

    # Basic sanity check
    required_cols = {"content", "score"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Map numeric score -> string label
    df["label"] = df["score"].apply(score_to_label)

    # Rename content -> text
    df.rename(columns={"content": "text"}, inplace=True)

    # Keep only what training needs
    df_clean = df[["text", "label"]].dropna()

    # (Optional) shuffle rows
    df_clean = df_clean.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Make sure data directory exists
    OUT_PATH.parent.mkdir(exist_ok=True)

    df_clean.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned dataset to {OUT_PATH} with {len(df_clean)} rows.")
    print(df_clean.head())

if __name__ == "__main__":
    main()
