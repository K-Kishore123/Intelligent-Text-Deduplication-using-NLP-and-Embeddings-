"""Find semantically similar text pairs from a CSV file."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def normalize(text: object) -> str:
    return " ".join(str(text).strip().lower().split()) if pd.notna(text) else ""

def build_similarity(texts: list[str]):
    """Return a dense similarity matrix and the backend name."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors @ vectors.T, "sentence-transformers"
    except (ImportError, OSError, RuntimeError, ValueError):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(texts)
        return cosine_similarity(matrix), "tfidf"

def find_duplicates(texts: list[str], threshold: float = 0.80) -> pd.DataFrame:
    cleaned = [normalize(t) for t in texts]
    valid = [(i, t) for i, t in enumerate(cleaned) if t]
    columns = ["left_index", "right_index", "similarity", "left_text", "right_text"]
    if len(valid) < 2:
        return pd.DataFrame(columns=columns)
    original_indices, valid_texts = zip(*valid)
    scores, _ = build_similarity(list(valid_texts))
    rows = []
    for i in range(len(valid_texts)):
        for j in range(i + 1, len(valid_texts)):
            score = float(scores[i][j])
            if score >= threshold:
                rows.append({"left_index": original_indices[i], "right_index": original_indices[j],
                             "similarity": round(score, 4), "left_text": valid_texts[i],
                             "right_text": valid_texts[j]})
    return pd.DataFrame(rows, columns=columns)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV file containing a 'text' column")
    parser.add_argument("--output", default="results/duplicate_pairs.csv")
    parser.add_argument("--threshold", type=float, default=0.80)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    data = pd.read_csv(args.input)
    if "text" not in data.columns:
        raise ValueError("Input CSV must contain a 'text' column")
    result = find_duplicates(data["text"].tolist(), args.threshold)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Wrote {len(result)} candidate pairs to {output}")

if __name__ == "__main__":
    main()
