# Intelligent Text Deduplication using NLP and Embeddings

A reproducible pipeline for finding semantically similar text records and grouping likely duplicates. It combines sentence embeddings (when installed) with a TF-IDF cosine-similarity fallback.

## Features
- Load text records from CSV.
- Normalize text and ignore empty rows.
- Compare records using sentence-transformer embeddings or TF-IDF.
- Produce candidate duplicate pairs with similarity scores.
- Configure the similarity threshold from the command line.

## Project structure
```
src/main.py
tests/test_smoke.py
data/README.md
requirements.txt
```

## Setup
Python 3.10+ is recommended.
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Input format
Create `data/input.csv` with a column named `text`:
```csv
text
"Reset my account password"
"I need help resetting the password"
"Weather forecast for tomorrow"
```

## Run
```bash
python -m src.main --input data/input.csv --output results/duplicate_pairs.csv --threshold 0.80
```
By default the program tries the `sentence-transformers` model `all-MiniLM-L6-v2`. If the package/model is unavailable, it uses TF-IDF. The first embedding run may download model weights.

## Output
The CSV contains `left_index`, `right_index`, `similarity`, `left_text`, and `right_text`. Similarity is a candidate score, not proof that two records are duplicates. Review the threshold for your domain.

## Tests
```bash
python -m unittest discover -s tests -v
```

## Limitations
Short texts, multilingual content, domain-specific terminology, and near-duplicates with changed meaning require threshold tuning and human review. Do not treat similarity alone as an automatic deletion decision.
