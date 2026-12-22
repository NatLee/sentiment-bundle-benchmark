[Back to the README](../README.md)

# Datasets and methods

## The datasets

| Dataset | One example is | Labels | Train / val / test used here | Source |
|---|---|---|---:|---|
| **MyAnimeList** (MALCoD) | a full anime review, 2006-2019 | negative (rating 1-5) / positive (6-10) | 25,000 / 2,000 / 5,000 | bundle, from [MALCoD](https://www.kaggle.com/datasets/natlee/myanimelist-comment-dataset) |
| **IMDB** (aclImdb) | a movie review | negative / positive | 22,901 / 2,000 / 5,000 | [bundle](https://huggingface.co/datasets/NatLee/sentiment-classification-dataset-bundle) |
| **SST-2** | a movie-review sentence or phrase | negative / positive | 25,000 / 872 / 1,819 | bundle |
| **MR** | a Rotten Tomatoes snippet | negative / positive | 7,677 / 853 / 2,132 | bundle |
| **SUBJ** | a movie sentence | subjective / objective | 7,200 / 800 / 2,000 | bundle |
| **MPQA** | a short opinion phrase from the news | negative / positive | 5,863 / 651 / 1,628 | bundle |

MyAnimeList is the dataset GURA was built to show off. The benchmark splits it by time: reviews posted
before 2018 are the training pool, reviews from 2018-2019 are the test pool, so the models are always
judged on reviews written after the ones they learned from. About 81% of the reviews are positive,
which is why every table reports macro-F1 next to accuracy.

Big sets are subsampled (stratified, seed 42) to 25,000 training and 5,000 test examples so the whole
benchmark fits in about three GPU-hours. The exact rows are fingerprinted in
[`results/splits.json`](../results/splits.json). See [Notes on the data](#notes-on-the-data) for the
cleaning rules and the problems found in the original files.

## The methods

| Method | What it does | Why it is here |
|---|---|---|
| TF-IDF + logistic regression | word and bigram counts, linear model, CPU only | the classic baseline every result should beat |
| [granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) + LR | 47M-parameter embedding model, frozen, linear model on top | the cheapest "neural" option |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) + LR | strong small open embedding model, frozen, with a task instruction | best quality per GB among small embedding models in late 2026 |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), fine-tuned | 150M encoder, 2 epochs, best epoch picked on validation | the 2024 refresh of BERT: fast, long context |
| [DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base), fine-tuned | 184M encoder, same recipe | still the accuracy reference for base-size encoders |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), zero-shot | a local 2B instruction model reads the text and picks a label word | no training data at all |
| Qwen3.5-2B, 8-shot | the same model with 8 labelled examples (4 per class) in the prompt | the cheapest way to "teach" an LLM |

All models are open (Apache-2.0 or MIT), ungated and pinned to a Hub commit in
[`configs/benchmark.toml`](../configs/benchmark.toml). The LLM never generates text: the prompt ends where
the answer starts and the label whose first token is more likely wins, which is deterministic and fast.

## How the pipeline works

```mermaid
flowchart LR
    HF["Hugging Face bundle, Parquet<br/>MyAnimeList · IMDB · SST-2 · MR · SUBJ · MPQA"] --> DL
    OLD["fallback: 2023 pickles at a pinned revision,<br/>Kaggle MALCoD CSV"] -.-> DL
    DL["sbb download<br/>pinned revision, SHA-256 check"] --> PR
    PR["sbb prepare<br/>read, clean up,<br/>dedupe, fixed-seed splits"] --> SP[("data/processed<br/>train / val / test")]
    SP --> M1["TF-IDF + LR"]
    SP --> M2["frozen embeddings + LR"]
    SP --> M3["fine-tuned encoders"]
    SP --> M4["local LLM, 0- and 8-shot"]
    M1 --> RUNS
    M2 --> RUNS
    M3 --> RUNS
    M4 --> RUNS
    RUNS[("results/runs/*.json<br/>scores, time, VRAM, size")] --> REP["sbb report<br/>tables and charts"]
```

Every method sees exactly the same rows. Validation data is only used to pick hyper-parameters
(the regularisation strength C, the best fine-tuning epoch); the test split is touched once, at the end.

## Notes on the data

Re-reading the 2023 bundle for this benchmark turned up three problems, and the bundle was rebuilt as
Parquet in November 2026 to fix them. `sbb download` fetches the Parquet files. The loaders still
read the 2023 files (pinned to their revision in [`configs/benchmark.toml`](../configs/benchmark.toml)) and
both give exactly the same rows, so the split fingerprints in `results/splits.json` hold either way.

- **The 2023 files were Python pickles.** A pickle can run arbitrary code while it loads, and the Hugging
  Face viewer cannot show it. The rebuilt bundle is plain Parquet. For the old files, the loader only
  accepts the nine pandas/numpy names they actually use
  ([`safe_pickle.py`](../src/sentiment_bundle_benchmark/safe_pickle.py)) and refuses everything else.
- **Half of the 2023 IMDB training set was not real.** `aclImdb.pkl` had 50,000 training rows instead
  of 25,000: for each class, 12,500 real reviews followed by 12,500 reviews that GURA's "augmentation"
  glued together from random word spans. The fake ones are all about the average length (word-count
  spread of ~4.8 words against ~86 for real reviews). The rebuilt bundle drops them; for the old file,
  the reader finds and drops them, and refuses to continue if the layout ever changes.
- **The labels in `myanimelist-sts.pkl` were misaligned.** It held 135,077 summaries but 135,206 scores,
  and the scores slid out of line with the text: a few rows at the start, about 119 rows by the end. On
  that file, word sentiment and score have a correlation of 0.003; on the rebuilt `myanimelist` config
  it is 0.44. The rebuilt config holds the full reviews from the Kaggle MALCoD file the old one was built
  from, which has exactly the 135,206 rows the scores belong to; three rows with an impossible rating
  (0 or 11) are dropped.

Things the rebuild did not change, and how the benchmark handles them:

- **The IMDB text is pre-processed.** It is lower-cased, with punctuation and stop words removed,
  including *not*, *no* and *never*. That costs every method a few points compared with the usual IMDB
  numbers (fine-tuned base encoders reach about 95% on the original text).
- **MR, SUBJ and MPQA have no official split.** Everything is in `train`, so the benchmark carves a
  stratified 20% test split and 10% of the rest for validation with the fixed seed.
- **Duplicates.** MPQA has 2,365 repeated phrases ("complaining", "failing to support", ...), and a few
  texts repeat across splits elsewhere. Every dataset is de-duplicated the same way: copies that disagree
  on the label are dropped, otherwise one copy is kept, preferring train over validation over test.
