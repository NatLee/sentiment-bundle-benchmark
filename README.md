# sentiment-bundle-benchmark

<p align="center">
  <img src="docs/images/cover.png" alt="sentiment-bundle-benchmark: six sentiment datasets, seven modern methods, one reproducible leaderboard" width="100%">
</p>

[![CI](https://github.com/NatLee/sentiment-bundle-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/NatLee/sentiment-bundle-benchmark/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-sentiment--classification--dataset--bundle-yellow)](https://huggingface.co/datasets/NatLee/sentiment-classification-dataset-bundle)
[![Dataset on Kaggle](https://img.shields.io/badge/kaggle-MALCoD-20beff)](https://www.kaggle.com/datasets/natlee/myanimelist-comment-dataset)

How would you classify sentiment *today*? This is a small, reproducible benchmark that answers the question on six English datasets: 135K MyAnimeList anime reviews ([MALCoD](https://www.kaggle.com/datasets/natlee/myanimelist-comment-dataset)) plus the five classic sets in the [sentiment-classification-dataset-bundle](https://huggingface.co/datasets/NatLee/sentiment-classification-dataset-bundle) (IMDB, SST-2, MR, SUBJ, MPQA).

It is for anyone choosing between a TF-IDF baseline, frozen sentence embeddings, a fine-tuned encoder and a local LLM. All seven methods see exactly the same rows with fixed seeds, and each one reports accuracy, macro-F1, training time, speed, VRAM and model size.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/leaderboard-dark.png">
  <img alt="Heatmap of macro-F1 per method and dataset" src="docs/images/leaderboard.png" width="100%">
</picture>

- **You have labels:** fine-tune a pretrained encoder. DeBERTa-v3 and ModernBERT top every dataset, with a mean macro-F1 of 92.4 and 91.3.
- **You want it cheap:** Qwen3-Embedding-0.6B, frozen, plus a logistic regression lands within two points of that (90.5) without training on a GPU.
- **You only have a CPU:** TF-IDF still gets 89.3 on IMDB in half a minute.
- **You have no labels yet:** a local 2B LLM reaches 90.3 on SST-2 with no examples at all, but fails on SUBJ (37.3) and runs slower than every trained method here.

Read gaps under about one point between fine-tuned models as noise. The [full results](docs/results.md) have the accuracy tables, confidence intervals, costs and a breakdown per dataset.

## What's inside

| Part | What you get |
|---|---|
| **Six datasets** | Anime reviews, movie reviews, short phrases and news opinions, cleaned up and de-duplicated the same way |
| **Seven methods** | From a linear model on word counts to a 2B LLM with 8 examples in the prompt |
| **Fixed splits** | Seed 42, with a fingerprint of every split, so you can check you have the same rows |
| **Honest scoring** | The test split is used once, at the end; every score has a bootstrap 95% interval |
| **One command, `sbb`** | Download, prepare, run, report, and label your own text with a model you trained |

The benchmark replaces [GURA](https://github.com/NatLee/gura-gru-unit-for-recognizing-affect), the 2019 BiGRU + attention model that was written to introduce these datasets. GURA's numbers are [kept as history](docs/results.md#gura-for-the-record).

## Quick start

You need Docker with GPU support (or a Python 3.11+ environment with PyTorch) and about 15 GB of disk
for the models.

```bash
git clone https://github.com/NatLee/sentiment-bundle-benchmark.git
cd sentiment-bundle-benchmark
docker build -t sentiment-bundle-benchmark .

# One alias so the commands below stay short. The named volume keeps downloaded models between runs.
alias sbb='docker run --rm --gpus all --memory 10g -v "$PWD:/app" -v sbb-hfcache:/cache/huggingface -w /app sentiment-bundle-benchmark'

sbb download                         # about 240 MB of Parquet into data/raw, checked by SHA-256
sbb prepare                          # fixed splits into data/processed, fingerprints into results/splits.json
sbb run --methods tfidf-logreg       # one method on all six datasets, a few minutes on CPU
sbb run                              # everything that has no result yet (about 3 GPU-hours)
sbb report --readme docs/results.md  # charts, and the tables in docs/results.md
```

Without Docker: `pip install -c constraints.txt ".[models]"` and use the `sbb` command directly.
`sbb --help` and `sbb <command> --help` list every option; `sbb list` shows the dataset and method names.

Next: [label your own text](docs/usage.md#label-your-own-text), or [reproduce the published numbers](docs/usage.md#reproducing-the-numbers).

## Documentation

| Document | What's in it |
|---|---|
| [Results](docs/results.md) | Every table and chart, what changed since 2019, and why the models are not on the Hugging Face Hub |
| [Datasets and methods](docs/datasets-and-methods.md) | What each dataset and method is, how the pipeline works, and the problems found in the original files |
| [Usage and development](docs/usage.md) | Labelling your own text, reproducing the numbers, tests and code layout |

## Citations and licences

The code is released under the [Apache-2.0 licence](LICENSE). The datasets are **not** part of this
repository and keep their own terms; `sbb download` fetches them from their publishers. Please cite them
if you use the numbers:

- MyAnimeList: N. Lee, "MyAnimeList Comment Dataset (MALCoD)," Kaggle, 2019. ODbL 1.0 (database) and DbCL 1.0 (contents).
- Bundle: N. Lee, "sentiment-classification-dataset-bundle," Hugging Face, 2023 (rebuilt as Parquet in 2026).
- IMDB: A. L. Maas et al., "Learning Word Vectors for Sentiment Analysis," ACL 2011.
- SST-2: R. Socher et al., "Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank," EMNLP 2013.
- MR: B. Pang and L. Lee, "Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales," ACL 2005.
- SUBJ: B. Pang and L. Lee, "A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts," ACL 2004.
- MPQA: J. Wiebe, T. Wilson and C. Cardie, "Annotating Expressions of Opinions and Emotions in Language," Language Resources and Evaluation, 2005.

IMDB, SST-2, MR and SUBJ are distributed for research without an explicit licence. The MPQA news texts
are for research and academic use only (see [its homepage](https://mpqa.cs.pitt.edu/)). To cite this benchmark:

```text
N. Lee, "sentiment-bundle-benchmark," GitHub, 2026. [Online]. Available: https://github.com/NatLee/sentiment-bundle-benchmark
```
