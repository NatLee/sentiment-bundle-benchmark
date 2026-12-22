[Back to the README](../README.md)

# Usage and development

The commands below use the `sbb` alias from the [quick start](../README.md#quick-start).

## Label your own text

Keep the fine-tuned models with `--save-models`, then ask one of them:

```bash
sbb run --methods modernbert-base-ft --datasets myanimelist --force --save-models models
sbb predict --model-dir models/modernbert-base-ft/myanimelist \
  "The animation is gorgeous and the ending made me cry." \
  "Twelve episodes of nothing happening. I want my weekend back."
```

```text
positive   100.0%  The animation is gorgeous and the ending made me cry.
negative    97.6%  Twelve episodes of nothing happening. I want my weekend back.
```

## Reproducing the numbers

- Splits, caps and the seed live in [`configs/benchmark.toml`](../configs/benchmark.toml); the resulting row
  ids are fingerprinted per split in [`results/splits.json`](../results/splits.json). If `sbb prepare`
  gives the same `ids_sha256`, you have the same rows.
- Every run writes one JSON file to `results/runs/<method>/<dataset>.json` with the scores, a bootstrap
  95% interval, the confusion matrix, timings, peak VRAM, parameter count, the method settings and the
  library versions. A finished run is skipped next time; use `--force` to redo it.
- Exact library versions are in [`constraints.txt`](../constraints.txt); the Docker image starts from
  `pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime`.
- GPU kernels are not bit-for-bit deterministic. Re-running ModernBERT on IMDB with the same seed moved
  its macro-F1 from 91.6 to 90.9, so read gaps under about a point between fine-tuned models as noise.
- Timings come from a GPU and CPU shared with other jobs. The first ModernBERT IMDB run took 15.6 minutes
  while two other containers held the GPU, the re-run 6.4 minutes; the table keeps the re-run.

## Development

```bash
pip install -e ".[test]"
pytest                  # fast unit tests on tiny fixtures, CPU only, no downloads
pip install -e ".[models,test]"
pytest -m smoke         # every method end to end with tiny random models (downloads ~20 MB)
```

CI runs both on GitHub Actions (CPU only). The code is small on purpose:

```text
src/sentiment_bundle_benchmark/
  config.py        TOML config -> typed objects
  sources.py       downloads + SHA-256 checks
  datasets.py      the six datasets: file layouts, readers, labels, citations
  safe_pickle.py   unpickler for the 2023 files that only accepts the DataFrame building blocks
  splits.py        dedupe, fixed-seed splits, caps, fingerprints
  metrics.py       accuracy, macro-F1, confusion matrix, bootstrap intervals
  methods/         tfidf, embedding, finetune, llm (+ prompting)
  runner.py        prepare / run, one JSON per (method, dataset)
  report.py        Markdown tables and charts
  cli.py           the sbb command
```
