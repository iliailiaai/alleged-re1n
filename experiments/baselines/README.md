# Evaluation Baselines

Structured benchmark summary ([`benchmarks.json`](benchmarks.json)) of all 29 base
evaluations in [`eval_results/`](../../eval_results/): our 1B-100B (49k/98k/147k/195k),
8B-100B (195k), 9 seven-thousand-step mix runs, and **14 public HuggingFace base models**
evaluated under the exact same `lm-evaluation-harness` configuration (`evaluation/harness.py`).

To print the live comparison table directly from raw JSONs:

```bash
python evaluation/summarize.py --dir eval_results
```

![Benchmarks vs HF Baselines](../plots/benchmarks_vs_hf.png)
