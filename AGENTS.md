# Project Training Execution Policy (Kaggle-Only)

- **ONLY train models on Kaggle** (via `D:\VSF\tweet_topic_benchmark\scripts\build_package_notebooks.py` + `scripts/kaggle_dispatcher.py` / Kaggle kernels).
- **STRICTLY FORBIDDEN to run any model training locally** (neither local CPU nor local GPU — no `model.fit()`, no local PyTorch/HF training loops, not even smoke training locally).
- Local machine is restricted to code editing, lightweight pure-CPU preprocessing/unit tests (no training), metric/error analysis on pulled Kaggle outputs, chart/slide generation, and Kaggle packaging/dispatching.
