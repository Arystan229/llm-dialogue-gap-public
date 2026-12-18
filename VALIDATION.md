# Local validation

2026-12-18: `python -m unittest discover -s tests -v` passed 4 tests. `python reproduce.py` verified 30 tasks, 240 prompts, 2160 scores and six reference CSVs, and generated figures. `python -m framework plan --models qwen3:4b --tasks 2 --seeds 42 43` planned 32 requests without inference. Environment: Python 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8 (not the pinned 3.11.2). No fresh inference or Colab execution performed.
