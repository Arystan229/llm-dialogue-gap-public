# Local validation

## Reproduction with the pinned dependencies

Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.11.2 on Windows.

| Command | Result |
| --- | --- |
| `python -m unittest discover -s tests -v` | All four tests passed, including simulated generation and resume. |
| `python reproduce.py` | Verified 30 tasks, 240 prompt configurations, 2,160 scores and six reference CSV files. Generated all three figures. |
| `python -m framework replay --tasks 30 --seeds 42 43 44 --name replay_trial01 --bootstrap 100000` | Reproduced all 33 rows of Tables 1-3 at the precision used in the paper. |
| `python -m framework plan --models qwen3:4b --tasks 2 --seeds 42 43` | Planned 32 requests locally. |
| `python generate.py` | Prepared all 2,160 study requests locally. |

All ten analysis CSV files matched the saved Colab export cell by cell. The framework's replay reports extra columns and retains full numerical precision. The comparison used the shared columns and rounded values to the precision of the published tables.

These checks used the archived responses. They did not run Colab or request fresh model responses.

## Earlier validation

2026-12-18: `python -m unittest discover -s tests -v` passed 4 tests. `python reproduce.py` verified 30 tasks, 240 prompts, 2160 scores and six reference CSVs, and generated figures. `python -m framework plan --models qwen3:4b --tasks 2 --seeds 42 43` planned 32 requests without inference. Environment: Python 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8 (not the pinned 3.11.2). No fresh inference or Colab execution performed.
