# Project Docs — GPT-2 Inference Engine in CUDA C++

This folder stores the project's facts, decisions and plans. The files are the source of truth;
chat is not. Update them when a fact changes.

| File | Contents | Status |
|---|---|---|
| [01-proposal-summary.md](01-proposal-summary.md) | What the proposal commits to (F1–F10, timeline, owners) + GPT-2 reference facts | Done |
| [02-environment.md](02-environment.md) | Verified facts about the dev machine (GPU, toolchain, disk) | Done (2026-11-17) |
| [03-open-questions.md](03-open-questions.md) | Ambiguities in the proposal + questions with proposed defaults | All answered |
| [04-decisions.md](04-decisions.md) | Final answers / decisions log + correctness tolerances + design decisions | Current |
| [05-plan.md](05-plan.md) | Architecture, file formats, kernel roadmap, verification + benchmark strategy | **Approved 2026-11-17** |
| [06-phases.md](06-phases.md) | Phase breakdown with acceptance criteria | **Approved 2026-11-17** |
| [progress.md](progress.md) | **Live implementation progress** — phase status + dated log | Current |
| [07-results-log.md](07-results-log.md) | Measured performance: kernel micro-benchmarks, end-to-end GPU, OpenMP scaling | Current (Phase 6) |
| [../report/main.tex](../report/main.tex) | Final report (tables generated from CSV by `report/make_tables.py`) | Done: `report/main.pdf` (8 pages) |
| [08-learn-the-project.md](08-learn-the-project.md) | Short course: the model, the GPU ideas, every kernel, viva questions | Current |
| [09-google-colab.md](09-google-colab.md) | Setup and inference on Google Colab (notebook: `notebooks/gpt2_colab.ipynb`) | Not yet run on Colab |

**Project root:** `D:\PDC_PROJECT` (moved from `C:\Users\23K-0924\PDC_PROJECT` on 2026-11-17).

## Conventions
- **Fact** = verified (from proposal text, a command output, or official spec). Tag the source.
- **Decision** = something we chose; record it in `04-decisions.md` with date + reason.
- **Assumption** = unverified; mark it `(ASSUMPTION)` until confirmed.
- Dates are absolute (YYYY-MM-DD).
