# Offline Assistant

A fully offline Windows, Linux, and macOS desktop assistant. Type a command, a
small on-device model classifies the intent, and a fixed reviewed action runs.
There are no LLMs and no network calls at runtime.

- **Deep learning:** Keras character-level CNN for intent classification.
- **Classical ML:** scikit-learn TF-IDF + logistic regression for expense
  categories, and character n-gram cosine similarity for note search.
- **UI:** Dear PyGui.
- **MLOps (development only):** GitHub Actions runs the tests and model
  benchmarks; MLflow records the benchmark runs locally.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # first run trains the intent model
pytest                             # unit tests need no window and no GPU
```

The first run writes `models/intent.keras`, `models/labels.json`, and local
MLflow data in `mlflow.db` with artifacts under `mlruns/`. Delete `models/` to
force retraining.

## Commands

| Say | Risk | Confirmation |
|---|---|---|
| `help` | none | no |
| `system info` | none | no |
| `list running processes` | none | no |
| `show expenses` | none | no |
| `search notes for budget` | none | no |
| `find file report` | low | no |
| `open discord` | low | no |
| `spent 12.50 on coffee` | low | no |
| `note buy milk` | low | no |
| `timer for 5 minutes` | low | no |
| `organize downloads` | medium | preview + confirm |
| `undo organize` | medium | preview + confirm |

Medium-risk actions never run on confidence alone. The UI shows a modal with
the preview; nothing moves until Confirm. Safe mode blocks both file-moving
intents entirely.

## Safety rules

- Only the 12 intents above exist. Unknown or low-confidence input is refused.
- No shell command strings. Apps are launched from a fixed allow-list with an
  argument list.
- No process termination and no file deletion.
- Files are never overwritten: organize and undo pick a new name or skip.
- Organize skips symlinks, hidden files, partial downloads, and files modified
  in the last 120 seconds.
- Undo restores the last organize run in reverse order and skips occupied
  destinations.
- Every decision appends one JSON line to `data/audit.jsonl`.
- Notes that look like passwords, tokens, API keys, or card numbers are refused.

## Apps

Edit the `APPS` dictionary in `actions.py` to change the allow-list. Fuzzy
matching uses RapidFuzz with an 85 cutoff, so `notpad` still finds `notepad`.

Default entries: notepad, calculator, paint, file explorer, chrome, firefox,
edge, discord, spotify, vscode. Platform-specific executable names are selected
at import time. A missing executable produces a user-facing error, not a crash.

## Misc Workflow

### GitHub Actions

`.github/workflows/ci.yml` runs on Python 3.12 for every push and pull
request on Ubuntu, Windows, and macOS:

1. installs `requirements.txt`;
2. trains/evaluates the CNN and the expense classifier through
   `benchmarks.py --no-tracking`, printing both benchmark lines to the
   console and failing below 0.8 intent / 0.75 expense accuracy;
3. runs `pytest` as the last step.

CI writes no MLflow data and uploads no artifact. The app itself never needs
GitHub or the network; CI is development tooling.

### MLflow

Training and benchmarks log to a local SQLite tracking database:

```bash
python benchmarks.py                 # trains if needed, logs both models
mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://127.0.0.1:5000
```

`benchmarks.py` writes two runs per execution: `benchmark-intent-cnn`
(accuracy, macro F1, mean confidence) and `benchmark-expense-logreg`
(accuracy, macro F1). First-run training also logs `intent-cnn-training`.
Artifacts include the saved Keras model and label list.

Useful options:

```bash
python benchmarks.py --epochs 12 --per-intent 300
python benchmarks.py --min-intent-accuracy 0.9 --min-expense-accuracy 0.8
python benchmarks.py --no-tracking              # console only, no MLflow writes
```

## Storage

| Path | Contents |
|---|---|
| `data/app.db` | SQLite expenses and notes |
| `data/audit.jsonl` | one JSON line per decision |
| `data/last_organize.json` | undo journal for the last organize run |
| `models/intent.keras` | intent CNN |
| `models/labels.json` | ordered labels |
| `mlflow.db` | local MLflow tracking database |
| `mlruns/` | MLflow artifact files |

## Project layout

- `main.py` - first-run training check and UI launch.
- `assistant.py` - classification, policy, confirmation, audit routing.
- `nlu.py` - CNN training, dataset generation, regex slots.
- `actions.py` - allow-listed actions, organize/undo, SQLite, timers.
- `safety.py` - sanitization, bounds, secret detection, risk, audit.
- `ui.py` - Dear PyGui tabs, worker-thread calls, confirm modal.
- `tracking.py` - local MLflow helper.
- `benchmarks.py` - ML/DL benchmark run used locally and in CI.
- `tests/` - pytest suite, no UI and no TensorFlow required for unit tests.

