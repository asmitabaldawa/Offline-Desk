# Offline Assistant

A local desktop assistant built with DearPyGui and a character-level TensorFlow
CNN. It opens apps, manages todos, sets timers, searches files, reports system
info, and organizes Downloads after a preview and confirmation. No LLM or network
connection is required.

## Install and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The first launch trains and saves the intent model in `models/`. It is retrained
only when `nlu.py`'s intent list changes. The window uses a custom title bar;
Wayland sessions keep native window decorations because apps cannot position
their own windows there.

Run the tests with:

```bash
python -m pytest -q
```

## Commands

The sidebar has Chat, Apps, Todos, System, and Activity views. Safe mode is on by
default and blocks file-moving actions.

| Command | Result |
|---|---|
| `help` | List available commands |
| `open chrome` | Launch an installed app |
| `show apps` | List apps it can open |
| `todo buy milk` | Add a todo |
| `show todos` | List todos |
| `complete todo buy milk` | Complete a todo |
| `find file report` | Search files under your home folder |
| `organize downloads` | Preview, then move Downloads into category folders |
| `undo organize` | Restore the last organize run |
| `system info` | CPU, RAM, disk, and battery |
| `timer for 5 minutes` | Start a timer |

File-changing actions show a preview and need confirmation. The assistant never
deletes or overwrites files or runs shell commands. Every action is logged to
`data/audit.jsonl`.

## Benchmarking

`benchmarks.py` trains the model first if it is missing or outdated, then reports
accuracy, macro F1, and mean confidence:

```bash
python benchmarks.py
python benchmarks.py --epochs 12 --per-intent 300 --min-intent-accuracy 0.9
```

Runs are logged to `mlflow.db` and `mlruns/`. Inspect them with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>, then select the `offline-assistant` experiment. Use
`--no-tracking` to skip MLflow.

### Benchmark API

`benchmark_api.py` stores benchmark records in `data/benchmarks.db`:

```bash
python benchmark_api.py
python benchmarks.py --api-url http://127.0.0.1:5001
```

`POST /api/benchmarks` saves a record; `GET /api/benchmarks` lists recent ones
(`?limit=1..100`). The API listens on localhost with no authentication, so do not
expose it to an untrusted network.

## CI and Docker

- **Project Test CI** (`pytest.yml`) runs on every push and pull request: it runs
  the benchmark with a 0.8 accuracy gate, then `pytest`.
- **Docker Build** (`docker.yml`) is started manually via **Actions → Run
  workflow**. It builds an image, smoke-tests its imports, and uploads it as the
  `offline-assistant-docker-image` artifact. Nothing is published to a registry.

After downloading and extracting the artifact, load and run the benchmark API:

```bash
docker load --input offline-assistant-image.tar.gz
docker run --rm -p 127.0.0.1:5001:5001 -v benchmark-data:/data offline-assistant:latest
```

Override the command for other entry points:

```bash
docker run --rm -v assistant-models:/app/models \
  offline-assistant:latest python benchmarks.py --no-tracking
docker run --rm offline-assistant:latest python -m pytest -q
```

The image contains the whole project, but the UI needs an X11 display, so
`python main.py` is not usable from Docker Desktop on Windows or macOS.

## Local files

| Path | Contents |
|---|---|
| `models/` | Trained intent CNN, labels, and training metrics |
| `data/app.db` | Todo list |
| `data/audit.jsonl` | Action audit log |
| `data/last_organize.json` | Undo journal for the last organize run |
| `data/benchmarks.db` | Benchmark API records |
| `mlflow.db`, `mlruns/` | MLflow runs and artifacts |
