# Offline Assistant

A local desktop assistant powered by a character-level TensorFlow CNN. It can
open installed apps, manage todos, search files, show system information, and
organize Downloads with a preview and confirmation.

The assistant runs locally. It does not need an LLM or network connection.

## Install and run

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
python -m pip install -r requirements.txt
python main.py
```

On first run, the app trains and saves its intent CNN. For tests and MLOps
tools, install `requirements-mlops.txt`, then run `python -m pytest -q`.

## Use the assistant

The sidebar opens the Assistant, Apps, Todo list, Intent CNN, System, and
Activity views. The Apps view lists Start Menu shortcuts; the CNN view shows
training metrics, top predictions, and a retrain button.

Try these commands:

| Command | Result |
|---|---|
| `open chrome` | Launch an installed app |
| `show apps` | Open the available apps list |
| `todo buy milk` | Add a todo |
| `complete todo buy milk` | Complete a todo |
| `show todos` | Open the todo list |
| `find file report` | Search for a file |
| `organize downloads` | Preview file moves |

File moves require confirmation. Safe mode blocks them. The assistant does not
run shell commands or delete files.

## MLOps

The project demonstrates local model training and evaluation, MLflow experiment
tracking, benchmark-result storage, and manual GitHub Actions workflows. It is a
prototype, not a production deployment. Its generated benchmark data does not
establish accuracy on real user commands.

Install the optional MLOps and test tools before using the tutorials:

```bash
python -m pip install -r requirements-mlops.txt
```

### Train, benchmark, and track with MLflow

Run the benchmark; it trains the CNN first if the saved model is missing or
outdated:

```bash
python benchmarks.py
```

Set training parameters or an accuracy gate:

```bash
python benchmarks.py --epochs 12 --per-intent 300
python benchmarks.py --min-intent-accuracy 0.9
```

Runs log parameters, accuracy, macro F1, mean confidence, and training artifacts.
Metadata is stored in `mlflow.db`; artifacts are in `mlruns/`. To compare runs,
start the local MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000> and select the `offline-assistant` experiment.
Use `python benchmarks.py --no-tracking` to skip MLflow logging.

### Store results through the Flask API

The API stores submitted benchmark records in `data/benchmarks.db`. This is
separate from MLflow and does not store model files.

1. Start the API:

   ```bash
   python benchmark_api.py
   ```

2. In another terminal, run the benchmark and submit its results:

   ```bash
   python benchmarks.py --api-url http://127.0.0.1:5001
   ```

3. View recent records at
   <http://127.0.0.1:5001/api/benchmarks>. Add `?limit=100` to request up to
   100 records.

The API provides `POST /api/benchmarks` to validate and save results, and
`GET /api/benchmarks` to list them. It binds to localhost and has no
authentication; do not expose it to an untrusted network.

### Run CI and download the Docker image

Both GitHub Actions workflows are manual:

- **Project Test CI** runs the intent benchmark, checks its accuracy threshold,
  and runs the test suite.
- **Docker Build** builds the Flask benchmark API image and uploads it as the
  `offline-assistant-docker-image` artifact. It does not publish to a registry.

To download and run the API image:

1. In GitHub, open **Actions → Docker Build → Run workflow**.
2. Download the artifact from the completed run and extract its ZIP.
3. Load the image and start the API:

   ```bash
   docker load --input offline-assistant-image.tar.gz
   docker run --rm -p 127.0.0.1:5001:5001 -v benchmark-data:/data offline-assistant:latest
   ```

The API is then available at <http://127.0.0.1:5001/api/benchmarks>. The Docker
image contains the API only, not the desktop application.

## Local files

| Path | Contents |
|---|---|
| `models/` | Trained CNN, labels, and training metrics |
| `mlflow.db`, `mlruns/` | MLflow runs and artifacts |
| `data/benchmarks.db` | Flask API benchmark records |
| `data/app.db` | Todo list |
| `data/audit.jsonl` | Local action audit log |
