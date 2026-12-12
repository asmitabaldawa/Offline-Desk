# Offline Assistant

A cross-platform desktop assistant that classifies commands locally and runs
reviewed actions. It combines a Keras character-level intent CNN with a
Start Menu app catalog and a local todo list.

**Runtime:** Dear PyGui interface, no LLM or network service required.
**MLOps:** reproducible benchmarks, local MLflow tracking, a Flask results API,
and manually triggered GitHub Actions checks.

## Quick start

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows venv
.venv\Scripts\activate
```

```bash
# macOS and Linux
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install -r requirements.txt
python main.py
```

The first launch trains the intent model if it is missing. Run tests with
`python -m pytest -q`.

## Features

- Intent CNN with a live prediction inspector and one-click retraining.
- Start Menu app discovery with a searchable launch list.
- Local todo list with add, complete, and delete actions.
- Timers, file search, system info, and reviewed Download organization.
- Safety controls: no shell commands or file deletion, and an append-only
  audit log. App launching uses entries scanned from the Start Menu plus a
  small fallback list.

Example commands: `open discord`, `todo buy milk`, `show todos`,
`complete todo buy milk`, `organize downloads`. File-moving actions require
confirmation; Safe mode blocks them.

## MLOps workflows

<details>
<summary>MLflow</summary>

MLflow Tracking records experiments so model runs can be compared and
reproduced:

- **Experiment:** a group of related training or benchmark runs.
- **Run:** one execution, including its configuration, results, and outputs.
- **Parameters:** inputs such as random seed, epochs, or sample count.
- **Metrics:** numeric results such as accuracy, macro F1, and loss.
- **Artifacts:** files such as a trained model or label list.
- **Tracking URI:** the location of MLflow's tracking store.

This project stores run metadata in `mlflow.db` and artifacts in `mlruns/`.
Tracking helps identify which settings produced a result; it does not host
predictions or deploy models. The Flask API is a separate benchmark-results
store.

</details>

<details>
<summary>Benchmark, track, and compare models</summary>

1. Run the benchmark. The first run trains the intent CNN if its saved model is
   missing or out of date. MLflow tracking is enabled by default.

   ```bash
   python benchmarks.py
   ```

2. Optionally adjust training size or enforce minimum accuracy:

   ```bash
   python benchmarks.py --epochs 12 --per-intent 300
   python benchmarks.py --min-intent-accuracy 0.9
   ```

3. Start the MLflow dashboard in another terminal:

   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

4. Open <http://127.0.0.1:5000>, select the `offline-assistant` experiment, and
   compare benchmark runs. Intent runs log accuracy, macro F1, and mean
   confidence. Training runs include validation metrics and the saved intent
   model artifacts.

Use `python benchmarks.py --no-tracking` to run without writing MLflow data.

</details>

<details>
<summary>Submit results to the Flask API</summary>

The Flask API accepts benchmark results over HTTP and saves each submission to
`data/benchmarks.db`. It stores model names, numeric metrics, parameters, and a
server-generated timestamp; it does not upload model files. This database is
separate from MLflow's `mlflow.db` and `mlruns/`.

1. Open a terminal in the project directory and start the API:

   ```bash
   python benchmark_api.py
   ```

   Leave this terminal running. The service listens only on
   `http://127.0.0.1:5001`.

2. Open a second terminal in the project directory and run the benchmarks with
   the API URL:

   ```bash
   python benchmarks.py --api-url http://127.0.0.1:5001
   ```

   The command evaluates the intent model and sends one request: `intent-cnn`.
   MLflow tracking remains enabled by default. Add
   `--no-tracking` to skip MLflow while still sending results to this API.
   Successful submissions print the SQLite record IDs.

3. Check the saved results by opening
   <http://127.0.0.1:5001/api/benchmarks> in a browser. The endpoint returns
   the newest 50 records as JSON. To request a different page size, use
   `?limit=100` (the allowed range is 1–100).

To test the REST API without running the model benchmarks, send a sample
benchmark and then list the stored records.

**macOS and Linux:**

```bash
curl -X POST http://127.0.0.1:5001/api/benchmarks \
  -H "Content-Type: application/json" \
  -d '{"model":"api-smoke-test","metrics":{"accuracy":0.99},"params":{"source":"readme"}}'
curl http://127.0.0.1:5001/api/benchmarks
```

**Windows PowerShell:**

```powershell
$body = @{
  model = "api-smoke-test"
  metrics = @{ accuracy = 0.99 }
  params = @{ source = "readme" }
} | ConvertTo-Json -Depth 3
Invoke-RestMethod -Uri http://127.0.0.1:5001/api/benchmarks -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod -Uri http://127.0.0.1:5001/api/benchmarks
```

The POST should return the created record with an ID and timestamp; the GET
should include it. These examples append a persistent `api-smoke-test` record
to `data/benchmarks.db`.

The API exposes these two methods:

| Request | Purpose |
|---|---|
| `POST /api/benchmarks` | Validate and save one benchmark record |
| `GET /api/benchmarks?limit=50` | Return the newest records as JSON |

The POST request body has this shape:

```json
{
  "model": "intent-cnn",
  "metrics": {
    "accuracy": 0.91,
    "macro_f1": 0.90
  },
  "params": {
    "seed": 7,
    "samples": 720
  }
}
```

`model` must be a non-empty string; `metrics` must contain finite numeric
values; `params` is an optional JSON object. A successful request returns
HTTP `201` and the stored record, including its ID and timestamp.

If submission fails with a connection error, confirm the API process is still
running and that port `5001` is available. The API has no authentication and
binds to localhost, so do not expose it to an untrusted network.

</details>

<details>
<summary>Build and download the Docker image</summary>

The manual `Project Test CI` workflow builds the Flask benchmark API image only
after model benchmarks and tests pass. It exports the image as the
`offline-assistant-benchmark-api-image` workflow artifact; it does not publish
the image to a registry.

1. Open **Actions → Project Test CI**, choose **Run workflow**, and wait for
   both jobs to finish.
2. Open the completed workflow run and download the
   `offline-assistant-benchmark-api-image` artifact.
3. Extract the downloaded ZIP, then load the Docker archive:

   ```bash
   docker load --input offline-assistant-benchmark-api.tar.gz
   ```

4. Run the API with a persistent Docker volume and a localhost-only port:

   ```bash
   docker run --rm -p 127.0.0.1:5001:5001 -v benchmark-data:/data offline-assistant-benchmark-api:latest
   ```

   The API is then available at <http://127.0.0.1:5001/api/benchmarks>. The
   `benchmark-data` volume preserves SQLite results after the container stops.
   This image contains the Flask API, not the desktop GUI.

</details>

<details>
<summary>Run the CI checks</summary>

The `Project Test CI` workflow at `.github/workflows/pytest.yml` is manually
triggered only from the GitHub Actions tab. It installs dependencies, runs the
intent benchmark without MLflow tracking, checks the minimum accuracy threshold,
and runs the test suite. After those checks pass, a separate job builds the
`offline-assistant-benchmark-api:latest` Docker image, exports it as a
compressed archive, and uploads the
`offline-assistant-benchmark-api-image` artifact to that workflow run. The
image is not pushed to a registry.

</details>

## Local data

| Path | Purpose |
|---|---|
| `models/` | Trained intent model and labels |
| `mlflow.db`, `mlruns/` | MLflow run metadata and artifacts |
| `data/benchmarks.db` | Flask API benchmark results |
| `data/app.db` | Todo list |
| `data/audit.jsonl` | Assistant action audit log |

The app runs offline; MLflow and the benchmark API are optional local
development tools.

