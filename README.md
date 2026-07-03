# MLOps Task 0 — Rolling-Mean Signal Batch Job

A minimal, reproducible batch job that reads OHLCV data, computes a
rolling mean on `close`, derives a binary signal, and writes
structured metrics + logs. Mirrors the shape of a trading-signal
pipeline stage (config-driven, deterministic, observable, containerized).

## What it does

1. Loads and validates `config.yaml` (`seed`, `window`, `version`).
2. Sets `numpy.random.seed(seed)` for reproducibility.
3. Loads and validates `data.csv` (must be readable, non-empty, and
   contain a `close` column).
4. Computes a rolling mean of `close` over `window` rows.
5. Generates a binary signal: `1` if `close > rolling_mean`, else `0`.
   - The first `window - 1` rows have no full window, so their rolling
     mean is `NaN` and they are **excluded** from signal generation and
     from `signal_rate`. This is logged explicitly (`warmup_rows_excluded`).
6. Writes `metrics.json` (always, success or failure) and `run.log`.
7. Prints the final metrics JSON to stdout.

## Files

- `run.py` — the batch job
- `config.yaml` — sample config (`seed: 42`, `window: 5`, `version: "v1"`)
- `data.csv` — provided OHLCV dataset (10,000 rows)
- `requirements.txt` — pinned Python dependencies
- `Dockerfile` — container build definition
- `metrics.json` / `run.log` — sample output from a successful run

## Local run

```bash
pip install -r requirements.txt

python run.py --input data.csv --config config.yaml \
               --output metrics.json --log-file run.log
```

No paths are hard-coded — all four arguments are required and control
where input is read from and output is written to. Exit code is `0` on
success, non-zero on failure (validation error, missing file, etc.).

## Docker

Build:

```bash
docker build -t mlops-task .
```

Run:

```bash
docker run --rm mlops-task
```

The image bundles `data.csv` and `config.yaml` and runs the job with
the standard CLI on container start. It produces `metrics.json` and
`run.log` inside the container and prints the final metrics JSON to
stdout. To persist the output files on the host, mount a volume:

```bash
docker run --rm -v "$(pwd)/out:/app" mlops-task
```

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 53,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input CSV is missing required column: 'close'"
}
```

## Error handling covered

- Missing input file
- Empty input file
- Malformed / unparseable CSV
- Missing `close` column
- Missing or invalid config fields (`seed`, `window`, `version`)
- `window` larger than the number of available rows

In every case, `metrics.json` is still written (with `status: "error"`
and an `error_message`), a full traceback is logged to `run.log`, and
the process exits with a non-zero status code.

## Reproducibility notes

- `seed` from config is passed to `numpy.random.seed()`.
- The rolling-mean/signal computation is purely deterministic given the
  same input data and config — no randomness is used in the signal
  logic itself, so `signal_rate` is identical across repeated runs on
  the same data. Only `latency_ms` (wall-clock runtime) varies between
  runs, by design.
