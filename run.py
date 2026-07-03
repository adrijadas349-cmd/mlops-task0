#!/usr/bin/env python3
"""
run.py - Minimal MLOps-style batch job.

Loads a YAML config, reads an OHLCV CSV, computes a rolling mean on
`close`, derives a binary signal, and writes structured metrics + logs.

Usage:
    python run.py --input data.csv --config config.yaml \
                   --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_FIELDS = ("seed", "window", "version")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Minimal MLOps batch job: rolling-mean signal generator."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV (OHLCV data).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON.")
    parser.add_argument("--log-file", required=True, help="Path to write log file.")
    return parser.parse_args()


def setup_logging(log_file_path):
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z"
    )

    file_handler = logging.FileHandler(log_file_path, mode="w")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


def write_metrics(output_path, payload, logger):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


def fail(output_path, logger, version, message):
    logger.error("Job failed: %s", message)
    payload = {
        "version": version if version is not None else "unknown",
        "status": "error",
        "error_message": message,
    }
    write_metrics(output_path, payload, logger)
    logger.info("Job end | status=error")
    print(json.dumps(payload, indent=2))
    sys.exit(1)


def load_config(config_path, logger):
    if not os.path.isfile(config_path):
        raise ValueError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Config file is not valid YAML: {e}")

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a YAML mapping (key: value pairs).")

    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise ValueError(f"Config is missing required field(s): {', '.join(missing)}")

    seed, window, version = config["seed"], config["window"], config["version"]

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"Config field 'seed' must be an integer, got: {seed!r}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(f"Config field 'window' must be a positive integer, got: {window!r}")
    if not isinstance(version, str) or not version:
        raise ValueError(f"Config field 'version' must be a non-empty string, got: {version!r}")

    logger.info("Config loaded from %s", config_path)
    logger.info("Config validated | seed=%s window=%s version=%s", seed, window, version)
    return config


def load_dataset(input_path, logger):
    if not os.path.isfile(input_path):
        raise ValueError(f"Input file not found: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Input file has no parseable data: {input_path}")
    except pd.errors.ParserError as e:
        raise ValueError(f"Input file is not a valid CSV: {e}")

    if df.empty:
        raise ValueError(f"Input file contains no data rows: {input_path}")

    if "close" not in df.columns:
        raise ValueError("Input CSV is missing required column: 'close'")

    if not pd.api.types.is_numeric_dtype(df["close"]):
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        if df["close"].isna().all():
            raise ValueError("Column 'close' contains no valid numeric values.")

    logger.info("Dataset loaded from %s | rows=%d columns=%s", input_path, len(df), list(df.columns))
    return df


def main():
    args = parse_args()
    logger = setup_logging(args.log_file)
    start_time = time.time()
    logger.info("Job start | input=%s config=%s output=%s", args.input, args.config, args.log_file)

    version = None
    try:
        config = load_config(args.config, logger)
        version = config["version"]
        seed, window = config["seed"], config["window"]

        np.random.seed(seed)
        logger.info("Random seed set | seed=%d", seed)

        df = load_dataset(args.input, logger)
        rows_processed = len(df)

        if window > rows_processed:
            raise ValueError(
                f"Config 'window' ({window}) exceeds number of data rows ({rows_processed})."
            )

        logger.info("Computing rolling mean | window=%d", window)
        df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
        # First (window-1) rows have no full window: rolling_mean is NaN by design.
        # These rows are excluded from signal generation and metrics below.
        n_warmup = int(df["rolling_mean"].isna().sum())
        logger.info(
            "Rolling mean computed | warmup_rows_excluded=%d (NaN, insufficient window)",
            n_warmup,
        )

        logger.info("Generating binary signal | rule=close>rolling_mean")
        valid = df["rolling_mean"].notna()
        df["signal"] = np.nan
        df.loc[valid, "signal"] = (df.loc[valid, "close"] > df.loc[valid, "rolling_mean"]).astype(int)

        signal_values = df.loc[valid, "signal"]
        if signal_values.empty:
            raise ValueError("No rows available to compute signal after applying rolling window.")

        signal_rate = float(signal_values.mean())
        latency_ms = int(round((time.time() - start_time) * 1000))

        logger.info(
            "Metrics summary | rows_processed=%d signal_rate=%.4f latency_ms=%d",
            rows_processed, signal_rate, latency_ms,
        )

        payload = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }
        write_metrics(args.output, payload, logger)
        logger.info("Job end | status=success")
        print(json.dumps(payload, indent=2))
        sys.exit(0)

    except Exception as e:
        logger.exception("Exception encountered during job execution.")
        fail(args.output, logger, version, str(e))


if __name__ == "__main__":
    main()
