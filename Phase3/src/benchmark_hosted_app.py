
"""Automated hosted SarcasmLens benchmark using Playwright."""

import json
import re
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from playwright.sync_api import (
    sync_playwright,
    expect,
    Error as PlaywrightError,
)

# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

URL = "https://sarcasmlens.streamlit.app"

OUT = ROOT / "results" / "hosted_benchmark"
OUT.mkdir(parents=True, exist_ok=True)

WARMUP_RUNS = 3
RUNS_PER_EXAMPLE = 5

APP_TIMEOUT = 300
ACTION_TIMEOUT = 60000

EXAMPLES = {
    "Non-sarcastic": "non-sarcastic",
    "Ambiguous": "ambiguous",
    "Sarcastic": "sarcastic",
    "Challenging example": "non-sarcastic",
}

INTENDED_LABELS = {
    "Non-sarcastic": "non-sarcastic",
    "Ambiguous": "ambiguous",
    "Sarcastic": "sarcastic",
    "Challenging example": "sarcastic",
}

EXAMPLE_SOURCES = {
    "Non-sarcastic": "Selected illustrative example",
    "Ambiguous": "Selected illustrative example",
    "Sarcastic": "Selected historical test example",
    "Challenging example": "Selected illustrative failure case",
}

EXPECTED_REPLY_PREFIXES = {
    "Non-sarcastic": "Bence it was really good.",
    "Ambiguous": "Şaka gibi! Interesting decision.",
    "Sarcastic": "Wow. Cidden, Must be",
    "Challenging example": "Harika, another perfect performance!",
}

rows = []


# ============================================================
# Utility functions
# ============================================================

def log(message):
    print(message, flush=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


# ============================================================
# Detect Streamlit application
# ============================================================

def find_app_frame(page):

    log("\nDetecting Streamlit application frame...")

    deadline = time.monotonic() + APP_TIMEOUT
    last_status = 0

    while time.monotonic() < deadline:

        for frame in page.frames:

            try:

                # Automatically wake sleeping application.
                wake_button = frame.get_by_role(
                    "button",
                    name=re.compile(
                        r"Yes, get this app back up",
                        re.IGNORECASE
                    )
                )

                if wake_button.count() > 0:
                    if wake_button.first.is_visible():

                        log("Application is sleeping. Waking it up...")

                        wake_button.first.click(
                            timeout=10000
                        )

                        page.wait_for_timeout(3000)
                        break

                # Detect the actual application.
                analyze_button = frame.get_by_role(
                    "button",
                    name=re.compile(
                        r"^\s*Analyze conversation\s*$",
                        re.IGNORECASE
                    )
                )

                if analyze_button.count() > 0:

                    if analyze_button.first.is_visible():

                        log("Streamlit application detected.")
                        log(f"Application frame: {frame.url}")

                        return frame

                # Fallback for Streamlit accessibility changes.
                fallback = frame.locator("button").filter(
                    has_text=re.compile(
                        r"^\s*Analyze conversation\s*$",
                        re.IGNORECASE
                    )
                )

                if fallback.count() > 0:

                    if fallback.first.is_visible():

                        log("Application detected using fallback selector.")
                        log(f"Application frame: {frame.url}")

                        return frame

            except PlaywrightError:
                continue

        now = time.monotonic()

        if now - last_status >= 10:

            log(
                f"Waiting for application... "
                f"Detected frames: {len(page.frames)}"
            )

            last_status = now

        page.wait_for_timeout(1000)

    raise RuntimeError(
        "Could not detect the Streamlit application "
        "within the configured timeout."
    )


# ============================================================
# Button selector
# ============================================================

def find_button(frame, name):

    pattern = re.compile(
        r"^\s*" + re.escape(name) + r"\s*$",
        re.IGNORECASE
    )

    button = frame.get_by_role(
        "button",
        name=pattern
    )

    if button.count() > 0:
        return button.first

    return frame.locator("button").filter(
        has_text=pattern
    ).first


# ============================================================
# Read displayed Streamlit metric
# ============================================================

def read_metric(frame, label):

    metric = frame.get_by_test_id("stMetric").filter(
        has=frame.get_by_text(
            label,
            exact=True
        )
    )

    metric.wait_for(
        state="visible",
        timeout=ACTION_TIMEOUT
    )

    value = metric.get_by_test_id("stMetricValue")

    value.wait_for(
        state="visible",
        timeout=ACTION_TIMEOUT
    )

    return value.inner_text(
        timeout=ACTION_TIMEOUT
    ).strip()


# ============================================================
# Wait for selected example
# ============================================================

def wait_for_example(frame, example):

    reply = frame.get_by_role(
        "textbox",
        name="Code-switched reply",
        exact=True
    )

    reply.wait_for(
        state="visible",
        timeout=ACTION_TIMEOUT
    )

    expected_prefix = EXPECTED_REPLY_PREFIXES[example]

    expect(reply).to_have_value(
        re.compile(
            r"^" + re.escape(expected_prefix)
        ),
        timeout=ACTION_TIMEOUT
    )


# ============================================================
# Execute one prediction
# ============================================================

def analyze(frame, example):

    example_button = find_button(
        frame,
        example
    )

    example_button.wait_for(
        state="visible",
        timeout=ACTION_TIMEOUT
    )

    example_button.click(
        timeout=ACTION_TIMEOUT
    )

    # Confirm that the selected example is loaded.
    wait_for_example(frame, example)

    # Confirm that the previous prediction has been cleared.
    prediction_header = frame.get_by_text(
        "Prediction results",
        exact=True
    )

    prediction_header.wait_for(
        state="hidden",
        timeout=ACTION_TIMEOUT
    )

    analyze_button = find_button(
        frame,
        "Analyze conversation"
    )

    expect(analyze_button).to_be_enabled(
        timeout=ACTION_TIMEOUT
    )

    # Start browser-side timing.
    start = time.perf_counter()

    analyze_button.click(
        timeout=ACTION_TIMEOUT
    )

    # Wait for new prediction.
    prediction_header.wait_for(
        state="visible",
        timeout=ACTION_TIMEOUT
    )

    prediction = read_metric(
        frame,
        "Predicted class"
    ).lower()

    probability_text = read_metric(
        frame,
        "Estimated probability"
    )

    latency_text = read_metric(
        frame,
        "Server prediction time"
    )

    browser_ms = (
        time.perf_counter() - start
    ) * 1000

    # ========================================================
    # Parse server latency
    # ========================================================

    latency_match = re.search(
        r"([\d.]+)\s*ms",
        latency_text
    )

    if latency_match is None:

        raise ValueError(
            f"Cannot parse server latency: {latency_text}"
        )

    server_ms = float(
        latency_match.group(1)
    )

    # ========================================================
    # Parse probability
    # ========================================================

    probability_match = re.search(
        r"([\d.]+)\s*%",
        probability_text
    )

    if probability_match is None:

        raise ValueError(
            f"Cannot parse probability: {probability_text}"
        )

    probability = float(
        probability_match.group(1)
    ) / 100

    # ========================================================
    # Validate measurements
    # ========================================================

    if not np.isfinite(server_ms) or server_ms < 0:

        raise ValueError(
            f"Invalid server latency: {server_ms}"
        )

    if not 0 <= probability <= 1:

        raise ValueError(
            f"Invalid probability: {probability}"
        )

    if prediction != EXAMPLES[example]:

        raise RuntimeError(
            f"Unexpected prediction for {example}. "
            f"Expected: {EXAMPLES[example]}. "
            f"Received: {prediction}."
        )

    return {
        "example": example,
        "example_source": EXAMPLE_SOURCES[example],
        "intended_label": INTENDED_LABELS[example],
        "prediction": prediction,
        "probability": probability,
        "matches_intended_label": (
            prediction == INTENDED_LABELS[example]
        ),
        "server_latency_ms": server_ms,
        "browser_response_ms": browser_ms,
    }


# ============================================================
# Save diagnostic information
# ============================================================

def save_diagnostics(page, error):

    try:

        page.screenshot(
            path=str(OUT / "benchmark_error.png"),
            full_page=True
        )

    except Exception:
        pass

    diagnostic = {
        "timestamp_utc": utc_now(),
        "error": str(error),
        "completed_runs": len(rows),
        "frames": [],
    }

    for frame in page.frames:

        info = {
            "url": frame.url,
            "name": frame.name,
        }

        try:

            info["buttons"] = frame.locator(
                "button"
            ).all_inner_texts()

        except Exception:

            info["buttons"] = []

        diagnostic["frames"].append(info)

    with open(
        OUT / "benchmark_error.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            diagnostic,
            f,
            indent=4,
            ensure_ascii=False
        )

    log(f"\nDiagnostics saved to: {OUT}")


# ============================================================
# Statistical summary
# ============================================================

def summarize(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        raise ValueError("No measurements available.")

    return {
        "count": int(len(values)),
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "std_ms": (
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        ),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


# ============================================================
# Main benchmark
# ============================================================

def main():

    benchmark_started = utc_now()

    # Remove stale output from previous incomplete runs.
    for filename in [
        "hosted_latency_runs.csv",
        "hosted_latency_summary.csv",
        "hosted_latency_summary.json",
        "benchmark_error.png",
        "benchmark_error.json",
        "non_sarcastic.png",
        "ambiguous.png",
        "sarcastic.png",
        "challenging_example.png",
    ]:

        path = OUT / filename

        if path.exists():
            path.unlink()

    log("=" * 70)
    log("SARCASMLENS V2 — HOSTED BENCHMARK")
    log("=" * 70)

    log(f"Application: {URL}")
    log(f"Warm-up runs: {WARMUP_RUNS}")
    log(f"Runs per example: {RUNS_PER_EXAMPLE}")
    log(f"Output directory: {OUT}")

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=False
        )

        browser_version = browser.version

        context = browser.new_context(
            viewport={
                "width": 1440,
                "height": 1000
            }
        )

        page = context.new_page()

        page.set_default_timeout(
            ACTION_TIMEOUT
        )

        try:

            # =================================================
            # Open public application
            # =================================================

            log("\nOpening public application...")

            page.goto(
                URL,
                wait_until="domcontentloaded",
                timeout=120000
            )

            app_frame = find_app_frame(page)

            # =================================================
            # Warm-up predictions
            # =================================================

            log("\n" + "=" * 70)
            log("WARM-UP RUNS")
            log("=" * 70)

            for i in range(WARMUP_RUNS):

                result = analyze(
                    app_frame,
                    "Non-sarcastic"
                )

                log(
                    f"Warm-up {i + 1}/{WARMUP_RUNS}: "
                    f"{result['server_latency_ms']:.2f} ms"
                )

                page.wait_for_timeout(500)

            # =================================================
            # Recorded measurements
            # =================================================

            log("\n" + "=" * 70)
            log("HOSTED BENCHMARK")
            log("=" * 70)

            for example in EXAMPLES:

                log(f"\n{example}")
                log("-" * 50)

                for run in range(
                    1,
                    RUNS_PER_EXAMPLE + 1
                ):

                    result = analyze(
                        app_frame,
                        example
                    )

                    result["run"] = run
                    result["timestamp_utc"] = utc_now()

                    rows.append(result)

                    # Save after every completed measurement.
                    pd.DataFrame(rows).to_csv(
                        OUT / "hosted_latency_runs.csv",
                        index=False
                    )

                    log(
                        f"Run {run}/{RUNS_PER_EXAMPLE}: "
                        f"Server = "
                        f"{result['server_latency_ms']:.2f} ms "
                        f"| Browser = "
                        f"{result['browser_response_ms']:.2f} ms "
                        f"| {result['prediction']} "
                        f"| {result['probability']:.1%}"
                    )

                    page.wait_for_timeout(500)

                # Save screenshot evidence.
                filename = (
                    example.lower()
                    .replace(" ", "_")
                    .replace("-", "_")
                )

                page.screenshot(
                    path=str(OUT / f"{filename}.png"),
                    full_page=True
                )

                log(f"Screenshot saved: {filename}.png")

        except Exception as error:

            log(f"\nBENCHMARK ERROR: {error}")

            save_diagnostics(
                page,
                error
            )

            raise

        finally:

            context.close()
            browser.close()

    # ========================================================
    # Validate benchmark completeness
    # ========================================================

    df = pd.DataFrame(rows)

    expected_runs = (
        len(EXAMPLES) * RUNS_PER_EXAMPLE
    )

    if len(df) != expected_runs:

        raise RuntimeError(
            f"Expected {expected_runs} measurements, "
            f"received {len(df)}."
        )

    counts = df.groupby("example").size()

    for example in EXAMPLES:

        if counts.get(example, 0) != RUNS_PER_EXAMPLE:

            raise RuntimeError(
                f"Incomplete measurements for {example}."
            )

    # ========================================================
    # Overall statistics
    # ========================================================

    summary = {
        "application": "SarcasmLens V2",
        "url": URL,
        "hosting": "Streamlit Community Cloud",
        "browser": "Chromium",
        "browser_version": browser_version,
        "started_utc": benchmark_started,
        "completed_utc": utc_now(),
        "warmup_runs": WARMUP_RUNS,
        "runs_per_example": RUNS_PER_EXAMPLE,
        "total_recorded_runs": len(df),
        "server_latency": summarize(
            df["server_latency_ms"]
        ),
        "browser_response": summarize(
            df["browser_response_ms"]
        ),
        "per_example": {
            example: summarize(
                df.loc[
                    df["example"] == example,
                    "server_latency_ms"
                ]
            )
            for example in EXAMPLES
        },
        "notes": [
            "Warm-up measurements excluded.",
            "Server latency extracted from the public UI.",
            "Server latency excludes network, model loading and rendering.",
            "Browser response measures click-to-metric-read time.",
            "Browser response includes automation overhead.",
            "Selected examples are not an independent test set.",
            "The sarcastic example is a selected historical test sample.",
            "Displayed probabilities are rounded and uncalibrated.",
            "Repeated predictions measure latency, not generalization.",
        ],
    }

    # ========================================================
    # Save JSON summary
    # ========================================================

    with open(
        OUT / "hosted_latency_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ========================================================
    # Save CSV summary
    # ========================================================

    summary_rows = []

    for example in EXAMPLES:

        group = df.loc[
            df["example"] == example
        ]

        summary_rows.append({
            "example": example,
            **summarize(
                group["server_latency_ms"]
            )
        })

    summary_rows.append({
        "example": "Overall",
        **summary["server_latency"]
    })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        OUT / "hosted_latency_summary.csv",
        index=False
    )

    # ========================================================
    # Final report
    # ========================================================

    log("\n" + "=" * 70)
    log("HOSTED BENCHMARK COMPLETED")
    log("=" * 70)

    log(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    log("\nOVERALL SERVER LATENCY")

    log(
        json.dumps(
            summary["server_latency"],
            indent=4
        )
    )

    log("\nBROWSER RESPONSE STATISTICS")

    log(
        json.dumps(
            summary["browser_response"],
            indent=4
        )
    )

    log("\nVALIDATION")

    log(
        f"Recorded measurements: "
        f"{len(df)}/{expected_runs}"
    )

    log(
        "Expected deployed predictions: "
        "All validated"
    )

    log(f"\nResults saved to: {OUT}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    main()
