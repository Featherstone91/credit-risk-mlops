import argparse
import os
import time

import numpy as np
import requests

from src.data import load_data, prepare_data, split_data
from src.database import record_outcome

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def simulate_traffic(count, mode, interval, seed):
    rng = np.random.default_rng(seed)

    df = load_data()
    X, y = prepare_data(df)

    _, X_reference, _, _, y_reference, _ = split_data(X, y)

    successful = 0
    failed = 0
    probabilities = []
    latencies = []

    for i in range(count):
        index = rng.integers(0, len(X_reference))
        customer = X_reference.iloc[index].copy()

        if mode == "drift":
            customer["LIMIT_BAL"] = max(
                10000, int(customer["LIMIT_BAL"] * 0.6)
            )

            for column in [
                "PAY_0", "PAY_2", "PAY_3",
                "PAY_4", "PAY_5", "PAY_6"
            ]:
                customer[column] = min(
                    8, int(customer[column]) + 2
                )

            for column in [
                "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
            ]:
                customer[column] = int(customer[column] * 0.4)

        payload = {
            key: int(value)
            for key, value in customer.items()
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=15
            )
            response.raise_for_status()

            result = response.json()

            if mode == "normal":
                record_outcome(
                    prediction_id=result["prediction_id"],
                    actual_default=int(y_reference.iloc[index]),
                    source="uci_validation_replay"
                )

            successful += 1
            probabilities.append(result["default_probability"])
            latencies.append(result["latency_ms"])

            print(
                f"{i + 1}/{count} | "
                f"Mode: {mode} | "
                f"Default probability: "
                f"{result['default_probability']:.4f} | "
                f"Latency: {result['latency_ms']:.2f} ms"
            )

        except requests.RequestException as exc:
            failed += 1
            print(f"{i + 1}/{count} | Failed: {exc}")

        time.sleep(interval)

    print("\nSimulation summary")
    print("Traffic mode:", mode)
    print("Successful requests:", successful)
    print("Failed requests:", failed)

    if probabilities:
        print(
            "Average default probability:",
            round(float(np.mean(probabilities)), 4)
        )
        print(
            "Average inference latency:",
            round(float(np.mean(latencies)), 2),
            "ms"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--count", type=int, default=100)
    parser.add_argument(
        "--mode",
        choices=["normal", "drift"],
        default="normal"
    )
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    simulate_traffic(
        args.count,
        args.mode,
        args.interval,
        args.seed
    )
