"""
Load generator — sends continuous traffic to the inference API.
Usage:  python load_test.py [--host http://localhost:8000] [--rps 5]
"""
import argparse
import time
import random
import requests
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="http://localhost:8000")
parser.add_argument("--rps", type=float, default=3)
args = parser.parse_args()

INTERVAL = 1.0 / args.rps
ok = err = 0

print(f"🚀  Targeting {args.host}/predict at {args.rps} RPS  (Ctrl+C to stop)")

while True:
    features = np.random.randn(10).tolist()
    # Occasionally send borderline/edge features to trigger confidence variation
    if random.random() < 0.15:
        features = [random.uniform(-4, 4) for _ in range(10)]

    try:
        r = requests.post(f"{args.host}/predict", json={"features": features}, timeout=5)
        r.raise_for_status()
        d = r.json()
        ok += 1
        flag = "⚠️ " if d["anomaly_flag"] else "  "
        print(
            f"{flag}pred={d['prediction']}  conf={d['confidence']:.3f}"
            f"  lat={d['latency_ms']:.1f}ms  ok={ok}  err={err}"
        )
    except Exception as e:
        err += 1
        print(f"  ❌ {e}  ok={ok}  err={err}")

    time.sleep(INTERVAL)
