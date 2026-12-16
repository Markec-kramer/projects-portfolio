"""Sends the example requests in examples/ to a running API and prints the predictions.

Usage:  python test_api.py [base_url]     (default: http://127.0.0.1:8000)
Uses only the Python standard library.
"""
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
EXAMPLES = Path(__file__).parent / "examples"


def post(path, body):
    req = urllib.request.Request(
        BASE_URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())["prediction"]
    except urllib.error.HTTPError as e:
        return f"ERROR {e.code}: {e.read().decode()}"


print("1) Bike rentals (actual: 223)")
body = json.loads((EXAMPLES / "bike_rentals.json").read_text())
print("   prediction:", post("/predict/naloga4", body))

print("2) Shape classification")
for name, expected in [("circle", "Rock"), ("square", "Paper"), ("triangle", "Scissors")]:
    image = base64.b64encode((EXAMPLES / f"{name}.png").read_bytes()).decode()
    print(f"   {name}.png -> {post('/predict/naloga5', {'image_base64': image})} (expected: {expected})")

print("3) MBajk free bike stands (actual next value: 18)")
body = json.loads((EXAMPLES / "mbajk_stands.json").read_text())
print("   prediction:", post("/predict/naloga6", body))
