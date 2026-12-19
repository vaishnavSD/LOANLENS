from pathlib import Path
import requests

BASE = "https://cdacmum.github.io/Saarthi360/datasets/hackml/loanlens"
FILES = ["train.csv", "test.csv", "sample_submission.csv"]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

for name in FILES:
    path = OUT / name
    if path.exists() and path.stat().st_size:
        print(f"Already present: {path}")
        continue
    url = f"{BASE}/{name}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    print(f"Downloaded {name}: {len(response.content):,} bytes")
