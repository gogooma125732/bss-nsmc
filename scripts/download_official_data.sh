#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/data"
COMMIT=cc0670e872d4ac27bfe36c87456783004b39ef6c
BASE="https://raw.githubusercontent.com/e9t/nsmc/$COMMIT"
curl -fL --retry 3 "$BASE/ratings_train.txt" -o "$ROOT/data/ratings_train.txt"
curl -fL --retry 3 "$BASE/ratings_test.txt" -o "$ROOT/data/ratings_test.txt"
python3 - "$ROOT/data" <<'PY'
import hashlib
import sys
from pathlib import Path
folder = Path(sys.argv[1])
expected = {
    "ratings_train.txt": "e03b7d14e9e41be8d464a28057cd25d7396c53e67aa7fd5f7e552c59b0ee2940",
    "ratings_test.txt": "8ac9f64052f11dbf6ae0acb5e038f03d90a76f0eda7820cfb3a92d02edfcebda",
}
for name, sha in expected.items():
    actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if actual != sha:
        raise SystemExit(f"SHA-256 mismatch: {name}: {actual}")
    print(f"Verified {name}: {actual}")
PY
