#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit | grep -q .; then
    echo "Hosted workflow detected" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE)$'; then
    echo "Tracked runner artifact" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --release --locked
cargo build --locked --release --bins
clang -std=c11 -Wall -Wextra -Werror -O3 -ffp-contract=off benchmarks/reference.c -lm -o target/reference
UV_CACHE_DIR="$PWD/target/uv-cache" uv run --no-project --python 3.12 --with scipy==1.18.1 python benchmarks/check.py
