#!/usr/bin/env bash
# setup_and_generate.sh — Generate all assets, demo outputs, and verify tests.
# Run from the project root:  bash scripts/setup_and_generate.sh

set -e
cd "$(dirname "$0")/.."
echo "=== Autonomous ML Research Loop — Setup & Generate ==="

echo ""
echo "--- Step 1: Generate infographics (4 dark-theme PNGs) ---"
python3 scripts/generate_infographics.py

echo ""
echo "--- Step 2: Run demo (generates outputs/) ---"
python3 demo.py

echo ""
echo "--- Step 3: Run test suite ---"
python3 -m pytest tests/ -v

echo ""
echo "=== Done! ==="
echo "assets/ : $(ls assets/*.png 2>/dev/null | wc -l) PNG files"
echo "outputs/: $(ls outputs/ | wc -l) files"
