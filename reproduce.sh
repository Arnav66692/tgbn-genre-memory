#!/bin/sh
# Set PYTHON to select a specific interpreter. Resolve files from this checkout.
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TQDM_DISABLE=1
py=${PYTHON:-python3}
mode=${1:-validation}
root=${2:-data}
case "$mode" in
    validation|final) ;;
    *) echo "usage: sh reproduce.sh [validation|final] [data-directory]" >&2; exit 2 ;;
esac
"$py" -m unittest -v test_protocol
sh fetch.sh "$mode" "$root"
if [ "$mode" = final ]; then
    "$py" genre_data.py "$root" --include-test
    "$py" evaluate.py "$root/full.npz" "$root/results.json" --include-test
else
    "$py" genre_data.py "$root"
    "$py" baseline.py "$root/val.npz"
    "$py" evaluate.py "$root/val.npz" "$root/validation.json"
fi
