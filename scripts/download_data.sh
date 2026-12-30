#!/usr/bin/env bash
# Télécharge MIND depuis le miroir Hugging Face :
#   bash scripts/download_data.sh          MIND-small (train + dev) dans data/small/   (par défaut)
#   bash scripts/download_data.sh large    MIND-large (train + dev + test officiel) dans data/large/
set -euo pipefail

BASE=https://huggingface.co/datasets/Recommenders/MIND/resolve/main
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIZE="${1:-small}"

case "$SIZE" in
  small) DATA_DIR="$ROOT/data/small"; NAME=MINDsmall; SPLITS="train dev" ;;
  large) DATA_DIR="$ROOT/data/large"; NAME=MINDlarge; SPLITS="train dev test" ;;   # 1,2 Go de zips
  *) echo "usage : bash scripts/download_data.sh [small|large]" >&2; exit 1 ;;
esac
mkdir -p "$DATA_DIR"

for split in $SPLITS; do
  if [ -f "$DATA_DIR/$split/behaviors.tsv" ]; then
    echo "$split déjà présent, ignoré"
    continue
  fi
  zip="$DATA_DIR/${NAME}_$split.zip"
  # coupure réseau (ex. « HTTP/2 stream was not closed cleanly ») : jusqu'à 5 nouveaux essais, en HTTP/1.1
  curl -fL --http1.1 --retry 5 --retry-delay 3 --retry-all-errors -o "$zip" "$BASE/${NAME}_$split.zip"
  python3 -m zipfile -e "$zip" "$DATA_DIR/$split/"
  rm "$zip"
done
