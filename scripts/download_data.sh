#!/usr/bin/env bash
# Télécharge MIND-small (train + dev) dans data/ depuis le miroir Hugging Face.
set -euo pipefail

BASE=https://huggingface.co/datasets/Recommenders/MIND/resolve/main
DATA_DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DATA_DIR"

for split in train dev; do
  if [ -f "$DATA_DIR/$split/behaviors.tsv" ]; then
    echo "$split déjà présent, ignoré"
    continue
  fi
  zip="$DATA_DIR/MINDsmall_$split.zip"
  # coupure réseau (ex. « HTTP/2 stream was not closed cleanly ») : jusqu'à 5 nouveaux essais, en HTTP/1.1
  curl -fL --http1.1 --retry 5 --retry-delay 3 --retry-all-errors -o "$zip" "$BASE/MINDsmall_$split.zip"
  python3 -m zipfile -e "$zip" "$DATA_DIR/$split/"
  rm "$zip"
done
