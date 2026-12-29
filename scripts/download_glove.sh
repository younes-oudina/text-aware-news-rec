#!/usr/bin/env bash
# Télécharge les vecteurs GloVe 6B (Pennington et al., 2014) en 300 dimensions dans data/glove/,
# pour configs/fastformer.yaml. Depuis le miroir Hugging Face du site de Stanford.
set -euo pipefail

URL=https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
GLOVE_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/glove"
FILE=glove.6B.300d.txt
mkdir -p "$GLOVE_DIR"

if [ -f "$GLOVE_DIR/$FILE" ]; then
  echo "$FILE déjà présent, ignoré"
  exit 0
fi

zip="$GLOVE_DIR/glove.6B.zip"
# 822 Mo : les vecteurs en 50, 100, 200 et 300 dimensions ; coupure réseau : jusqu'à 5 nouveaux essais
curl -fL --http1.1 --retry 5 --retry-delay 3 --retry-all-errors -o "$zip" "$URL"
python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract('$FILE', sys.argv[2])" "$zip" "$GLOVE_DIR"
rm "$zip"
echo "écrit : $GLOVE_DIR/$FILE"
