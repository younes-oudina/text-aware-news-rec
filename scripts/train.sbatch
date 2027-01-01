#!/bin/bash
# Entraînement puis test sur un GPU d'un cluster SLURM : sbatch scripts/train.sbatch <options de uv run train>
# À lancer depuis le dossier du projet ; le log du job va dans slurm-newsrec-<numéro du job>.out.
#
#   sbatch scripts/train.sbatch --config configs/fastformer_minilm_frozen.yaml   # 1re étape : MiniLM figé
#   sbatch scripts/train.sbatch --config configs/fastformer_minilm.yaml          # 2e étape : ses 2 dernières couches
#
# La 2e étape part des poids du dernier lancement de fastformer_minilm_frozen (init_from dans son YAML) :
# la lancer quand la 1re est finie, ou tout de suite en lui faisant attendre la fin de la 1re :
#
#   job=$(sbatch --parsable scripts/train.sbatch --config configs/fastformer_minilm_frozen.yaml)
#   sbatch --dependency=afterok:$job scripts/train.sbatch --config configs/fastformer_minilm.yaml
#
# Chaque job entraîne, évalue sur valid, puis sur le test à la fin (--test : test.csv dans son dossier
# de results/). Reprendre un job coupé : sbatch scripts/train.sbatch --resume results/<son dossier>
#
# Une seule fois avant, sur le nœud de connexion (il a internet ; les nœuds de calcul souvent pas) :
#
#   curl -LsSf https://astral.sh/uv/install.sh | sh    # uv, s'il n'est pas déjà installé
#   bash scripts/download_data.sh                       # MIND-small dans data/small/
#   bash scripts/train.sbatch --setup                   # .venv-gpu (PyTorch avec CUDA), MiniLM, BERT, RoBERTa et E5
#
# Les mêmes deux étapes avec BERT-base : configs/fastformer_bert_frozen.yaml, puis fastformer_bert.yaml ;
# avec RoBERTa-base, une seule étape : configs/fastformer_roberta.yaml (titre seul) ou
# configs/fastformer_roberta_multi_view.yaml (titre + catégorie + sous-catégorie) ; la nouvelle recette, avec E5,
# en une seule étape aussi : configs/fastformer_e5_multi_view.yaml (environ 2 h sur une Tesla P100).
# Texte + popularité récente, une fois fastformer_minilm_multi_view entraîné : configs/hybrid.yaml ;
# avec RoBERTa, une fois fastformer_roberta_multi_view entraîné : configs/hybrid_roberta.yaml, ou
# configs/hybrid_roberta_seen_today.yaml (avec, en plus, « déjà montré à cet utilisateur aujourd'hui »), ou
# configs/hybrid_roberta_similar_readers.yaml (avec, en plus encore, « lecteurs semblables ») ; les mêmes signaux avec
# E5, une fois fastformer_e5_multi_view entraîné : configs/hybrid_e5.yaml.
# Si .venv-gpu existe déjà, télécharger seulement les modèles de langue, sans toucher à l'environnement :
#
#   bash scripts/train.sbatch --download
#
# --setup installe PyTorch 2.16, fait pour CUDA 13 : il faut un pilote NVIDIA 580 ou plus sur les nœuds GPU
# (nvidia-smi l'affiche). Avec un pilote plus ancien : bash scripts/train.sbatch --setup cu126
# (PyTorch 2.14.1, fait pour CUDA 12.6, pilote 525 ou plus).
#
# Les réglages du job, à adapter au cluster : pour la partition GPU ou le compte, enlever un des deux #.
#SBATCH --job-name=newsrec
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=mon-compte

set -euo pipefail

# le dossier du projet : celui d'où on a lancé sbatch (ou, avec bash, celui au-dessus de scripts/)
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
if [ ! -f pyproject.toml ]; then
    echo "à lancer depuis le dossier du projet : cd text-aware-news-rec, puis sbatch scripts/train.sbatch …" >&2
    exit 1
fi

# les modèles de langue dans le cache de Hugging Face : les jobs n'auront pas besoin d'internet
download_models() {
    .venv-gpu/bin/python -c "
from transformers import AutoModel, AutoTokenizer
from newsrec.models import BERT_NAME, E5_NAME, MINILM_NAME, ROBERTA_NAME
for name in [MINILM_NAME, BERT_NAME, ROBERTA_NAME, E5_NAME]:
    AutoTokenizer.from_pretrained(name)
    AutoModel.from_pretrained(name)
    print('téléchargé :', name)"
}

# --setup : l'environnement du cluster, une seule fois, sur le nœud de connexion
if [ "${1:-}" = "--setup" ]; then
    uv venv --clear --python 3.12 .venv-gpu
    if [ "${2:-}" = "cu126" ]; then
        # PyTorch 2.14.1 pour CUDA 12.6, gardé à la place du torch>=2.16 de pyproject.toml (--overrides)
        uv pip install --python .venv-gpu/bin/python "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
        echo "torch==2.14.1" > .venv-gpu/torch-override.txt
        uv pip install --python .venv-gpu/bin/python --no-sources --overrides .venv-gpu/torch-override.txt -e .
    else
        # --no-sources : PyTorch de PyPI, avec CUDA (uv sync installe la version CPU, voir pyproject.toml)
        uv pip install --python .venv-gpu/bin/python --no-sources -e .
    fi
    .venv-gpu/bin/python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda)"
    download_models
    exit 0
fi

if [ ! -x .venv-gpu/bin/python ]; then
    echo "pas d'environnement .venv-gpu : d'abord bash scripts/train.sbatch --setup, sur le nœud de connexion" >&2
    exit 1
fi

# --download : seulement les modèles de langue, dans l'environnement qui existe déjà
if [ "${1:-}" = "--download" ]; then
    download_models
    exit 0
fi

export HF_HUB_OFFLINE=1   # les modèles sont déjà dans le cache (--setup ou --download)
echo "job ${SLURM_JOB_ID:-local} sur $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi introuvable"

# PyTorch voit-il le GPU ? Sinon, le plus souvent : un pilote trop ancien pour sa version de CUDA
if ! .venv-gpu/bin/python -c "import sys, torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "PyTorch ne voit pas de GPU : vérifier --gres=gpu:1 et la partition ; si le pilote (ci-dessus) est" >&2
    echo "plus ancien que 580, refaire l'environnement : bash scripts/train.sbatch --setup cu126" >&2
    exit 1
fi

# entraînement, valid, puis test ; --device cuda : une erreur plutôt qu'un entraînement de 30 h sur CPU
.venv-gpu/bin/python -m newsrec.train --device cuda --test "$@"
echo "fini : $(date)"
