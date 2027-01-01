# text-aware-news-rec
Text-aware news recommendation for articles with few or no clicks, on MIND-small.

**Data**: MIND ([official website](https://msnews.github.io/)). Wu et al. (2020), [*MIND: A Large-scale Dataset for News Recommendation*](https://aclanthology.org/2020.acl-main.331/), ACL.

## Structure

```
text-aware-news-rec/
├── configs/        # one YAML per model
├── data/           # small/: MIND-small, large/: MIND-large (optional), glove/
├── scripts/        # downloads: MIND, GloVe; train.sbatch: training on a SLURM cluster
├── src/newsrec/    # preprocessing, models, training, evaluation, metrics
├── tests/
├── notebooks/      # EDA, analysis of the results
├── results/        # tables and figures
└── report/         # LaTeX report
```

## Installation

Requirement: [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/younes-oudina/text-aware-news-rec.git && cd text-aware-news-rec
uv sync                         # creates .venv and installs the dependencies
bash scripts/download_data.sh   # downloads MIND-small into data/small/
bash scripts/download_data.sh large   # optional: MIND-large (the whole MIND) into data/large/
bash scripts/download_glove.sh  # GloVe word vectors into data/glove/ (for the Fastformer)
uv run prepare-data             # preprocessing: train / valid / test + summary
```

## Preprocessing

Preprocessing happens in memory, at load time: the files in `data/` are never modified and no intermediate file is written. The command above runs this preprocessing and prints a summary of the three sets; the models call the same function (`load_mind`) at the start of their training.

| Set | Source | Period | Role |
|---|---|---|---|
| train | `data/small/train/` | Nov 9 – 13, 2019 | training |
| valid | `data/small/train/` | Nov 14, 2019 | monitoring during training |
| test | `data/small/dev/` | Nov 15, 2019 | final evaluation, only once |

Settings (`DataConfig` in `src/newsrec/data/mind.py`, or command options):

| Option | Default | Effect |
|---|---|---|
| `--max-history` | `50` | most recent clicks kept in the history (`none` = all) |
| `--valid-day` | `14` | day of November taken from `data/small/train/` for validation (`none` = no validation) |
| `--drop-empty-history` | off | removes impressions with an empty history from the train set |
| `--sample-frac` | `1.0` | fraction of the impressions kept, for quick tests |
| `--seed` | `0` | seed of the subsampling |

```bash
uv run prepare-data --max-history 100 --sample-frac 0.1
```

## Training

`uv run train` loads the data, trains the model (`fit`, in `src/newsrec/train.py`) keeping the best epoch on valid, then prints the metrics on valid ([AUC, MRR, nDCG explained](src/newsrec/metrics.md)), overall and by popularity group of the articles. A progress bar for each epoch shows the loss and the valid AUC.

```bash
uv run train --model subcategory --epochs 3 --lr 1e-2   # subcategory model
uv run train --model popularity                         # baseline: nothing to train
uv run train --sample-frac 0.1 --epochs 1               # quick test on 10% of the data
uv run train --config configs/subcategory.yaml          # settings read from a file
uv run train --config configs/fastformer.yaml           # Fastformer with GloVe
uv run train --config configs/fastformer_minilm_frozen.yaml   # Fastformer with MiniLM-L12 (a small BERT), frozen, for the titles
uv run train --config configs/fastformer_minilm.yaml    # then its last 2 layers tuned, from the frozen run's weights (GPU advised)
uv run train --config configs/fastformer_minilm_multi_view_frozen.yaml   # MiniLM + category + subcategory (no abstract), frozen,
uv run train --config configs/fastformer_minilm_multi_view.yaml   # then its last 2 layers tuned
uv run train --config configs/fastformer_bert_frozen.yaml   # the same two steps with BERT-base: frozen,
uv run train --config configs/fastformer_bert.yaml      # then its last 2 layers tuned (GPU needed)
uv run train --config configs/fastformer_roberta.yaml   # RoBERTa-base (pre-trained on news too), last 2 layers tuned in one step (GPU needed)
uv run train --config configs/fastformer_roberta_multi_view.yaml   # RoBERTa-base + category + subcategory (no abstract), in one step too
uv run train --config configs/fastformer_roberta_frozen.yaml   # RoBERTa-base frozen (optional)
uv run train --config configs/fastformer_e5_multi_view.yaml   # new recipe: E5-base, same views (about 2 hours on a P100)
uv run train --config configs/hybrid.yaml               # the trained fastformer_minilm_multi_view + recent popularity (about 10 minutes on the CPU)
uv run train --config configs/hybrid_roberta.yaml       # the same with the trained fastformer_roberta_multi_view (GPU advised)
uv run train --config configs/hybrid_roberta_seen_today.yaml   # + "already shown to this user today"
uv run train --config configs/hybrid_roberta_similar_readers.yaml   # + "similar readers clicked it today"
uv run train --config configs/hybrid_e5.yaml            # the same signals with the trained fastformer_e5_multi_view
uv run train --device cpu                               # force the CPU (default: auto = GPU if there is one)
uv run train --help                                     # all options
```

**GPU**: `uv sync` installs the CPU version of PyTorch (`[tool.uv.sources]` in `pyproject.toml`). On a machine with an NVIDIA GPU, remove the `torch = …` line of `[tool.uv.sources]`, then run `uv sync` again: PyPI's PyTorch for Linux includes CUDA, and `--device auto` then uses the GPU.

**Settings**: one YAML file per model in `configs/` (`popularity.yaml`, `subcategory.yaml`, `fastformer.yaml`, `fastformer_multi_view.yaml`, `fastformer_minilm_frozen.yaml`, `fastformer_minilm.yaml`, `fastformer_minilm_multi_view_frozen.yaml`, `fastformer_minilm_multi_view.yaml`, `fastformer_bert_frozen.yaml`, `fastformer_bert.yaml`, `fastformer_roberta_frozen.yaml`, `fastformer_roberta.yaml`, `fastformer_roberta_multi_view.yaml`, `fastformer_e5_multi_view.yaml`, `hybrid.yaml`, `hybrid_roberta.yaml`, `hybrid_roberta_seen_today.yaml`, `hybrid_roberta_similar_readers.yaml`, `hybrid_e5.yaml`); a typed option overrides the file, e.g. `--config configs/subcategory.yaml --epochs 1`.

**Early stopping**: `--patience 2` (also `patience:` in the YAML files) stops after 2 epochs in a row without a better valid AUC; the best epoch is kept. With `--lr-decay`, the learning rates go down linearly to 0 instead, and the last epoch is kept (no patience).

**Starting from a run**: `--init-from <run folder or model>` starts from the weights of a run (for a model: its last finished run), e.g. `init_from: fastformer_minilm_frozen` in `fastformer_minilm.yaml`; `--bert-lr 2e-5` gives BERT its own learning rate, the rest keeps `--lr`.

**SLURM cluster**: `scripts/train.sbatch` trains on a GPU, then evaluates on the test set (`--test`). Once, on the login node: `bash scripts/train.sbatch --setup` (a `.venv-gpu` with the CUDA build of PyTorch, MiniLM, BERT-base, RoBERTa-base and E5-base; `--download` fetches only the language models, into an existing `.venv-gpu`). Then, from the project folder: `sbatch scripts/train.sbatch --config configs/fastformer_minilm_frozen.yaml`, and once it has finished, `sbatch scripts/train.sbatch --config configs/fastformer_minilm.yaml` (same with `fastformer_bert_frozen.yaml`, then `fastformer_bert.yaml`; `fastformer_roberta.yaml`, `fastformer_roberta_multi_view.yaml` and `fastformer_e5_multi_view.yaml` each run on their own, in one step). The job's log goes to `slurm-newsrec-<job id>.out`.

`--test` also evaluates on the test set: do it only once, at the end, with the settings chosen on valid.

Each run is saved in its own folder (`--no-save` to save nothing):

```
results/subcategory_20261225-145519/
├── config.json    # the settings of the run
├── history.csv    # one row per epoch: loss + metrics on valid
├── valid.csv      # metrics on valid, overall and by popularity group (test.csv with --test)
└── model.pt       # weights of the best epoch, or the last one with --lr-decay (ignored by git)
```

If training is interrupted (Ctrl+C, crash, sleep mode), it resumes at the start of the interrupted epoch, with the settings saved in `config.json`: a checkpoint (`checkpoint.pt`) is written after each epoch, then deleted at the end.

```bash
uv run train --resume results/subcategory_20261225-145519
```

To reload a trained model:

```python
from newsrec.train import load_model
model = load_model("results/subcategory_20261225-145519", data, news_index)
```

To evaluate a trained model on the test set without training it again (`test.csv` is written in its folder):

```bash
uv run test fastformer                    # the last run of fastformer in results/
uv run test fastformer_20261229-220249    # this run
```

**MIND-large** (optional; MIND-small stays the default): after `bash scripts/download_data.sh large`, `--mind large` trains on the whole MIND, with the same split (train Nov 9 – 13, valid Nov 14, test Nov 15). Its official test (Nov 16 – 22) has no labels: only the [official leaderboard](https://www.codabench.org/competitions/13967/) scores it, from the `prediction.zip` written by `uv run predict`. It needs much more memory (estimated: more than 15 GB of RAM), so Kaggle rather than a laptop.

```bash
uv run train --config configs/fastformer.yaml --mind large   # training on MIND-large
uv run test fastformer                                       # test (Nov 15), on the MIND of its config.json
uv run predict fastformer                                    # prediction.zip in its folder, for Codabench
```

**Notebook**: `notebooks/03_training.ipynb` runs the same loop step by step, compares the models on valid (then once on test, at the end) and saves each one in `results/` (`LOAD` reloads saved models to evaluate them without training, and its last cell tests one precise folder of `results/`, like `uv run test`); it also runs on Google Colab or Kaggle (links in its first cell), where the runs go to Google Drive or to the notebook's output (`/kaggle/working/results`).

**Models**: the code is in `src/newsrec/models/` (one file per model); trained models are in `results/<model>_<date>/model.pt`. To add one: write it in `src/newsrec/models/<name>.py`, export it in `models/__init__.py`, add it to `MODELS` and `build_model` in `train.py`, and write its settings in `configs/<name>.yaml`. It then shows up in notebook 03 and is checked by the tests common to all models (`tests/test_train.py`).

**Fastformer** (Wu et al., 2021, [arXiv:2108.09084](https://arxiv.org/abs/2108.09084)): each title is encoded by GloVe + a Fastformer, or by a BERT-type model with `title_encoder: bert` (the model `fastformer_minilm`: MiniLM-L12, set by `bert_name`; `fastformer_bert`: BERT-base; `fastformer_roberta`: RoBERTa-base; with `bert_cache: true`, the output of its frozen layers is computed once for all articles); the user by a Fastformer over the clicked titles; score = dot product (`src/newsrec/models/fastformer.py`). With `multi_view: true`, the title, the abstract (`use_abstract`), the category (`use_category`) and the subcategory (`use_subcategory`) each have their own encoder, fused by attention (`fastformer_multi_view`: title + abstract + category with GloVe; `fastformer_minilm_multi_view`: title + category + subcategory with MiniLM; `fastformer_roberta_multi_view`: the same with RoBERTa-base), as in NAML (Wu et al., 2019, [arXiv:1907.05576](https://arxiv.org/abs/1907.05576)).

**New recipe for the text** (`fastformer_e5_multi_view`): E5-base (Wang et al., 2022, [arXiv:2212.03533](https://arxiv.org/abs/2212.03533)) instead of RoBERTa-base; the recent popularity added to the score during training only (`--with-popularity`), so that the text learns what popularity does not explain; `candidate_attention: true`, where each candidate also picks the clicks that look like it, as in DIN (Zhou et al., 2018, [arXiv:1706.06978](https://arxiv.org/abs/1706.06978)); and `--lr-decay`. Its results use the text alone.

**Hybrid**: score = a × text + g × (b × popularity + c), with a trained text model (`init_from`), frozen, and the recent click rate of the article over all users (`src/newsrec/data/popularity.py`; clicks known 30 minutes late, none from the future). The gate g = displays / (displays + 100) is 0 for a brand-new article, judged on its text alone. The weights are learned on valid, because the text model has already seen the clicks of the train set. It uses the clicks of the current day, which the text models do not: report both scores. Idea from PP-Rec (Qi et al., 2021, [arXiv:2106.01300](https://arxiv.org/abs/2106.01300)). With `use_seen_today: true`, it adds d × log(1 + seen), where seen counts how many times the article was already shown to this user earlier the same day: a title already seen is clicked less (Ma et al., 2016, [doi:10.1145/2872427.2874813](https://doi.org/10.1145/2872427.2874813)). The last 30 minutes are ignored on purpose: in MIND, an article shown twice to a user within 30 minutes is almost never marked as clicked, so they would leak the answer. With `use_similar_readers: true`, an article goes up when the readers who clicked it earlier the same day look like this user more than those who were shown it (`src/newsrec/data/similar_readers.py`), close to RALM (Liu et al., 2019, [arXiv:1906.05022](https://arxiv.org/abs/1906.05022)).

## Usage

```bash
uv run python <script>.py    # run inside the environment
uv run pytest                # run the tests
uv add <package>             # add a dependency
```

## Contributors

- Younes Oudina, M2 Data Science, École Polytechnique (IP Paris)
- Obeye ESSAADANI, M2 Data Science, École Polytechnique (IP Paris)
