# Hindi Named Entity Recognition

Fine-tuning multilingual BERT (`bert-base-multilingual-cased`) on the Hindi split of [WikiAnn](https://huggingface.co/datasets/unimelb-nlp/wikiann) (`hi`) to tag Person (`PER`), Organisation (`ORG`), and Location (`LOC`) spans in Devanagari text using IOB2 labels.

![Training loss and validation token accuracy across 10 epochs](docs/training-curves.png)

## Test-Split Results

Evaluated once on the WikiAnn Hindi **test** split using entity-level `seqeval` after 10 training epochs (3,130 steps):

| Entity Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Person (`PER`) | 0.918 | 0.954 | 0.935 | 1,481 |
| Location (`LOC`) | 0.915 | 0.889 | 0.902 | 1,195 |
| Organisation (`ORG`) | 0.878 | 0.905 | 0.891 | 986 |
| **Overall Entity** | **0.906** | **0.919** | **0.913** | **3,662** |

Token-level accuracy on the test split: **0.949** (`94.9%`).

## Training Configuration

| Parameter | Setting |
|---|---|
| Base Checkpoint | `bert-base-multilingual-cased` (`AutoModelForTokenClassification`) |
| Label Scheme | 7 IOB2 tags (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`) |
| Subword Alignment | Word tags propagated across WordPiece sub-tokens via `word_ids()`, masking special tokens with `-100` |
| Optimizer & Schedule | Hugging Face `Trainer` (`learning_rate=2e-5`, `batch_size=16`, `weight_decay=0.01`, `epochs=10`, final train loss `0.125`) |

## Inference Example

From Cell 18 (`get_entities`) on raw Devanagari input (`"राहुल गांधी ने दिल्ली में एक रैली को संबोधित किया।"`):

```text
राहुल : B-PER
गांधी : I-PER
दिल्ली : B-LOC
```

## Setup and Usage

Executed originally on a Kaggle GPU runtime (`hindi ner nlp project.ipynb`):

```bash
pip install torch datasets transformers tokenizers seqeval scikit-learn seaborn matplotlib "ipywidgets>=8,<9"
```

Note: Newer `datasets` releases removed `datasets.load_metric`. When running on a modern environment, install `evaluate` and replace `load_metric("seqeval")` with `evaluate.load("seqeval")`.
