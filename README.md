# Hindi named entity recognition

A college project: fine-tuning multilingual BERT (`bert-base-multilingual-cased`) to tag people, organisations and places in Hindi text, using the Hindi part of [WikiAnn](https://huggingface.co/datasets/unimelb-nlp/wikiann).

## Result

Measured on the WikiAnn Hindi **test** split with `seqeval` (entity-level):

| Entity | Precision | Recall | F1 |
|---|---|---|---|
| Person (PER) | 0.92 | 0.95 | 0.94 |
| Organisation (ORG) | 0.88 | 0.90 | 0.89 |
| Location (LOC) | 0.91 | 0.89 | 0.90 |
| **Overall** | **0.91** | **0.92** | **0.91** |

Token accuracy: 0.95. Training used the train split for 10 epochs; the validation split was used for evaluation during training and the test split only once, at the end.

## How it works

1. Load WikiAnn Hindi with Hugging Face `datasets` (IOB2 tags: `PER`, `ORG`, `LOC`).
2. Tokenise with the mBERT tokenizer and carry each word's tag onto its sub-word tokens (special tokens are ignored in the loss).
3. Fine-tune `AutoModelForTokenClassification` with the `Trainer` API (learning rate 2e-5, batch size 16, weight decay 0.01).
4. Score predictions with `seqeval`.

## Run it

Open `hindi ner nlp project.ipynb` (it was run on Kaggle with a GPU). Dependencies:

```bash
pip install datasets transformers tokenizers seqeval "ipywidgets>=8,<9"
```

The notebook uses `datasets.load_metric`, which newer `datasets` releases removed; with a current install use `evaluate.load("seqeval")` instead.
