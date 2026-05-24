# Aibys2 Training Pipeline

This repo is designed to stop at runnable scripts, not a full pretrained release.

## Data Layout

Put raw text corpora here:

```text
data/
  raw/
    english/
      openwebtext_sample.txt
      code_sample.txt
    indonesia/
      wiki_id.txt
      legal_docs.txt
      medical_docs.txt
    mixed/
      aibys_apps.txt
  processed/
    train.txt
    valid.txt
  tokenized/
    train.bin
    valid.bin
  vision/
    images/
    captions.jsonl
  tool/
    tool_calls.jsonl
```

Default text strategy:

- English-first for broad language, reasoning, code, and science.
- Indonesian data as ecosystem/domain strength: local documents, workflows, legal, medical, invoices, OCR, government/business text, and bilingual instruction examples.
- Keep raw sources separated so the data mix can be audited.

## Minimal Flow

```powershell
python scripts/prepare_sample_data.py
python tokenizer/train_tokenizer.py --input data/processed/train.txt --output tokenizer/aibys2.json --vocab-size 8000
python scripts/tokenize_data.py --tokenizer tokenizer/aibys2.json --input data/processed/train.txt --output data/tokenized/train.bin
python scripts/tokenize_data.py --tokenizer tokenizer/aibys2.json --input data/processed/valid.txt --output data/tokenized/valid.bin
python scripts/train.py --config configs/train_tiny.yaml
```

The tiny config is for sanity checks. It is intentionally small enough for CPU/GPU smoke training.

## Real Run Configs

Training knobs live in:

```text
configs/train_tiny.yaml
configs/train_mini.yaml
```

Important keys:

| Key | Meaning |
|---|---|
| `model_config` | Which model architecture YAML to load |
| `train_bin` | Tokenized training file |
| `valid_bin` | Tokenized validation file |
| `batch_size` | Per-step batch size |
| `seq_len` | Training context length |
| `max_steps` | Total optimizer steps |
| `learning_rate` | AdamW learning rate |
| `warmup_steps` | Linear warmup steps before cosine decay |
| `eval_every` | Run validation every N steps |
| `save_every` | Save checkpoint every N steps |
| `output_dir` | Checkpoint directory |

Suggested staged plan:

| Stage | Config | Purpose | Steps |
|---|---|---|---|
| Smoke | `train_tiny.yaml` | prove the loop works | 10-100 |
| Dev | custom tiny/mini | check data/tokenizer bugs | 1k-5k |
| Mini | `train_mini.yaml` | serious architecture run | 50k+ |
| Base | `base.yaml` + larger train config | production-scale attempt | dataset dependent |

## What Not To Mix Up

Tokenizer training is not model training. The tokenizer learns text segmentation from `data/processed/train.txt`.

Model training uses token IDs from `data/tokenized/*.bin`.

Vision and tool-calling data are separate stages. Do text pretraining first, then add:

- vision caption/OCR pairs from `data/vision/captions.jsonl`
- tool call conversations from `data/tool/tool_calls.jsonl`

