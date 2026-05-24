# Aibys2 Dataset Formats

Aibys2 uses different dataset formats for different stages.

## Text Pretraining

Raw text goes under:

```text
data/raw/english/
data/raw/indonesia/
data/raw/mixed/
```

Processed files:

```text
data/processed/train.txt
data/processed/valid.txt
```

Format:

```text
One clean document or paragraph per line.
Another clean paragraph here.
```

Build train/valid from raw `.txt` files:

```powershell
py -3.10 scripts/build_text_dataset.py --raw-dir data/raw --output-dir data/processed --valid-ratio 0.02
```

Then train tokenizer, tokenize, and train:

```powershell
py -3.10 tokenizer/train_tokenizer.py --input data/processed/train.txt --output tokenizer/aibys2.json --vocab-size 64000
py -3.10 scripts/tokenize_data.py --tokenizer tokenizer/aibys2.json --input data/processed/train.txt --output data/tokenized/train.bin
py -3.10 scripts/tokenize_data.py --tokenizer tokenizer/aibys2.json --input data/processed/valid.txt --output data/tokenized/valid.bin
py -3.10 scripts/train.py --config configs/train_mini.yaml
```

## Chat / Instruction SFT

Raw file:

```text
data/sft/chat.jsonl
```

JSONL format:

```json
{"messages":[{"role":"system","content":"You are Aibys2."},{"role":"user","content":"Explain OCR."},{"role":"assistant","content":"OCR extracts text from images or scanned documents."}]}
```

Supported roles:

```text
system
user
assistant
tool
```

Commands:

```powershell
py -3.10 scripts/prepare_sample_sft.py
py -3.10 scripts/build_sft_dataset.py --input data/sft/chat.jsonl --output data/processed/sft.txt
py -3.10 scripts/split_text_file.py --input data/processed/sft.txt --train-output data/processed/sft_train.txt --valid-output data/processed/sft_valid.txt --valid-ratio 0.2
py -3.10 scripts/tokenize_data.py --tokenizer tokenizer/aibys2.json --input data/processed/sft_train.txt --output data/tokenized/sft_train.bin
py -3.10 scripts/tokenize_data.py --tokenizer tokenizer/aibys2.json --input data/processed/sft_valid.txt --output data/tokenized/sft_valid.bin
py -3.10 scripts/train.py --config configs/train_sft_tiny.yaml --resume checkpoints/tiny/step_20.pt
```

## Tool Calling

Tool calling is SFT data with tool definitions and special tokens.

Tool definition:

```json
{
  "name": "calculate_total",
  "description": "Calculate invoice total.",
  "parameters": {
    "type": "object",
    "properties": {
      "items": {"type": "array"}
    },
    "required": ["items"]
  }
}
```

Tool-call JSONL example:

```json
{"tools":[{"name":"calculate_total","description":"Calculate invoice total.","parameters":{"type":"object","properties":{"items":{"type":"array"}},"required":["items"]}}],"messages":[{"role":"user","content":"Total this invoice."},{"role":"assistant","content":"<|tool_call|>\n{\"name\":\"calculate_total\",\"arguments\":{\"items\":[{\"price\":10000,\"qty\":2}]}}\n<|end_tool_call|>"},{"role":"tool","content":{"name":"calculate_total","result":20000}},{"role":"assistant","content":"The invoice total is Rp 20.000."}]}
```

Convert with:

```powershell
py -3.10 scripts/build_sft_dataset.py --input data/sft/tool_calls.jsonl --output data/processed/tool_sft.txt
```

Runtime utilities:

```text
tools/parser.py
tools/executor.py
tools/schema.py
```

## Image / Vision

Raw layout:

```text
data/vision/images/
data/vision/captions.jsonl
```

Caption format:

```json
{"image":"receipt_001.jpg","text":"A receipt showing two instant noodle items and a total price."}
{"image":"document_001.png","text":"A scanned Indonesian legal document with numbered clauses."}
```

Build manifest:

```powershell
py -3.10 scripts/build_vision_manifest.py --captions data/vision/captions.jsonl --image-root data/vision/images --output data/vision/manifest.jsonl
```

Current status:

- vision encoder module exists
- manifest builder exists
- full image training loop is not implemented yet

## Local App Usage

Apps should call the checkpoint runtime directly:

```python
from inference.runtime import Aibys2Runtime

runtime = Aibys2Runtime("checkpoints/tiny/step_20.pt", "tokenizer/aibys2.json")
print(runtime.generate("Aibys2 is", max_new_tokens=32))
```
