## Neural Shield: Transformer Text Classification Pipeline

Build a text classifier in minutes: point the config at your CSV, pick a pretrained model (English or multilingual), and run one command. No ML expertise required—sensible defaults are provided, and every option is explained below.

Who is this for?
- Beginners and students who want a simple, reliable pipeline
- Practitioners who need a quick baseline
- Researchers evaluating models across languages

### Overview
This repository provides a configuration-driven training and evaluation pipeline for transformer-based text classification using Hugging Face Transformers and Datasets. It is model-agnostic: you can plug in any compatible pretrained checkpoint (e.g., RoBERTa, XLM-R, BERT) by changing a single setting in the YAML config.

- **Language support**: The code works with any language that your chosen pretrained model supports. To train across many languages, use a multilingual model like `xlm-roberta-base`. For English-only data, a RoBERTa model is a good default.
- **Data format**: CSV files with at least two columns: `text` and `label` (names configurable).
- **Outputs**: Saved model, tokenizer, metrics (`val/test_metrics.json`), reports, and a label map.

### Quickstart
1) Install Python packages

```powershell
# From the project root (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r roberta_pipeline\requirements.txt
```

2) Use or replace the included sample at `data/train.csv` (two columns: `text`, `label`).

3) (Optional) Update `roberta_pipeline\configs\config.yaml` to point at your data/model.

4) Run training

```powershell
python roberta_pipeline\main.py --config roberta_pipeline\configs\config.yaml
```

That’s it—your model, metrics, and reports will be written to `outputs/...`.

### Requirements
- Python 3.9+
- A GPU with CUDA is recommended for speed (CPU works but is slower)

### Data
Provide CSV files for training (and optionally validation/test). Defaults assume UTF-8 encoding and comma-separated CSVs.

- Configure paths in `roberta_pipeline\configs\config.yaml` under `data.train_csv`, `data.val_csv`, `data.test_csv`.
- If `val_csv` is not provided, a validation split is created from train.
- If `test_csv` is not provided, an optional test split is created from train if `data.test_split > 0`.

Minimal CSV example (header required):

```csv
text,label
"This is legitimate",legit
"Click this urgent link to verify your account",phish
"これはテストです",legit
"مرحبا، اربح جائزة الآن",phish
```

You can customize:
- `data.text_col` and `data.label_col` if your columns have different names.
- `data.sep` and `data.encoding` for different CSV formats.

Labels are inferred from your training data and mapped to integers automatically. The mapping is saved to `outputs/.../label_map.json`.

### Configure the model and training
Edit `roberta_pipeline\configs\config.yaml`. Key options:

```yaml
model:
  # English-focused example (default in this repo)
  pretrained_model_name: "roberta-base"
  max_seq_length: 256
  num_labels: null  # inferred from data if null

training:
  output_dir: "outputs/roberta-phish"
  epochs: 3
  train_batch_size: 16
  eval_batch_size: 32
  learning_rate: 2.0e-5
  fp16: true  # set false if no GPU/AMP
  early_stopping_patience: 2
  metric_for_best_model: "f1"

evaluation:
  average: "weighted"  # for multi-class imbalance

class_weights:
  enabled: false  # set true to apply class-weighted loss

push_to_hub:
  enabled: false
  repo_id: ""
  private: true
  token_env_var: "HUGGINGFACE_TOKEN"
```

#### Multilingual usage
To train on multiple languages or non-English data, set a multilingual checkpoint, e.g.:

```yaml
model:
  pretrained_model_name: "xlm-roberta-base"
```

The rest of the pipeline remains the same. Ensure your dataset contains the target language(s) you want the model to learn.

### Configuration reference: `roberta_pipeline/configs/config.yaml`

- **data**:
  - **train_csv**: Path to the training CSV file.
  - **val_csv**: Optional path to a separate validation CSV. If null, a split is created from train.
  - **test_csv**: Optional path to a separate test CSV. If null, an optional split is created from train if `test_split > 0`.
  - **text_col**: Name of the column containing raw text.
  - **label_col**: Name of the column containing class labels (strings or integers).
  - **sep**: CSV delimiter (e.g., "," or "\t").
  - **encoding**: CSV file encoding (e.g., "utf-8", "cp1252").
  - **validation_split**: Fraction of train used for validation if `val_csv` is null (0.0–1.0).
  - **test_split**: Fraction of train used for test if `test_csv` is null (0.0–1.0).
  - **stratify**: Whether to stratify splits by label to keep class distribution.
  - **shuffle**: Whether to shuffle before splitting.
  - **dropna**: Drop rows with missing `text_col` or `label_col`.

- **model**:
  - **pretrained_model_name**: Hugging Face model repo or local path (e.g., `xlm-roberta-base`, `roberta-base`).
  - **max_seq_length**: Maximum tokenized sequence length; longer texts are truncated.
  - **num_labels**: Number of classes; if null, inferred from training labels.

- **training**:
  - **output_dir**: Directory to save model artifacts and metrics.
  - **seed**: Random seed for reproducibility.
  - **epochs**: Number of training epochs.
  - **train_batch_size**: Per-device batch size for training.
  - **eval_batch_size**: Per-device batch size for evaluation.
  - **learning_rate**: Initial learning rate for AdamW.
  - **weight_decay**: L2 weight decay.
  - **warmup_ratio**: Fraction of total steps used for LR warmup.
  - **logging_steps**: Interval (in steps) for logging during training.
  - **gradient_accumulation_steps**: Number of steps to accumulate gradients before an optimizer step.
  - **fp16**: Enable mixed-precision training (set false if CPU-only or issues on GPU).
  - **lr_scheduler_type**: Scheduler type (e.g., `linear`, `cosine`).
  - **early_stopping_patience**: Stop after N evaluations without improvement (set >=0 to enable).
  - **metric_for_best_model**: Metric name used to select the best checkpoint (e.g., `f1`).

- **evaluation**:
  - **average**: Averaging scheme for precision/recall/F1 (`micro`, `macro`, `weighted`).

- **class_weights**:
  - **enabled**: If true, compute inverse-frequency class weights for cross-entropy loss.

- **push_to_hub**:
  - **enabled**: If true, log in and push the final model to the Hugging Face Hub.
  - **repo_id**: Target repo name (`<org-or-user>/<repo>`).
  - **private**: Create/update a private repo if true.
  - **token_env_var**: Environment variable name that holds your HF token.

### Run training
From the project root:

```powershell
# Activate the virtual environment if not already active
.\.venv\Scripts\Activate.ps1

# Run with the default config
python roberta_pipeline\main.py --config roberta_pipeline\configs\config.yaml
```

### Outputs
Artifacts are written to `training.output_dir` (default `outputs/roberta-phish`):
- `pytorch_model.bin`, `config.json`, `tokenizer.*`: the fine-tuned model and tokenizer
- `val_metrics.json`, `test_metrics.json` (if test set provided)
- `val_classification_report.txt`, `test_classification_report.txt`
- `label_map.json` (string label ↔ id mapping)
- `summary.json` (key metrics summary)

### Pushing to Hugging Face Hub (optional)
1. Set in config:
   - `push_to_hub.enabled: true`
   - `push_to_hub.repo_id: "your-username/your-repo"`
2. Add your token to an environment variable (Windows PowerShell):

```powershell
$env:HUGGINGFACE_TOKEN = "hf_..."
```

The pipeline will log in and push the best model at the end of training.

### Tips and troubleshooting
- If you do not have a GPU, set `training.fp16: false` to avoid AMP-related issues.
- Very long texts are truncated to `model.max_seq_length`. Consider increasing it if needed (with memory trade-offs).
- Imbalanced classes: set `class_weights.enabled: true`.
- Non-UTF-8 CSVs: adjust `data.encoding` (e.g., "cp1252").
- Custom delimiters: set `data.sep` (e.g., "\t" for TSV).
- Transformers version compatibility: the pipeline adapts arguments for older `transformers` versions automatically. For best results, install the versions in `roberta_pipeline/requirements.txt`.
- Tokenizer deprecation warning: `Trainer.__init__` may warn that `tokenizer` is deprecated; this is safe to ignore for now.

### Does this work for every language?
- The code itself is language-agnostic. Actual language coverage depends on the pretrained model and your data.
- For broad multilingual coverage, use a multilingual checkpoint like `xlm-roberta-base` and provide training data for your target languages.
- For a single language, prefer a strong monolingual checkpoint in that language (e.g., RoBERTa for English).
