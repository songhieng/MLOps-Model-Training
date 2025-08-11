import os
import yaml
from copy import deepcopy

_DEFAULTS = {
    "data": {
        "train_csv": None,
        "val_csv": None,
        "test_csv": None,
        "text_col": "text",
        "label_col": "label",
        "sep": ",",
        "encoding": "utf-8",
        "validation_split": 0.1,
        "test_split": 0.1,
        "stratify": True,
        "shuffle": True,
        "dropna": True,
    },
    "model": {
        "pretrained_model_name": "songhieng/roberta-phishing-content-detector-6.0",
        "max_seq_length": 256,
        "num_labels": None,
    },
    "training": {
        "output_dir": "outputs/roberta-phish",
        "seed": 42,
        "epochs": 3,
        "train_batch_size": 16,
        "eval_batch_size": 32,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "logging_steps": 50,
        "gradient_accumulation_steps": 1,
        "fp16": True,
        "lr_scheduler_type": "linear",
        "early_stopping_patience": 2,
        "metric_for_best_model": "f1",
    },
    "evaluation": {
        "average": "weighted",
    },
    "class_weights": {
        "enabled": False,
    },
    "push_to_hub": {
        "enabled": False,
        "repo_id": "",
        "private": True,
        "token_env_var": "HUGGINGFACE_TOKEN",
    },
}

def deep_merge(a, b):
    out = deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and k in out and isinstance(out[k], dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out

def load_config(cfg_path: str) -> dict:
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = deep_merge(_DEFAULTS, user_cfg)
    os.makedirs(cfg["training"]["output_dir"], exist_ok=True)
    return cfg 