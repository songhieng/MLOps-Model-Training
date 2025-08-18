import os
import json
import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass
import inspect
import math

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import torch

from .utils import set_seed, save_text, save_json

@dataclass
class ClassWeights:
    enabled: bool = False

def _compute_metrics_builder(average: str):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average=average, zero_division=0)
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    return compute_metrics

def _make_class_weights(train_dataset, num_labels: int) -> torch.Tensor:
    labels = np.array(train_dataset["labels"])
    counts = np.bincount(labels, minlength=num_labels).astype(np.float32)
    weights = counts.sum() / (counts + 1e-9)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)

def train_and_evaluate(cfg: Dict, ds_dict, tokenizer, label2id: Dict[str, int], id2label: Dict[int, str]) -> Dict[str, float]:
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]

    set_seed(tcfg["seed"])

    num_labels = cfg["model"]["num_labels"] or len(label2id)

    model_config = AutoConfig.from_pretrained(
        cfg["model"]["pretrained_model_name"],
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["pretrained_model_name"],
        config=model_config
    )

    if cfg.get("class_weights", {}).get("enabled", False):
        weights = _make_class_weights(ds_dict["train"], num_labels)
        model.classifier.register_buffer("class_weights", weights)
        old_forward = model.forward
        def weighted_forward(*args, **kwargs):
            out = old_forward(*args, **kwargs)
            if "labels" in kwargs and hasattr(model.classifier, "weight") or True:
                if hasattr(model, "class_weights") or hasattr(model.classifier, "class_weights"):
                    cw = getattr(model, "class_weights", None)
                    if cw is None and hasattr(model.classifier, "class_weights"):
                        cw = model.classifier.class_weights
                    if cw is not None and kwargs.get("labels") is not None:
                        loss_fct = torch.nn.CrossEntropyLoss(weight=cw.to(out.logits.device))
                        out.loss = loss_fct(out.logits.view(-1, num_labels), kwargs["labels"].view(-1))
            return out
        model.forward = weighted_forward

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Build TrainingArguments with compatibility across transformers versions
    params = inspect.signature(TrainingArguments.__init__).parameters
    param_names = set(params.keys())

    train_size = len(ds_dict["train"]) if ds_dict.get("train") is not None else 0
    steps_per_epoch = max(1, math.ceil(train_size / max(1, tcfg["train_batch_size"]) / max(1, tcfg["gradient_accumulation_steps"])))
    total_train_steps = steps_per_epoch * max(1, int(tcfg["epochs"]))

    ta_kwargs = dict(
        output_dir=tcfg["output_dir"],
        overwrite_output_dir=True,
        num_train_epochs=tcfg["epochs"],
        per_device_train_batch_size=tcfg["train_batch_size"],
        per_device_eval_batch_size=tcfg["eval_batch_size"],
        learning_rate=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        logging_steps=tcfg["logging_steps"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        seed=tcfg["seed"],
    )

    if "fp16" in param_names:
        ta_kwargs["fp16"] = tcfg["fp16"]
    if "lr_scheduler_type" in param_names:
        ta_kwargs["lr_scheduler_type"] = tcfg["lr_scheduler_type"]
    if "report_to" in param_names:
        ta_kwargs["report_to"] = []
    # Warmup handling
    if "warmup_ratio" in param_names:
        ta_kwargs["warmup_ratio"] = tcfg["warmup_ratio"]
    elif "warmup_steps" in param_names:
        ta_kwargs["warmup_steps"] = int(total_train_steps * float(tcfg["warmup_ratio"]))

    # Evaluation strategy compatibility
    if "evaluation_strategy" in param_names:
        ta_kwargs["evaluation_strategy"] = "epoch"
        if "load_best_model_at_end" in param_names:
            ta_kwargs["load_best_model_at_end"] = True
        if "metric_for_best_model" in param_names:
            ta_kwargs["metric_for_best_model"] = tcfg["metric_for_best_model"]
        if "greater_is_better" in param_names:
            ta_kwargs["greater_is_better"] = True
    else:
        if "evaluate_during_training" in param_names:
            ta_kwargs["evaluate_during_training"] = True
        if "eval_steps" in param_names:
            ta_kwargs["eval_steps"] = steps_per_epoch

    # Save strategy compatibility
    if "save_strategy" in param_names:
        ta_kwargs["save_strategy"] = "epoch"
    elif "save_steps" in param_names:
        ta_kwargs["save_steps"] = steps_per_epoch

    args = TrainingArguments(**ta_kwargs)

    # Ensure early stopping related fields for older transformers versions
    try:
        if getattr(args, "metric_for_best_model", None) in (None, ""):
            setattr(args, "metric_for_best_model", tcfg["metric_for_best_model"])
    except Exception:
        pass
    try:
        if getattr(args, "greater_is_better", None) is None:
            setattr(args, "greater_is_better", True)
    except Exception:
        pass
    try:
        # Force loading best model at end if available
        if hasattr(args, "load_best_model_at_end"):
            setattr(args, "load_best_model_at_end", True)
    except Exception:
        pass

    # Ensure evaluation/save strategy are compatible for EarlyStopping
    try:
        # evaluation
        if hasattr(args, "evaluation_strategy"):
            try:
                from transformers.trainer_utils import IntervalStrategy
                setattr(args, "evaluation_strategy", getattr(IntervalStrategy, "EPOCH", "epoch"))
            except Exception:
                setattr(args, "evaluation_strategy", "epoch")
        elif hasattr(args, "eval_strategy"):
            try:
                from transformers.trainer_utils import IntervalStrategy
                setattr(args, "eval_strategy", getattr(IntervalStrategy, "EPOCH", "epoch"))
            except Exception:
                setattr(args, "eval_strategy", "epoch")
    except Exception:
        pass

    try:
        # saving
        if hasattr(args, "save_strategy"):
            try:
                from transformers.trainer_utils import IntervalStrategy
                setattr(args, "save_strategy", getattr(IntervalStrategy, "EPOCH", "epoch"))
            except Exception:
                setattr(args, "save_strategy", "epoch")
        elif hasattr(args, "save_steps") and steps_per_epoch:
            setattr(args, "save_steps", steps_per_epoch)
    except Exception:
        pass

    callbacks = []
    if tcfg["early_stopping_patience"] is not None and tcfg["early_stopping_patience"] >= 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=tcfg["early_stopping_patience"]))

    compute_metrics = _compute_metrics_builder(ecfg["average"])

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_dict["train"],
        eval_dataset=ds_dict["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks
    )

    train_out = trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    val_metrics = trainer.evaluate(eval_dataset=ds_dict["validation"])
    save_json(val_metrics, os.path.join(args.output_dir, "val_metrics.json"))

    val_logits, val_labels, _ = trainer.predict(ds_dict["validation"])
    val_preds = np.argmax(val_logits, axis=-1)
    val_report = classification_report(val_labels, val_preds, target_names=[id2label[i] for i in range(len(id2label))], zero_division=0)
    save_text(val_report, os.path.join(args.output_dir, "val_classification_report.txt"))

    test_metrics = {}
    if "test" in ds_dict:
        test_metrics = trainer.evaluate(eval_dataset=ds_dict["test"])
        save_json(test_metrics, os.path.join(args.output_dir, "test_metrics.json"))

        test_logits, test_labels, _ = trainer.predict(ds_dict["test"])
        test_preds = np.argmax(test_logits, axis=-1)
        test_report = classification_report(test_labels, test_preds, target_names=[id2label[i] for i in range(len(id2label))], zero_division=0)
        save_text(test_report, os.path.join(args.output_dir, "test_classification_report.txt"))

    save_json({"label2id": label2id, "id2label": id2label}, os.path.join(args.output_dir, "label_map.json"))

    if cfg.get("push_to_hub", {}).get("enabled", False):
        from huggingface_hub import login
        token_env = cfg["push_to_hub"]["token_env_var"]
        token = os.getenv(token_env)
        if not token:
            raise RuntimeError(f"push_to_hub.enabled is true but env var {token_env} is not set.")
        login(token=token)
        repo_id = cfg["push_to_hub"]["repo_id"]
        private = cfg["push_to_hub"]["private"]
        trainer.push_to_hub(commit_message="Auto-trained via config-driven pipeline", repository_id=repo_id, private=private)

    out = {
        "best_epoch": int(train_out.metrics.get("epoch", 0)),
        "val_f1": float(val_metrics.get("eval_f1", 0.0)),
        "val_accuracy": float(val_metrics.get("eval_accuracy", 0.0)),
    }
    if test_metrics:
        out.update({
            "test_f1": float(test_metrics.get("eval_f1", 0.0)),
            "test_accuracy": float(test_metrics.get("eval_accuracy", 0.0)),
        })
    save_json(out, os.path.join(args.output_dir, "summary.json"))
    return out 