import pandas as pd
import numpy as np
from typing import Tuple, Dict
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

def _read_csv(path, cfg):
    return pd.read_csv(path, sep=cfg["data"]["sep"], encoding=cfg["data"]["encoding"])

def _clean_df(df, text_col, label_col, dropna=True):
    if dropna:
        df = df.dropna(subset=[text_col, label_col])
    df = df.copy()
    df[text_col] = df[text_col].astype(str).str.strip()
    return df

def _infer_label_mapping(series) -> Tuple[Dict[str, int], Dict[int, str]]:
    unique = pd.Index(series.unique())
    try:
        as_int = unique.astype(int)
        order = np.argsort(as_int.values)
        ordered = unique[order]
    except Exception:
        ordered = pd.Index(sorted(unique.astype(str)))
    label2id = {str(lbl): i for i, lbl in enumerate(ordered)}
    id2label = {i: str(lbl) for lbl, i in label2id.items()}
    return label2id, id2label

def _apply_label_mapping(df, label_col, label2id):
    df = df.copy()
    df["label_id"] = df[label_col].astype(str).map(label2id)
    if df["label_id"].isna().any():
        bad = df[df["label_id"].isna()][label_col].unique()
        raise ValueError(f"Unknown label(s) found: {bad}")
    return df

def _to_dataset(df):
    return Dataset.from_pandas(df[["text", "label_id"]], preserve_index=False)

def build_datasets(cfg):
    dcfg = cfg["data"]
    text_col = dcfg["text_col"]
    label_col = dcfg["label_col"]

    if dcfg["train_csv"] is None:
        raise ValueError("data.train_csv must be set in config.yaml")

    train_df = _clean_df(_read_csv(dcfg["train_csv"], cfg), text_col, label_col, dcfg["dropna"])

    if dcfg["val_csv"]:
        val_df = _clean_df(_read_csv(dcfg["val_csv"], cfg), text_col, label_col, dcfg["dropna"])
    else:
        train_df, val_df = train_test_split(
            train_df,
            test_size=dcfg["validation_split"],
            shuffle=dcfg["shuffle"],
            stratify=train_df[label_col] if dcfg["stratify"] else None,
            random_state=42,
        )

    if dcfg["test_csv"]:
        test_df = _clean_df(_read_csv(dcfg["test_csv"], cfg), text_col, label_col, dcfg["dropna"])
    else:
        if dcfg["test_split"] and dcfg["test_split"] > 0:
            train_df, test_df = train_test_split(
                train_df,
                test_size=dcfg["test_split"],
                shuffle=dcfg["shuffle"],
                stratify=train_df[label_col] if dcfg["stratify"] else None,
                random_state=43,
            )
        else:
            test_df = None

    train_df = train_df.rename(columns={text_col: "text", label_col: "label"})
    val_df   = val_df.rename(columns={text_col: "text", label_col: "label"})
    if test_df is not None:
        test_df = test_df.rename(columns={text_col: "text", label_col: "label"})

    label2id, id2label = _infer_label_mapping(train_df["label"])
    train_df = _apply_label_mapping(train_df, "label", label2id)
    val_df   = _apply_label_mapping(val_df, "label", label2id)
    if test_df is not None:
        test_df = _apply_label_mapping(test_df, "label", label2id)

    ds_train = _to_dataset(train_df)
    ds_val   = _to_dataset(val_df)
    ds = {"train": ds_train, "validation": ds_val}
    if test_df is not None:
        ds["test"] = _to_dataset(test_df)
    ds = DatasetDict(ds)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_model_name"], use_fast=True)

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=cfg["model"]["max_seq_length"],
        )

    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label_id", "labels")

    return tokenized, tokenizer, label2id, id2label 