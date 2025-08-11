import argparse
from src.config import load_config
from src.data import build_datasets
from src.train import train_and_evaluate
from src.utils import setup_logging

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", default="configs/config.yaml", help="Path to YAML config.")
    return ap.parse_args()

def main():
    args = parse_args()
    cfg = load_config(args.config)
    log = setup_logging()

    log.info("Loading datasets...")
    ds_dict, tokenizer, label2id, id2label = build_datasets(cfg)

    log.info("Starting training & evaluation...")
    metrics = train_and_evaluate(cfg, ds_dict, tokenizer, label2id, id2label)

    log.info("Done.")
    for k, v in metrics.items():
        log.info(f"{k}: {v}")

if __name__ == "__main__":
    main() 