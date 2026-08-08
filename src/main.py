"""CLI entry point.

    python -m src.main --config configs/production.yaml
"""
from __future__ import annotations

import argparse
import logging

from src.config import load_analysis_config
from src.pipeline import run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Thesis statistical analysis (H1, H2, H3).")
    ap.add_argument("--config", required=True, help="path to analysis config YAML")
    args = ap.parse_args()
    run(load_analysis_config(args.config))


if __name__ == "__main__":
    main()
