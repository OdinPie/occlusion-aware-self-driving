"""Command line entry point:  python -m uadrive.cli <stage> --config configs/quick.yaml

stages: train | collect | validity | intervene | reducible | report | all
"""
from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="uadrive")
    ap.add_argument("stage", choices=["train", "collect", "validity", "intervene", "reducible", "report", "all", "risk-collect", "risk-analyse", "risk-intervene", "belief"])
    ap.add_argument("--config", default="configs/quick.yaml")
    ap.add_argument("--jobs", type=int, default=1, help="parallel training processes")
    ap.add_argument("--force", action="store_true", help="retrain / recompute")
    a = ap.parse_args(argv)

    from .config import load_config

    cfg = load_config(a.config)
    stages = ["train", "collect", "validity", "intervene", "reducible", "report"] if a.stage == "all" else [a.stage]
    for st in stages:
        print(f"=== {st} ({cfg['name']}) ===", flush=True)
        if st == "train":
            from .training.train import train_all

            train_all(cfg, a.jobs, a.force)
        elif st == "collect":
            from .evaluation.collect import collect_validity_data

            collect_validity_data(cfg)
        elif st == "validity":
            from .analysis.validity import run_validity

            run_validity(cfg)
        elif st == "intervene":
            from .analysis.intervention import run_intervention

            run_intervention(cfg)
        elif st == "reducible":
            from .analysis.reducible import run_reducible

            run_reducible(cfg)
        elif st.startswith("risk-"):
            from .analysis import risk_model as R

            {"risk-collect": R.risk_collect, "risk-analyse": R.risk_analyse, "risk-intervene": R.risk_intervene}[st](cfg)
        elif st == "belief":
            from .analysis.belief import run_belief

            run_belief(cfg)
        elif st == "report":
            from .analysis.report import make_report

            make_report(cfg)


if __name__ == "__main__":
    main()
