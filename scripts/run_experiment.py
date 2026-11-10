"""Usage: python scripts/run_experiment.py CONFIG [key=value ...]

Example: python scripts/run_experiment.py configs/smoke_synthetic.yaml split.protocol=random
"""
import json
import sys

import yaml

from greensign.config import load_config
from greensign.runner import run


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    overrides = dict(a.split("=", 1) for a in argv[1:])
    overrides = {k: yaml.safe_load(v) for k, v in overrides.items()}
    cfg = load_config(argv[0], overrides)
    rec = run(cfg)
    s = rec["summary"]
    print(json.dumps({"run_id": rec["run_id"], **s, "n_samples": rec["data"]["n_samples"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
