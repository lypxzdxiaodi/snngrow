# SPDX-License-Identifier: Apache-2.0
"""Select a Trainer policy from matched saved and graph_sgd energy probes."""
import argparse
import json
from pathlib import Path

from snngrow.training import plan_training_energy
from .summarize_training_energy import summarize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--expected-steps", type=int, required=True)
    parser.add_argument("--max-slowdown", type=float, default=.03)
    parser.add_argument("--train-budget-mib", type=float)
    parser.add_argument("--setup-budget-mib", type=float)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args(argv)
    if len({p.resolve() for p in opts.reports}) != len(opts.reports):
        parser.error("provide independent runs, not repeated filenames")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in opts.reports]
    for report in reports:
        summarize([report])
    choice = plan_training_energy(reports, expected_steps=opts.expected_steps,
                                  max_slowdown=opts.max_slowdown,
                                  train_budget_mib=opts.train_budget_mib,
                                  setup_budget_mib=opts.setup_budget_mib)
    text = json.dumps(choice, indent=2, allow_nan=False)
    if opts.output is not None:
        with opts.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
