# SPDX-License-Identifier: Apache-2.0
"""Select a packed Trainer policy from saved, replay and graph_sgd probes."""
import argparse
import json
from pathlib import Path

from snngrow.training import OnlineEnergyScheduler, plan_training_energy


def _match(items, reports):
    filters = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value or key in filters:
            raise ValueError("use --match FIELD=VALUE once per field")
        # Use the recorded type so hashes, GPU names and versions stay strings.
        field = next((r[key] for r in reports if key in r), None)
        if key == "async_prefetch":
            field = False  # Legacy reports imply synchronous loading.
        if type(field) in (int, float):
            value = type(field)(value)
        elif isinstance(field, bool):
            if value.lower() not in ("true", "false"):
                raise ValueError(f"expected true or false for {key}")
            value = value.lower() == "true"
        filters[key] = value
    return filters or None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--expected-steps", type=int, required=True)
    parser.add_argument("--match", action="append", default=[], metavar="FIELD=VALUE",
                        help="exact report field, repeat to narrow e.g. --match batch=64")
    parser.add_argument("--expected-validations", type=int, default=0,
                        help="repetitions of the measured validation window, possibly partial")
    parser.add_argument("--validation-budget-mib", type=float,
                        help="maximum reserved MiB during requested validation windows")
    parser.add_argument("--target-load-ms", type=float,
                        help="match measured blocking loader milliseconds per training update")
    parser.add_argument("--load-tolerance-ms", type=float,
                        help="inclusive radius around target load (default 10%% of target)")
    parser.add_argument("--max-slowdown", type=float, default=.03)
    parser.add_argument("--train-budget-mib", type=float)
    parser.add_argument("--setup-budget-mib", type=float)
    parser.add_argument("--energy-budget-j", type=float, help="largest projected gross joules")
    parser.add_argument("--active-budget-s", type=float, help="largest projected active seconds")
    parser.add_argument("--wall-budget-s", type=float, help="largest projected paced seconds")
    parser.add_argument("--online-trace", type=Path,
                        help="JSON list of {current, load_ms, updates} and optional per-window "
                             "budget caps. Use total load ms and the actual current policy.")
    parser.add_argument("--confirmations", type=int, help="consecutive online votes (default 2)")
    parser.add_argument("--min-saving", type=float, help="online energy margin (default .03)")
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args(argv)
    if len({p.resolve() for p in opts.reports}) != len(opts.reports):
        parser.error("provide independent runs, not repeated filenames")
    try:
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in opts.reports]
        params = dict(expected_steps=opts.expected_steps, workload=_match(opts.match, reports),
                      max_slowdown=opts.max_slowdown, load_tolerance_ms=opts.load_tolerance_ms,
                      expected_validations=opts.expected_validations,
                      validation_budget_mib=opts.validation_budget_mib,
                      train_budget_mib=opts.train_budget_mib, setup_budget_mib=opts.setup_budget_mib,
                      energy_budget_j=opts.energy_budget_j, active_budget_s=opts.active_budget_s,
                      wall_budget_s=opts.wall_budget_s)
        extra = {k: v for k, v in vars(opts).items()
                 if k in ("min_saving", "confirmations") and v is not None}
        if opts.online_trace is None:
            if extra:
                parser.error("--confirmations and --min-saving require --online-trace")
            choice = plan_training_energy(reports, target_load_ms=opts.target_load_ms, **params)
        else:
            if opts.target_load_ms is not None:
                parser.error("--online-trace supplies its own target loads")
            trace = json.loads(opts.online_trace.read_text(encoding="utf-8"))
            if not isinstance(trace, list) or not trace:
                parser.error("supply a nonempty list of observations")
            scheduler = OnlineEnergyScheduler(reports, **params, **extra)
            choice = dict(common_range_ms=scheduler.common_range_ms,
                          decisions=[scheduler.observe(**row) for row in trace])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
    text = json.dumps(choice, indent=2, allow_nan=False)
    if opts.output is not None:
        with opts.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
