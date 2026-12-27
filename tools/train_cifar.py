# SPDX-License-Identifier: Apache-2.0
"""CLI and compatibility imports for the installed CIFAR training engine."""
from snngrow.training.cifar import (
    _CONFIG, _GraphRunner, _arguments, _encode, _epoch, _eval_rng, _loader,
    _model_config, _output, _schedule, _wait_for_cooling, encode_rate, main, time,
)


if __name__ == "__main__":
    main()
