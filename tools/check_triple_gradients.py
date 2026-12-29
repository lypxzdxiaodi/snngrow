# SPDX-License-Identifier: Apache-2.0
"""Compare three-stream currents and local surrogate gradients on cached inputs.

python -m tools.check_triple_gradients case.pt --output gradients.json

Use cases saved by tools.benchmark_real_triple. No optimizer or timing.
All convolutions receive the same inputs and weights. The dense control
only unpacks the inputs. Every route uses torch BN and the same packed
IF implementation, isolating differences caused by the convolution.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from snngrow.experimental import (PackedConv2d, PackedIFCell, PackedSpikes,
                                   packed_temporal, packed_terms_conv2d)


def _error(ref, value):
    if ref.shape != value.shape or ref.dtype != value.dtype or ref.dtype != torch.float32:
        raise ValueError("expected matching FP32 tensor shapes")
    if not torch.isfinite(ref).all() or not torch.isfinite(value).all():
        raise FloatingPointError("non-finite values in comparison")
    a, b = ref.flatten().double(), value.flatten().double()
    delta = a - b
    norm = a.norm().item()
    return dict(bitwise=torch.equal(ref.view(torch.int32), value.view(torch.int32)),
                max_abs=delta.abs().max().item(),
                relative_l2=delta.norm().item() / norm if norm else None)


def _conv(case, mode):
    # The saved data contains the three independent time-major bit streams.
    # Attach a separate gradient edge to each without reading a dense input.
    shape, w = tuple(case["shape"]), case["weight"]
    terms = tuple(PackedSpikes(data, shape) for data in case["packed"])
    if len(terms) != 3:
        raise ValueError("expected exactly three input streams")
    weight = torch.nn.Parameter(w.detach().clone())
    if mode == "cudnn":
        x = tuple(t.unpack().float().requires_grad_() for t in terms)
        current = F.conv2d(x[0] + x[1] + x[2], weight, stride=2, padding=1)
    else:
        x = tuple(weight.new_empty(()).expand(shape).requires_grad_() for _ in terms)
        streams = tuple(PackedSpikes._owned(t._data, shape, edge) for t, edge in zip(terms, x))
        conv = PackedConv2d(w.size(1), w.size(0), 3, stride=2, padding=1, bias=False,
                            device="meta", backend="cuda")
        conv.weight = weight
        current = packed_terms_conv2d(streams, conv, add_backend=mode)
    return current, (*x, weight)


def _vjp(y, params, probe, *, retain=False):
    # For an additive shortcut each input receives the same gradient.
    a, b, c, dw = torch.autograd.grad(y, params, probe, retain_graph=retain)
    if not torch.equal(a, b) or not torch.equal(a, c):
        raise AssertionError("different gradients for the three ADD inputs")
    return a, dw


def _run(case, mode, seed):
    current, params = _conv(case, mode)
    gen = torch.Generator(device=current.device).manual_seed(seed)
    probe = torch.randn(current.shape, device=current.device, dtype=current.dtype, generator=gen)
    # The first probe bypasses BN and thresholding. Separate the effect of
    # the reduction used by dW from the effect of a changed IF trajectory.
    dx, dw = _vjp(current, params, probe, retain=True)
    out = dict(current=current.detach(), dx=dx, dw=dw)
    probe = probe.unflatten(0, (case["steps"], -1))
    cell = PackedIFCell(**case["cell"], backend="cuda")
    bn = case["bn"]
    for train, tag in [(False, "eval"), (True, "train")]:
        # Batch-statistics mode reuses the held-out batch. No running
        # statistic or parameter in the saved case is updated.
        z = F.batch_norm(current, bn["running_mean"].detach().clone(),
                         bn["running_var"].detach().clone(), bn["weight"], bn["bias"],
                         training=train, eps=bn["eps"])
        spikes, _ = packed_temporal(z.view_as(probe), cell)
        # The zero-storage carrier is an autograd edge. Supply the VJP
        # directly, never form a numeric loss from carrier values.
        dx, dw = _vjp(spikes._carrier, params, probe, retain=not train)
        out[tag] = dict(bits=spikes.unpack(), dx=dx, dw=dw)
    return out


def _compare(ref, value, *, exact):
    result = {k: _error(ref[k], value[k]) for k in ("current", "dx", "dw")}
    for tag in ("eval", "train"):
        a, b = ref[tag], value[tag]
        flips = (a["bits"] ^ b["bits"]).flatten(1).sum(1).tolist()
        result[tag] = dict(flips=sum(flips), by_step=flips, sites=a["bits"].numel(),
                           dx=_error(a["dx"], b["dx"]), dw=_error(a["dw"], b["dw"]))
    if exact:
        errors = [result[k] for k in ("current", "dx", "dw")]
        errors += [result[tag][k] for tag in ("eval", "train") for k in ("dx", "dw")]
        if not all(e["bitwise"] for e in errors) or any(result[t]["flips"] for t in ("eval", "train")):
            raise AssertionError(f"ordered differs from packed_terms_cuda: {result}")
    else:
        # Close currents need not yield identical spikes or downstream VJPs.
        torch.testing.assert_close(value["current"], ref["current"], atol=2e-4, rtol=2e-4)
        for key in ("dx", "dw"):
            err = result[key]
            if (err["relative_l2"] if err["relative_l2"] is not None else err["max_abs"]) > 2e-4:
                raise AssertionError(f"standalone convolution {key} mismatch: {err}")
    return result


def check_case(case, seed=2026):
    """Compare one batch against ordered, with a fixed random cotangent."""
    if not case["weight"].is_cuda or not torch.backends.cudnn.is_available():
        raise RuntimeError("expected a CUDA case and cuDNN")
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        ref = _run(case, "ordered", seed)
        return {mode: _compare(ref, _run(case, mode, seed), exact=mode == "fused")
                for mode in ("fused", "counted", "cudnn")}


def main(argv=None):
    from .benchmark_real_triple import load_case

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("use a new output file")
    report = dict(reference="ordered", probe_seed=args.seed, dtype="FP32",
                  convolution_tf32=False, deterministic_cudnn=True, cases=[])
    for path in args.cases:
        case = load_case(path)
        rows = check_case(case, args.seed)
        report["cases"].append(dict(seed=case["seed"], epoch=case["epoch"],
                                    batch_index=case["batch_index"], shape=case["shape"],
                                    steps=case["steps"], results=rows))
        print(len(report["cases"]), {k: (r["eval"]["flips"], r["train"]["flips"])
                                     for k, r in rows.items()}, flush=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
