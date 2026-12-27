# SNNGrow packed development

## Fork workflow

- Use the owner's public fork `lypxzdxiaodi/snngrow` and its existing branch
  `codex/boolean-spike-foundation-20261226`. Keep the review in draft.
- Develop on the GPU checkout or a matching local branch. Verify the push
  destination, run relevant local tests and check the staged diff before
  syncing tested changes to this fork branch. Never push main, tags or a
  private branch, open an upstream PR, merge or force-push without approval.
- Update README.md and README_zh_CN.md with each validated milestone. Keep
  install and usage examples runnable. Include the original project credits,
  measured figures and limitations. Distinguish board energy, latency,
  payload bytes, allocator peaks and graph reservations.
- Keep checkpoints, datasets, host details, credentials, raw monitoring logs
  and unreviewed work out of public commits. Publish reviewed changes only.
- Use `python -m snngrow.training --help` for the installed CIFAR trainer.
  The project overview, benchmarks and reproduction commands are in the README.

## Intent and scope
Develop a Python-usable SNN framework with boolean/packed forward spike payloads,
conditional-add synapses, floating-point neuron state and surrogate gradients.
This is not a binary-weight network unless the owner explicitly chooses that model.
## Working rules
- Work on an isolated feature branch. Do not push to main, force-push, delete user
  work, publish releases, or merge PRs without separate owner approval.
- Do not change the public meaning of arithmetic to boolean logic. A sum/count is
  numeric; OR is boolean. Unsupported operations must fail explicitly.
- Preserve upstream licenses. Do not bulk-replace the vendored CUTLASS headers.
- Keep SSH keys, tokens, usernames, host configuration and local environment logs
  out of commits. Use already-authorized local credential stores.
- No system/driver upgrades, global installs or costly/long training runs without
  approval. Use an isolated environment and bounded smoke tests first.
- Do not silently switch to dense float operations and call it a spike backend.
- Record exactly what ran, what skipped, the commit and software/hardware versions.
  CPU success is not CUDA validation. No speed/energy claims without measurement.

## Loop
Read the task -> reproduce/define expected behavior -> add a focused test -> make
one scoped change -> run tests -> inspect the diff -> commit to a feature branch.
Use draft PRs for review. Do not automatically merge. Stop for missing access,
failed correctness tests or decisions that alter mathematical model/API semantics.
This file is guidance; it does not launch a scheduled or background agent.

## First commands
```bash
python tools/snngrow_preflight.py
python -m pytest -q tests
```
Verify the installed wheel from outside the checkout too. Record skipped tests.

## Original milestones
The CUDA implementation through P3 and the first bounded P4 benchmark are in
`5e07206`. For follow-up work, prioritize profiling the remaining Conv2d and
linear gaps with repeatable comparisons on an idle GPU. The measurements so
far do not show an end-to-end training speedup. Fake/compile integration,
hardware counter profiling and energy measurement remain open.

1. P0: On the intended GPU host, verify the actual GPU/driver/CUDA/PyTorch/toolchain;
   reproduce installation and legacy GEMM behavior before changing the backend.
   Add dtype/shape/empty-input, non-default-stream and multi-device tests. Audit
   CUDAGuard/current stream, CUTLASS status, supported dtypes and gradient shape.
2. P1: CUDA pack/unpack and boolean kernels matching the LSB-first payload contract;
   register explicit operators with autograd/fake implementations where needed.
   Check arbitrary lengths, tail bits, noncontiguous inputs and CPU/CUDA parity.
3. P2: Packed-spike x float-weight conditional-add GEMM. Profile global/shared/
   register traffic, block/warp/thread tiling and packing overhead. Keep the
   reference backend as the oracle. Report losses versus dense GEMM too.
4. P3: A genuinely packed differentiable spike wrapper or explicit gradient bridge
   across neuron boundaries, then Conv2d (stride/padding/dilation/groups) with
   reference tests before implicit-GEMM/fused implementations.
5. P4: Fixed-seed training equivalence, end-to-end latency and peak memory; separate
   storage compression, logical sparsity, skipped work, runtime and measured energy.

Ask the owner before quantizing weights/state/gradients, redefining reset/residual
semantics, adopting lossy communication or removing existing API compatibility.
