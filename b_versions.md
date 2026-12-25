---
title: What changed lately
dek: JAX moved quickly between October 2025 and December 2026. If an example from the web fails, the reason is probably in this table.
sum:
  - "`jax.make_mesh` now creates **explicit** axes. Old sharding code may need `axis_types=(AxisType.Auto, …)`."
  - "`pmap` survives as a wrapper around `shard_map`. GSPMD is gone, Shardy is the only partitioner."
  - "`jnp.empty` really is uninitialized since 0.11. Python 3.11 and NumPy before 2.2 are no longer supported."
  - "Pallas moved to `jax.pallas`, and its Triton backend was removed."
near:
  - { u: "pytorch-essentials/", t: "PyTorch Essentials", w: "Written against PyTorch 2.16 in the same month." }
  - { u: "timeline/", t: "AI Timeline", w: "Where JAX fits into the last ten years." }
quiz:
  - { q: "A tutorial from 2023 begins with `from jax.experimental.pjit import pjit`. What do you write today?", a: "`jax.jit`. It accepts sharded inputs, `in_shardings` and `out_shardings`, and does everything `pjit` did." }
  - { q: "Sharding code from 2025 raises `ShardingTypeError`. What is the smallest change that makes it run?", a: "Create the mesh with `axis_types=(jax.sharding.AxisType.Auto,) * n`, one per axis. That restores the behaviour in which the compiler chooses." }
ten: |
  Your town changes. A shop closes, a street gets a new name, there is a new bridge. If you walk with an old map, you stand in front of a wall and think you made a mistake.

  You did not. The map is old. So this page is a list of the streets that have changed.
try: "Ask an older person how to get to a place they knew thirty years ago. Which parts of their description still work?"
src: [jax-changelog, jax-changelog-old, jax-explicit, shardy, flax-repo]
---

<figure class="plate" data-fig="versions"><figcaption><b>The releases this page covers.</b> Dates from the JAX changelog.</figcaption></figure>

| Since | Change | What to do |
| --- | --- | --- |
| 0.8.0 to 0.10 | `pmap` was rebuilt on `jit` and `shard_map`; its C++ core was removed | nothing for simple code; prefer a mesh for new code |
| 0.9.0 | `jax.make_mesh` creates explicit axes unless told otherwise | `axis_types=(AxisType.Auto, …)` for old code |
| 0.9.1 | `shard_map` in explicit mode checks `in_specs` instead of silently moving data | leave `in_specs` out, or call `jax.reshard` first |
| 0.11.0 | `jnp.empty` and `empty_like` return uninitialized memory | use `zeros` if you relied on zeros |
| 0.11.0 | Python 3.11 and NumPy 2.0 dropped | Python 3.12 or newer |
| 0.11.1 | exported files outside the compatibility window are refused | export again |
| 0.11.2 | `shard_alike` removed | explicit sharding |
| 0.12.0 | processors without AVX2 and FMA are no longer supported | build from source for machines from before 2013 |
| 0.12.0 | `atleast_1d` and friends return tuples; 2-element `cross` removed | as in current NumPy |
| 0.12.1 | the GSPMD partitioner is removed | custom partitioning needs a `sharding_rule` |
| 0.12.1 | `jax.pallas` replaces `jax.experimental.pallas` | the old path still works |
| 0.12.2 | the Pallas Triton backend is removed; SciPy is optional | `jax.pallas.mosaic_gpu`; install SciPy yourself |
| 0.12.2 | donated buffers are always deleted | do not touch an argument after donating it |

<div class="lab" data-lab="old"></div>

## Which versions fit together

| Package | Version used in this guide | Note |
| --- | --- | --- |
| jax, jaxlib | 0.12.1 (18 November 2026) | 0.12.2 followed on 21 December |
| flax | 0.12.12 | fails to import on 0.12.2: it reads a private name that JAX renamed. Fixed on the main branch |
| optax | 0.2.9 | |
| orbax-checkpoint | 0.12.13 | |

```bash
pip install "jax[cuda]==0.12.1" flax==0.12.12 optax orbax-checkpoint
```

On NVIDIA cards `jax[cuda]` brings its own CUDA libraries, so only a driver has to be installed. For TPUs use `jax[tpu]`, on a Mac or a server without a card plain `jax`.

<div class="note" markdown="1">
**How JAX counts.** The project calls it *effort-based versioning*: the middle number goes up when an update may need work from you. So `jax>=0.12,<0.13` is a sensible requirement, and `jax>=0.8` is not.
</div>
