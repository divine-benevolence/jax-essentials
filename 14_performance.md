---
title: Speed and memory
dek: Three questions, in this order. Did I measure it properly? What limits it, arithmetic or memory? And what can be thrown away and computed again?
sum:
  - "Warm up once, then time several runs with `block_until_ready()`. The first call measures the compiler."
  - "Python loops over compiled calls, repeated compilation and copies between host and device cause most slowness. All three are visible in a profile."
  - "`jax.checkpoint` drops intermediate values and recomputes them on the way back. In the example it cuts scratch memory from 416 to 172 MiB for a third more arithmetic."
  - "GPU memory is reserved in advance: 75 percent by default. That is a setting, not a leak."
near:
  - { u: "training/12_memory", t: "Training: Where the bytes go", w: "The full account of a training step's memory." }
  - { u: "training/13_speed_and_profiling", t: "Training: Speed and profiling", w: "How to find the slow part first." }
  - { u: "chips/11_memory_wall_and_bandwidth", t: "Chips: The memory wall", w: "Why bytes are more expensive than additions." }
quiz:
  - { q: "Your benchmark says 45 ms for the first call and 0.2 ms after that. Which do you report?", a: "Both, separately. The first is dominated by compilation and matters for start-up, the second for steady work." }
  - { q: "What does `jax.checkpoint` trade?", a: "Time for memory. Intermediate values are not kept but computed again when the backward pass needs them." }
  - { q: "`nvidia-smi` shows 75 percent of the memory in use although your arrays are tiny. Why?", a: "JAX reserves a large block at start-up to avoid slow allocations and fragmentation. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` to turn it off, at some cost in speed." }
ten: |
  You go on a treasure hunt and must walk the whole way back afterwards. You could note every single turn. Then the way back is easy, but your notebook gets heavy.

  Or you note only every tenth place. On the way back you walk ahead a little from the last noted place, to see how it went. That takes longer, but your notebook stays thin. Large models do the same when the memory is not enough.
try: "Walk to the shop and note every turn. Then note only every third one and let someone else use your notes to find the way back. How few notes are enough?"
src: [jax-bench, jax-profiling, jax-remat, jax-gpu-mem, checkpoint-paper, jax-donate]
---

## Measure it properly

```python
# timed
import time, jax, jax.numpy as jnp

f = jax.jit(lambda x: jnp.linalg.norm(x @ x.T))
x = jnp.ones((1000, 1000))

t = time.perf_counter(); f(x); print(f"wrong: {(time.perf_counter() - t) * 1e3:7.2f} ms  (contains the compiler)")
t = time.perf_counter(); f(x); print(f"wrong: {(time.perf_counter() - t) * 1e3:7.2f} ms  (does not wait for the result)")
runs = []
for _ in range(10):
    t = time.perf_counter(); f(x).block_until_ready(); runs.append((time.perf_counter() - t) * 1e3)
print(f"right: {sorted(runs)[5]:7.2f} ms  (median of ten)")
```
```text
wrong:   28.50 ms  (contains the compiler)
wrong:    0.05 ms  (does not wait for the result)
right:    8.75 ms  (median of ten)
```

## What limits it

Every chip has two speeds: how fast it computes and how fast it reads memory. A calculation with few operations per byte waits for memory, however many multipliers there are.

<div class="lab" data-lab="roof"></div>

The figure is called a **roofline**. Elementwise code sits on the slope on the left, large matrix products under the flat roof on the right. Fusion helps on the slope, since it reads each byte once instead of ten times. Under the roof only fewer or cheaper operations help, such as `bfloat16`.

## See where the time goes

```python
# no-run
with jax.profiler.trace("/tmp/trace"):
    for batch in batches[:5]:
        state, loss = step(state, batch)
    loss.block_until_ready()
```

Open the folder with **XProf** (`pip install xprof`, then `xprof --logdir /tmp/trace`), in TensorBoard or alone. It shows the timeline of each device, the share of every operation, and a roofline of your own program. Three patterns are common:

- **Gaps between steps.** The device waits for data. Prepare the next batch in advance.
- **A compilation in every step.** A shape or a static argument changes.
- **Many short programs.** A Python loop calls the device over and over. Move the loop inside with `scan`.

## Forget and recompute

Reverse mode keeps the intermediate results of every layer until the way back. In deep nets this is most of the memory. `jax.checkpoint` throws them away.

```python
import jax, jax.numpy as jnp

def layer(h, w): return jnp.tanh(h @ w)

def net(ws, h, every):
    if every == 0:                                            # keep everything
        return jnp.sum(jax.lax.scan(lambda h, w: (layer(h, w), None), h, ws)[0])
    if every == 1:                                            # recompute inside each layer
        return jnp.sum(jax.lax.scan(lambda h, w: (jax.checkpoint(layer)(h, w), None), h, ws)[0])
    block = jax.checkpoint(lambda h, ws: jax.lax.scan(lambda h, w: (layer(h, w), None), h, ws)[0])
    return jnp.sum(jax.lax.scan(lambda h, ws: (block(h, ws), None), h, ws.reshape(-1, every, 512, 512))[0])

s = lambda *shape: jax.ShapeDtypeStruct(shape, jnp.float32)
for every, name in ((0, "keep everything"), (1, "keep one value per layer"), (6, "keep one value per six layers")):
    c = jax.jit(jax.grad(net), static_argnums=2).lower(s(24, 512, 512), s(4096, 512), every).compile()
    print(f"{name:30} scratch {c.memory_analysis().temp_size_in_bytes / 2**20:4.0f} MiB   {c.cost_analysis()['flops'] / 1e9:.2f} billion operations")
```
```text
keep everything                scratch  416 MiB   6.45 billion operations
keep one value per layer       scratch  224 MiB   8.60 billion operations
keep one value per six layers  scratch  172 MiB   8.60 billion operations
```

<figure class="plate" data-fig="remat"><figcaption><b>Three ways through the same net.</b> Filled circles are values that are kept, open ones are computed a second time.</figcaption></figure>

The numbers come from the compiler, without running anything. For attention layers there are finer choices: `jax.checkpoint(f, policy=jax.checkpoint_policies.dots_saveable)` keeps the results of matrix products, which are expensive, and recomputes the rest, which is cheap.

## Memory on a GPU

| Setting | Effect |
| --- | --- |
| `XLA_PYTHON_CLIENT_MEM_FRACTION=.9` | reserve 90 percent at the start instead of 75 |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | reserve nothing, grow when needed |
| `donate_argnums` | reuse the memory of inputs for outputs |
| `jax.live_arrays()` | list what is still alive |
| `jax.device_put(x, may_alias=True)` | avoid a copy where possible |

<div class="pitfall" markdown="1">
**Benchmarking against another framework.** Compare the same precision, the same batch and compiled code on both sides. JAX uses 32 bits by default, and on TPUs matrix products default to `bfloat16` inside. `jax.default_matmul_precision("float32")` makes the comparison fair.
</div>
