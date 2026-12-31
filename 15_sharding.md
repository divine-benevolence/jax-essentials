---
title: Sharding
dek: You say how an array is cut and which device gets which piece. JAX works out what every device computes and which messages have to be sent.
sum:
  - "A **mesh** gives names to the axes of your devices, a `PartitionSpec` such as `P('data', 'model')` says which array axis is cut along which mesh axis."
  - "Since 2026 a new mesh is in **explicit** mode: the sharding is part of the array's type, and JAX raises an error where it would have to guess."
  - "In **auto** mode the compiler (the Shardy partitioner) chooses the shardings between your inputs and outputs."
  - "Data parallelism, FSDP and tensor parallelism are the same program with different `P`."
near:
  - { u: "training/18_tensor_sequence_context_parallelism", t: "Training: Tensor and sequence parallelism", w: "Which axis to cut, and what each choice costs." }
  - { u: "training/17_zero_and_fsdp", t: "Training: ZeRO and FSDP", w: "Cutting weights and optimizer state." }
  - { u: "pytorch-essentials/19_sharding", t: "PyTorch: Too large for one card", w: "The same four ways to cut, in DTensor." }
  - { u: "nvidia/10_multi_gpu_interconnects", t: "NVIDIA: Interconnects", w: "The wires that carry the messages." }
quiz:
  - { q: "A mesh of 4 × 2 devices, an array of shape (8, 16) with `P('data', None)`. What does one device hold?", a: "A piece of shape (2, 16). The first axis is cut in four, and the two devices along `model` hold identical copies." }
  - { q: "Why is `x.T @ y` an error in explicit mode when both are cut along their first axis?", a: "The contracted axis is spread over devices. Each device can compute a partial sum, but someone has to say what shape the total should have: a copy everywhere or cut in some way. `out_sharding` answers." }
  - { q: "How do you turn a data-parallel program into FSDP?", a: "Leave the program alone and give the weights a sharding such as `P('data', None)` instead of `P()`. The compiler inserts the all-gathers." }
ten: |
  Eight children paint a very long fence. You can give each child a piece of the fence. Then nobody has to talk. Or you give one child all the red parts and another all the blue ones. Then they must wait for each other at every board.

  How you divide the work decides how much talking is needed. In JAX you only say how the fence is divided. The talking is arranged for you, and there are rules that make it short.
try: "Tidy a room with three people. First divide it by corners, then by kinds of things: books, clothes, toys. Which way were you more often in each other's way?"
src: [jax-sharding, jax-explicit, shardy, jax-scaling-book, gspmd-paper, jax-changelog]
---

This chapter runs on one processor that JAX has been told to split into eight devices. Everything except the speed is as on eight real accelerators.

```python
import jax; jax.config.update("jax_num_cpu_devices", 8)
import jax.numpy as jnp
from jax import P

mesh = jax.make_mesh((4, 2), ("data", "model"))
x = jax.device_put(jnp.arange(64.0).reshape(8, 8), jax.NamedSharding(mesh, P("data", "model")))
jax.debug.visualize_array_sharding(x)
print(jax.typeof(x))
print("on device 0:", x.addressable_shards[0].data.shape)
```
```text
┌──────────┬──────────┐
│  CPU 0   │  CPU 1   │
├──────────┼──────────┤
│  CPU 2   │  CPU 3   │
├──────────┼──────────┤
│  CPU 4   │  CPU 5   │
├──────────┼──────────┤
│  CPU 6   │  CPU 7   │
└──────────┴──────────┘
float32[8@data,8@model]
on device 0: (2, 4)
```

The type now reads `float32[8@data,8@model]`: eight rows cut along `data`, eight columns cut along `model`. The array still behaves as one array of 8 × 8. Only its storage is spread.

<div class="lab" data-lab="mesh"></div>

## The type follows the computation

```python
import jax; jax.config.update("jax_num_cpu_devices", 8)
import jax.numpy as jnp
from jax import P

mesh = jax.make_mesh((4, 2), ("data", "model"))
with jax.set_mesh(mesh):
    x = jax.device_put(jnp.ones((8, 16)), P("data", None))       # a batch, cut into rows
    w = jax.device_put(jnp.ones((16, 32)), P(None, "model"))     # weights, cut into columns
    h = jnp.tanh(x @ w)
    print("x", jax.typeof(x), "\nw", jax.typeof(w), "\nh", jax.typeof(h))
    try:
        x.T @ h
    except Exception as e:
        print(type(e).__name__ + ":", str(e)[:101])
    g = jnp.matmul(x.T, h, out_sharding=P(None, "model"))
    print("g", jax.typeof(g))
```
```text
x float32[8@data,16]
w float32[16,32@model]
h float32[8@data,32@model]
ShardingTypeError: Contracting dimensions are sharded and it is ambiguous how the output should be sharded. Please speci
g float32[16,32@model]
```

`x @ w` needs no message: each device has complete rows and complete columns. `x.T @ h` contracts over the axis that is spread, so partial sums have to be added up across devices. In **explicit** mode, the default for meshes made with `jax.make_mesh`, JAX asks you to say so. An accidental and expensive message becomes an error while tracing instead of a slow program.

<figure class="plate" data-fig="matmul"><figcaption><b>Why the first product is free and the second is not.</b> Shaded: what one device holds.</figcaption></figure>

<details class="walk" id="walk-tensorpar" data-walk="train/tensorpar"><summary>Tensor parallelism: cut the matrix, not the batch</summary></details>

## Or let the compiler decide

In **auto** mode you give shardings for inputs and, if you like, outputs. The compiler fills in the rest. This is how most code from before 2026 works.

```python
import jax; jax.config.update("jax_num_cpu_devices", 8)
import jax.numpy as jnp, re
from jax import P
from jax.sharding import AxisType

mesh = jax.make_mesh((8,), ("data",), axis_types=(AxisType.Auto,))
loss = lambda w, x: jnp.mean((x @ w) ** 2)
x = jax.device_put(jnp.ones((64, 16)), jax.NamedSharding(mesh, P("data")))

for name, spec in (("a copy of the weights everywhere", P()), ("weights cut into eight (FSDP)", P("data", None))):
    w = jax.device_put(jnp.ones((16, 32)), jax.NamedSharding(mesh, spec))
    step = jax.jit(jax.grad(loss), out_shardings=w.sharding)
    text = step.lower(w, x).compile().as_text()
    messages = re.findall(r"= \S+ (all-reduce|all-gather|reduce-scatter|all-to-all)\(", text)
    print(f"{name:34} one device holds {w.addressable_shards[0].data.shape}, messages: {messages}")
```
```text
a copy of the weights everywhere   one device holds (16, 32), messages: ['all-reduce']
weights cut into eight (FSDP)      one device holds (2, 32), messages: ['all-gather', 'all-reduce']
```

The same function, the same data, only `P` differs. With copies everywhere, the gradients are averaged at the end: **data parallelism**. With the weights cut, they are gathered first and the gradients are sent out in pieces: **fully sharded data parallelism**. You did not write a message in either case. (On this processor the pieces are sent with an `all-reduce` followed by a cut. On accelerators the compiler uses `reduce-scatter`, which does both at once.)

## Choosing

| Name | Batch | Weights | Messages per step | When |
| --- | --- | --- | --- | --- |
| Data parallel | `P('data')` | `P()` | gradients once | the model fits on one device |
| FSDP | `P('data')` | `P('data', None)` | weights and gradients per layer | it does not |
| Tensor parallel | `P()` | `P(None, 'model')` | activations per layer | layers are too large, links are fast |
| Both | `P('data')` | `P('data', 'model')` | both | large models |

<div class="lab" data-lab="plan"></div>

<div class="note" markdown="1">
**Older tutorials.** `pjit` is now simply `jit`. `with_sharding_constraint` still exists for auto mode; in explicit mode use `jax.reshard`. The GSPMD partitioner was removed in 0.12.1, and Shardy is the only one. `pmap` still works, as a thin layer over `jit` and `shard_map`.
</div>
