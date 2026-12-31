---
title: shard_map and collectives
dek: Sometimes you want to write the messages yourself. Inside shard_map your function sees one device's piece, and a handful of collectives are the only way to talk.
sum:
  - "`shard_map(f, in_specs, out_specs)` runs `f` once per device on the local pieces. It is the single-program view of parallelism."
  - "`psum`, `all_gather`, `ppermute`, `all_to_all` and `psum_scatter` cover nearly all communication in machine learning."
  - "Use it when you know better than the compiler: ring attention, pipeline stages, expert routing, quantized all-reduce."
  - "On many machines, call `jax.distributed.initialize()` first. After that the same code runs everywhere."
near:
  - { u: "training/15_collective_communication", t: "Training: Collective communication", w: "Rings and trees, and what each collective costs." }
  - { u: "training/19_pipeline_parallelism", t: "Training: Pipeline parallelism", w: "ppermute's most common job." }
  - { u: "nvidia/07_parallelism", t: "NVIDIA: Parallelism", w: "The same collectives in NCCL." }
quiz:
  - { q: "Every device holds the gradient of its own part of the batch. Which collective gives the mean everywhere?", a: "`jax.lax.pmean(g, 'data')`, which is `psum` divided by the number of devices." }
  - { q: "What is the difference between `all_gather` and `psum_scatter` in terms of size?", a: "`all_gather` makes the local array larger by the number of devices, since everyone gets all pieces. `psum_scatter` adds up and leaves each device with one piece, so it becomes smaller." }
  - { q: "Why is `out_specs=P()` an error when the function returns the local piece?", a: "`P()` claims that all devices return the same value. JAX tracks which values vary between devices and refuses the claim until you use a `psum` or something similar." }
ten: |
  Eight friends each have a few coins and sit in separate rooms. How do they find out how much money they have together? They can call each other.

  If everybody calls everybody, there are many calls. It is better to sit in a circle: each one adds their own coins to the number they hear, and tells the next one. When the number has gone round, the last one knows the total, and a second round tells everybody.
try: "Sit in a circle with your family. Find the sum of your ages, where each person may only whisper to the one on the right. How many whispers does it take until everyone knows it?"
src: [jax-shard-map, jax-101, jax-scaling-book, ring-attention, jax-changelog]
---

```python
import jax; jax.config.update("jax_num_cpu_devices", 8)
import jax.numpy as jnp
from jax import P

mesh = jax.make_mesh((8,), ("i",))
x = jax.device_put(jnp.arange(16.0), jax.NamedSharding(mesh, P("i")))

def local(piece):                               # runs on every device, sees 2 numbers
    total = jax.lax.psum(jnp.sum(piece), "i")   # talk to the other seven
    return piece / total

print(jax.shard_map(local, mesh=mesh, out_specs=P("i"))(x))
```
```text
[0.         0.00833333 0.01666667 0.025      0.03333334 0.04166667
 0.05       0.05833333 0.06666667 0.075      0.08333334 0.09166667
 0.1        0.10833333 0.11666667 0.125     ]
```

Outside, `x` is an array of 16 numbers. Inside, `piece` has 2. The name `"i"` is the way to say "along this axis of devices".

## Five collectives

<figure class="plate" data-fig="coll"><figcaption><b>Before and after</b>, for four devices with one row each. Colours follow the device a number came from.</figcaption></figure>

```python
import jax; jax.config.update("jax_num_cpu_devices", 4)
import jax.numpy as jnp
from jax import P

mesh = jax.make_mesh((4,), ("i",))
x = jax.device_put(jnp.arange(4.0), jax.NamedSharding(mesh, P("i")))
show = lambda name, f: print(f"{name:13}", [s.data.ravel().tolist() for s in jax.shard_map(f, mesh=mesh, out_specs=P("i"))(x).addressable_shards])

print("each device  ", [s.data.tolist() for s in x.addressable_shards])
show("psum", lambda v: jax.lax.psum(v, "i") + 0 * v)
show("all_gather", lambda v: jax.lax.all_gather(v, "i").reshape(1, 4) + 0 * v[:, None])
show("ppermute", lambda v: jax.lax.ppermute(v, "i", [(j, (j + 1) % 4) for j in range(4)]))
show("psum_scatter", lambda v: jax.lax.psum_scatter(jnp.arange(4.0) + 10 * v, "i", tiled=True))
show("all_to_all", lambda v: jax.lax.all_to_all(jnp.arange(4.0) + 10 * v, "i", 0, 0, tiled=True)[None])
```
```text
each device   [[0.0], [1.0], [2.0], [3.0]]
psum          [[6.0], [6.0], [6.0], [6.0]]
all_gather    [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
ppermute      [[3.0], [0.0], [1.0], [2.0]]
psum_scatter  [[60.0], [64.0], [68.0], [72.0]]
all_to_all    [[0.0, 10.0, 20.0, 30.0], [1.0, 11.0, 21.0, 31.0], [2.0, 12.0, 22.0, 32.0], [3.0, 13.0, 23.0, 33.0]]
```

<div class="lab" data-lab="coll2"></div>

## A ring

Suppose every device holds a block of keys, and every query has to meet every key. Collecting all keys everywhere needs memory for all of them. Passing them round the circle needs memory for one more block.

```python
import jax; jax.config.update("jax_num_cpu_devices", 8)
import jax.numpy as jnp
from jax import P

mesh = jax.make_mesh((8,), ("i",))
q, k = (jax.device_put(jax.random.normal(jax.random.key(s), (64, 16)), jax.NamedSharding(mesh, P("i", None))) for s in (0, 1))

def ring_max(q, k):
    def hop(carry, _):
        k, best = carry
        best = jnp.maximum(best, (q @ k.T).max(axis=1))
        return (jax.lax.ppermute(k, "i", [(j, (j + 1) % 8) for j in range(8)]), best), None
    start = jnp.full(q.shape[0], -jnp.inf) + 0 * q[:, 0]
    return jax.lax.scan(hop, (k, start), length=8)[0][1]

best = jax.shard_map(ring_max, mesh=mesh, out_specs=P("i"))(q, k)
exact = (jax.device_get(q) @ jax.device_get(k).T).max(axis=1)
print("same as the full 64 x 64 product:", jnp.allclose(jax.device_get(best), exact, atol=1e-5))
```
```text
same as the full 64 x 64 product: True
```

This is the skeleton of **ring attention**, which spreads very long contexts over many devices.

<details class="walk" id="walk-allreduce" data-walk="train/allreduce"><summary>Ring all-reduce: everyone gets the sum, nobody waits for a leader</summary></details>

## Many machines

On a cluster every machine runs the same script. One line at the top connects them:

```python
# no-run
import jax
jax.distributed.initialize()          # finds the others on TPU pods, Slurm, Open MPI and Kubernetes
print(jax.process_index(), jax.local_device_count(), jax.device_count())
```

From then on `jax.devices()` contains the devices of all machines, and meshes span them. Two rules avoid most hangs. All processes must run the same computations in the same order. And each process can only read its own pieces: use `jax.make_array_from_process_local_data` to put a batch together from what each machine has loaded.
