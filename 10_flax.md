---
title: Flax NNX and Optax
dek: Dictionaries of weights work, and become tiring at the third layer. NNX gives you modules that look like PyTorch's. Optax gives you optimizers. Orbax keeps the result.
sum:
  - "**Flax NNX** modules are ordinary Python objects that hold their weights. `nnx.jit`, `nnx.grad` and `nnx.value_and_grad` accept them directly."
  - "`nnx.split` turns a module into a static description and a pytree of arrays, `nnx.merge` puts them together. Use this at the border to plain JAX."
  - "**Optax** builds optimizers from small transformations in a chain: clip, then Adam, then the schedule."
  - "On 25 December 2026 the released Flax 0.12.12 does not import on JAX 0.12.2, which is four days old. Pin JAX 0.12.1, or install Flax from its main branch."
near:
  - { u: "pytorch-essentials/03_nn_module", t: "PyTorch: Modules", w: "NNX modules will feel familiar after this." }
  - { u: "training/05_learning_rate_schedules", t: "Training: Schedules", w: "Warm-up and cosine, and why." }
  - { u: "training/28_peft", t: "Training: Parameter-efficient fine-tuning", w: "The idea behind filtering which weights to train." }
quiz:
  - { q: "What does `wrt=nnx.Param` in the optimizer do?", a: "It selects which variables are trained. Batch statistics and random state are other variable types and are left alone. With a narrower filter you train only an adapter." }
  - { q: "Why does `nnx.jit` exist when there is `jax.jit`?", a: "`jax.jit` wants pure functions. `nnx.jit` splits the module before the call, returns the changed arrays as results, and writes them back into the object, so that updating a module inside the function works." }
  - { q: "In which order do the parts of `optax.chain(clip, adam)` run?", a: "From left to right on the gradients: first clip, then Adam." }
ten: |
  At first you keep your toy bricks in one big heap. It works as long as there are few. With a thousand bricks you want boxes with labels: wheels, windows, long ones.

  Flax gives you the boxes. Optax is the friend who tells you which brick to move, and how far. And Orbax takes a photo of everything, so that you can build it again if somebody knocks it over.
try: "Take a drawer and sort it into boxes with labels. Then write a note so that someone else could rebuild the same order. What did your note have to contain, apart from the things themselves?"
src: [flax-docs, flax-repo, optax-docs, orbax-docs, jax-changelog]
---

```python
import jax, jax.numpy as jnp, optax
from flax import nnx
import digits as D

class Net(nnx.Module):
    def __init__(self, rngs):
        self.inp = nnx.Linear(64, 32, rngs=rngs)
        self.out = nnx.Linear(32, 10, rngs=rngs)
    def __call__(self, x):
        return self.out(nnx.relu(self.inp(x)))

model = Net(nnx.Rngs(0))
schedule = optax.warmup_cosine_decay_schedule(0.0, 1e-2, warmup_steps=40, decay_steps=440)
optimizer = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule)), wrt=nnx.Param)

@nnx.jit
def step(model, optimizer, x, y):
    def loss(model): return optax.softmax_cross_entropy_with_integer_labels(model(x), y).mean()
    value, grads = nnx.value_and_grad(loss)(model)
    optimizer.update(model, grads)              # changes the model in place
    return value

x, y, xt, yt = D.data()
for e in range(20):
    order = jax.random.permutation(jax.random.key(e), len(x))
    for i in range(0, len(x) - 63, 64):
        value = step(model, optimizer, x[order[i:i + 64]], y[order[i:i + 64]])
print(f"loss {value:.3f}, test accuracy {(model(xt).argmax(1) == yt).mean():.3f}")
```
```text
loss 0.094, test accuracy 0.975
```

Compare it with [chapter 9](./09_training.md). The function `step` now changes its arguments, which seems to break the first rule of JAX. It does not. `nnx.jit` takes the objects apart before tracing and puts the new arrays back afterwards.

## Taking a module apart

<figure class="plate" data-fig="nnx"><figcaption><b>split and merge.</b> The graph definition is static and goes into the cache key. The state is a pytree of arrays and can be saved, sharded, averaged or sent to another device.</figcaption></figure>

```python
import jax, jax.numpy as jnp
from flax import nnx

model = nnx.Sequential(nnx.Linear(4, 8, rngs=nnx.Rngs(0)), nnx.relu, nnx.Linear(8, 2, rngs=nnx.Rngs(1)))
graph, state = nnx.split(model)
print(jax.tree.map(jnp.shape, nnx.to_pure_dict(state)))

@jax.jit                                      # plain jax.jit, no nnx
def average(a, b): return jax.tree.map(lambda x, y: (x + y) / 2, a, b)
model2 = nnx.merge(graph, average(state, state))
print(jnp.allclose(model(jnp.ones(4)), model2(jnp.ones(4))))
```
```text
{'layers': {0: {'bias': (8,), 'kernel': (4, 8)}, 2: {'bias': (2,), 'kernel': (8, 2)}}}
True
```

## An optimizer is a chain

Every Optax transformation has two functions: `init` makes its state, `update` turns gradients into better gradients.

```python
import jax.numpy as jnp, optax

tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam(), optax.scale_by_learning_rate(0.1))
params, grads = {"w": jnp.array([1.0, 1.0])}, {"w": jnp.array([30.0, -40.0])}
state = tx.init(params)
updates, state = tx.update(grads, state, params)
print("one step ", updates["w"])
clipped, _ = optax.clip_by_global_norm(1.0).update(grads, optax.EmptyState())
print("after the first link only", clipped["w"])
```
```text
one step  [-0.09999933  0.09999934]
after the first link only [ 0.6 -0.8]
```

<div class="lab" data-lab="chain"></div>

<details class="walk" id="walk-adamw" data-walk="train/adamw"><summary>AdamW: two running averages for every weight</summary></details>

## Keeping the result

```python
import pathlib, jax, jax.numpy as jnp, orbax.checkpoint as ocp

state = {"w": jnp.arange(4.0), "step": jnp.array(440)}
path = pathlib.Path("ckpt").absolute()
with ocp.StandardCheckpointer() as saver:
    saver.save(path, state)
like = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), state)
print(ocp.StandardCheckpointer().restore(path, like))
```
```text
{'step': Array(440, dtype=int32), 'w': Array([0., 1., 2., 3.], dtype=float32)}
```

Orbax saves asynchronously and writes each device's part separately. The template `like` says how the result should look, including on which devices it should live. That is how a checkpoint from 512 chips is loaded on eight.

## The rest of the shelf

| Need | Library |
| --- | --- |
| Modules | Flax NNX; Equinox if you prefer modules that are themselves pytrees |
| Optimizers | Optax |
| Checkpoints | Orbax |
| Input pipeline | Grain, or any PyTorch or Hugging Face loader that yields NumPy |
| Post-training of language models | Tunix |
| A complete, scalable language model | MaxText |
| Serving | vLLM with its TPU backend, which runs JAX underneath |
