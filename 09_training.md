---
title: A training loop
dek: A training step is one pure function from old weights and a batch to new weights. Everything you have read so far fits into fifteen lines.
sum:
  - "The step has the form `new_state, metrics = step(state, batch)`. Nothing is changed in place, everything comes out as a result."
  - "`jit` goes around the whole step. The Python loop outside only fetches data and reports."
  - "Reading a metric waits for the device. Do it every hundred steps, not every step."
  - "`donate_argnums=0` lets the new weights take over the memory of the old ones."
near:
  - { u: "training/01_anatomy_of_a_training_step", t: "Training: Anatomy of a step", w: "The same step with every tensor and its size." }
  - { u: "pytorch-essentials/05_training_loop", t: "PyTorch: The loop", w: "The same digits, the same net, in five mutable lines." }
  - { u: "training/04_optimizers", t: "Training: Optimizers", w: "What to put in the place of plain SGD." }
quiz:
  - { q: "Where is `zero_grad()`?", a: "There is nothing to clear. `value_and_grad` returns fresh gradients each time; they were never stored anywhere." }
  - { q: "Training is slower than expected and the device is only half busy. What do you look at first in the loop?", a: "Whether the loop waits for the device at each step, for example through `float(loss)`, `print(loss)` or a NumPy conversion, and whether the data arrives fast enough." }
  - { q: "After `state = step(state, batch)` with donation you try to print the old weights. What happens?", a: "An error: the array has been deleted. Its memory was given to the new weights." }
ten: |
  A machine learns to read digits. It gets a stack of 64 pictures and a list of its settings. It guesses, sees how wrong it was, and writes a new list of settings, a little better than the old one. Then it takes the next stack.

  The machine itself never changes. It has no memory at all. Everything it has learned is on the list. If you keep the list, you can switch the machine off, go to bed, and continue tomorrow in exactly the same place.
try: "Play 'warmer, colder' with a hidden object. After each step write down only where you stand. Could a friend take over the game from your last note?"
src: [jax-cookbook, digits-data, jax-async, jax-donate, jax-refs]
---

The example of this guide is the one from [PyTorch Essentials](https://divine-benevolence.github.io/pytorch-essentials/): 1,797 digits of 8 by 8 dots and a net with 2,410 numbers. The weights are a dictionary, the model is a function.

```python
import inspect, digits as D

print(inspect.getsource(D.predict)); print(inspect.getsource(D.loss)); print(inspect.getsource(D.step))
```
```text
def predict(params, x):
    h = jax.nn.relu(x @ params["inp"]["w"] + params["inp"]["b"])
    return h @ params["out"]["w"] + params["out"]["b"]

def loss(params, x, y):
    logp = jax.nn.log_softmax(predict(params, x))
    return -jnp.mean(jnp.take_along_axis(logp, y[:, None], axis=1))

@jax.jit
def step(params, x, y, lr=0.5):
    value, grads = jax.value_and_grad(loss)(params, x, y)
    return jax.tree.map(lambda p, g: p - lr * g, params, grads), value
```

<figure class="plate" data-fig="step"><figcaption><b>State in, state out.</b> The same arrows describe a net of two thousand numbers and one of two trillion.</figcaption></figure>

```bash
python -m digits
```
```text
before  loss 2.395  accuracy 0.083
after   loss 0.106  accuracy 0.967
```

## What it did

<div class="lab" data-lab="curve"></div>

Twenty passes over 1,437 pictures, 440 steps. Compiled, a step takes about 0.14 milliseconds on this machine. The same step without `jit` takes 6.7 milliseconds, nearly fifty times as long, because the net is so small that starting the operations costs more than doing them.

<details class="walk" id="walk-adamw" data-walk="train/adamw"><summary>AdamW: two running averages for every weight</summary></details>

## A loop that does not wait

The device works while Python runs ahead. One careless line removes this advantage: anything that turns an array into a Python number has to wait.

```python
# timed
import time, jax, jax.numpy as jnp

@jax.jit
def step(w, x):
    return w - 1e-3 * (x.T @ jnp.tanh(x @ w)), jnp.sum(w)

w, x = jnp.ones((512, 512)), jnp.ones((2048, 512)) / 100
step(w, x)
for every in (1, 50):
    t, waited = time.perf_counter(), 0.0
    for i in range(50):
        w, metric = step(w, x)
        if (i + 1) % every == 0:
            s = time.perf_counter(); float(metric); waited += time.perf_counter() - s
    print(f"read the metric every {every:2} steps: Python waited {waited * 1e3:6.1f} of {(time.perf_counter() - t) * 1e3:6.1f} ms")
```
```text
read the metric every  1 steps: Python waited  502.4 of  509.3 ms
read the metric every 50 steps: Python waited  287.7 of  453.0 ms
```

On a processor the totals are close, since Python and the arithmetic share it. On an accelerator the waiting is time in which the next batch could have been prepared.

## Giving memory away

During a step, old and new weights exist at the same time. For a model that fills half the device this is one copy too many. `donate_argnums` promises that you will not use the old ones again:

```python
import jax, jax.numpy as jnp

step = jax.jit(lambda w, g: w - 0.1 * g, donate_argnums=0)
w = jnp.ones(4)
new = step(w, jnp.ones(4))
print(new, w.is_deleted())
```
```text
[0.9 0.9 0.9 0.9] True
```

## When you do want to change something

For state that is awkward to pass around, such as a counter deep inside a model or a KV cache, JAX has had a mutable array type since 2026: the **ref**.

```python
import jax, jax.numpy as jnp

@jax.jit
def decode(cache, position, new):
    cache[position] = new             # no return value: the caller sees the change

cache = jax.new_ref(jnp.zeros((4, 3)))
for i in range(2):
    decode(cache, i, jnp.full(3, i + 1.0))
print(cache[...])
```
```text
[[1. 1. 1.]
 [2. 2. 2.]
 [0. 0. 0.]
 [0. 0. 0.]]
```

A ref is a box that holds an array. The arrays themselves stay immutable, so the rules of the other chapters still hold. Most libraries hide refs from you, and pure functions remain the simpler choice wherever they fit.

<div class="note" markdown="1">
**What is missing here.** Shuffled and prefetched input, a schedule for the learning rate, checkpoints, evaluation. The JAX ecosystem has a small library for each, and the [next chapter](./10_flax.md) puts them together.
</div>
