---
title: jit
dek: Hand the whole list of operations to a compiler at once. The first call is slow, every later call with the same shapes skips Python.
sum:
  - "`jax.jit(f)` traces `f`, compiles the jaxpr with XLA and keeps the result in a cache."
  - "The cache key is the function, the shapes and types of the arguments, and the values of the static ones. A new key means a new compilation."
  - "On this machine one training step of the digits net took 6.7 ms operation by operation and 0.14 ms compiled."
  - "Put `jit` around the largest function you can, usually the whole training step. Keep shapes constant: pad or bucket variable lengths."
near:
  - { u: "pytorch-essentials/15_torch_compile", t: "PyTorch: torch.compile", w: "The same bargain with guards instead of pure functions." }
  - { u: "model-optimization/18_graph_optimization", t: "Model Optimization: Graph optimization", w: "What a compiler does with a whole graph." }
  - { u: "inference/batching", t: "Inference: Batching", w: "Why servers love a few fixed shapes." }
quiz:
  - { q: "You `jit` a function and it became slower. Give two likely reasons.", a: "It is called once or a few times, so the compilation never pays for itself. Or its input shapes change at every call, so it is compiled again and again." }
  - { q: "When would you mark an argument as static?", a: "When Python has to know its value while tracing, for example the number of layers in a loop or a string that selects a branch, and when it takes only a few different values." }
  - { q: "Why does JAX not notice that a global variable has changed?", a: "Because the global was read during tracing and became a constant of the compiled program. The cache key only contains the arguments." }
ten: |
  You bake biscuits with your grandmother. She reads one line of the recipe, does it, walks back to the book, reads the next line, does it. Most of the time she is walking.

  Now she reads the whole recipe first. She notices that flour, sugar and salt can go into the bowl in one go. She learns it by heart. That takes a while, but from the second tray on she never looks into the book again. If tomorrow you want muffins, she has to learn a new recipe.
try: "Write down six chores in your room, for example: bring the cup to the kitchen, bring the plate to the kitchen. In which order, and with what carried together, do you walk the least? That is what a compiler does."
src: [jax-jit, jax-101, xla-arch, jax-cache, jax-paper]
---

Without `jit`, JAX runs each operation as Python reaches it. That is convenient and slow: every small operation pays for its own trip to the device. `jit` sends the whole list at once.

```python
# timed
import time, jax, jax.numpy as jnp

def f(x):
    for _ in range(10):
        x = jnp.tanh(x) * 0.9 + 0.1
    return x

fast, x = jax.jit(f), jnp.ones(1000)
f(x)
def clock(g):
    t = time.perf_counter(); g(x).block_until_ready(); return (time.perf_counter() - t) * 1e6
print(f"operation by operation {clock(f):8.0f} microseconds")
print(f"jit, first call        {clock(fast):8.0f}")
print(f"jit, second call       {clock(fast):8.0f}")
```
```text
operation by operation      820 microseconds
jit, first call           45544
jit, second call            239
```

The first call contains tracing and compiling. From the second call on you only pay for the computation.

## Where the time goes

<div class="lab" data-lab="payoff"></div>

Thirty small operations on a thousand numbers are dominated by overhead: starting each one costs more than computing it. On a million numbers the arithmetic dominates, and what `jit` gains there is **fusion**. Instead of ten passes over memory, the compiler makes one loop that does everything to each number while it is still in the cache. [Chapter 12](./12_xla.md) opens the compiled program and shows it.

## The cache key

<figure class="plate" data-fig="cache"><figcaption><b>What decides whether JAX compiles again.</b> Values of ordinary arguments are not part of the key. Shapes, types, tree structure and static values are.</figcaption></figure>

```python
import jax, jax.numpy as jnp
from functools import partial

traces = 0

@partial(jax.jit, static_argnames="power")
def f(x, power):
    global traces; traces += 1
    for _ in range(power - 1):     # a Python loop: power must be a real number here
        x = x * x
    return x

for x, p in [(jnp.ones(3), 2), (jnp.zeros(3), 2), (jnp.ones(4), 2), (jnp.ones(3), 3), (jnp.ones(3, jnp.bfloat16), 2)]:
    f(x, p); print(f"{str(x.dtype):9}{x.shape}  power={p}   traced {traces} times so far")
```
```text
float32  (3,)  power=2   traced 1 times so far
float32  (3,)  power=2   traced 1 times so far
float32  (4,)  power=2   traced 2 times so far
float32  (3,)  power=3   traced 3 times so far
bfloat16 (3,)  power=2   traced 4 times so far
```

Different *numbers* reuse the program. A different *shape*, *type* or *static value* compiles a new one. For language models this matters at once: prompts come in every length. The usual answer is to pad to a few fixed lengths, called **buckets**.

<div class="lab" data-lab="buckets"></div>

To see why something is compiled again, ask:

```python
import jax, jax.numpy as jnp

with jax.explain_cache_misses():
    f = jax.jit(lambda x: x + 1)
    f(jnp.ones(3)); f(jnp.ones(4))
print(f._cache_size(), "programs in the cache")
```
```text
2 programs in the cache
```

The explanation goes to the log: `different input types: at x, now f32[4] and before f32[3]`.

## Habits that pay

- **One large `jit`, not many small ones.** The compiler can only fuse what it sees together. The usual unit is the full training step or the full decode step.
- **Define jitted functions once.** `jax.jit(lambda x: ...)` inside a loop makes a new function, and a new key, each time round.
- **Keep the compilations of yesterday.** `jax.config.update("jax_compilation_cache_dir", "…")` stores compiled programs on disk. Large models take minutes to compile, and restarts are frequent.
- **Compile on purpose.** `jax.jit(f).lower(x).compile()` does the work ahead of time and hands you an object you can inspect.
