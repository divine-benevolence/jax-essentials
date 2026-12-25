---
title: Control flow
dek: Python's if and for run while tracing and disappear. When the decision depends on data, or the loop is long, say it with cond, scan and while_loop.
sum:
  - "A Python loop is **unrolled**: 1,000 rounds become 1,000 copies in the program, and compile time grows with them."
  - "`lax.scan` compiles the body once. It carries a state from round to round and stacks one output per round. It is the loop of choice, and it can be differentiated."
  - "`lax.while_loop` runs until a condition fails. Reverse-mode `grad` does not work through it, because nobody knows how much memory to set aside."
  - "`lax.cond` runs one of two branches. Under `vmap` it runs both."
near:
  - { u: "pytorch-essentials/09_rnns_lstms", t: "PyTorch: Sequences", w: "Recurrent nets, the classic use of scan." }
  - { u: "vectorization/08_control_flow", t: "Vectorization: When not everybody has to row", w: "What masks cost when branches go wide." }
  - { u: "language-modelling/looped_transformers", t: "Language Modelling: Looped transformers", w: "Models whose depth is a loop." }
quiz:
  - { q: "A 48-layer transformer takes four minutes to compile. What do you try first?", a: "Stack the weights of the layers along a new first axis and run them with `lax.scan`. The layer is then compiled once instead of 48 times." }
  - { q: "Why can `while_loop` not be differentiated in reverse?", a: "Reverse mode has to keep intermediate values of every round for the way back. The number of rounds is not known in advance, and all array sizes must be. Use `scan` with a fixed maximum, or forward mode." }
  - { q: "When is a plain Python `for` right?", a: "When the number of rounds is small and fixed, for example over three different layers. Unrolling even gives the compiler more to fuse." }
ten: |
  You write instructions for someone who climbs stairs. You could write: step, step, step, step, a hundred times. The paper gets very long.

  Or you write: one step, then the same again, a hundred times. That fits on a sticky note. It also works in the dark, if you write: keep going until your foot finds no more step. The first sticky note always takes the same time. For the second one, nobody can tell beforehand when you will arrive.
try: "Explain to someone how to sort a hand of cards, using only the sentences 'repeat … times', 'repeat until …' and 'if … then … otherwise'. Which of the three did you use most?"
src: [jax-control, jax-101, jax-gotchas, jax-paper, xla-ops]
---

Python's control flow works in JAX, but it runs at the wrong time for some jobs. An `if` or a `for` is carried out while tracing and leaves only its result.

```python
import jax, jax.numpy as jnp

def loop(x, n):
    for _ in range(n):
        x = jnp.sin(x)
    return x

def scanned(x, n):
    return jax.lax.scan(lambda x, _: (jnp.sin(x), None), x, length=n)[0]

for n in (3, 300):
    a, b = (len(str(jax.make_jaxpr(f, static_argnums=1)(1.0, n)).splitlines()) for f in (loop, scanned))
    print(f"{n:4} rounds: {a:4} lines unrolled, {b} lines with scan")
```
```text
   3 rounds:    5 lines unrolled, 10 lines with scan
 300 rounds:  302 lines unrolled, 10 lines with scan
```

<div class="lab" data-lab="unroll"></div>

## scan: a loop with a memory

`scan(body, carry, xs)` walks along the first axis of `xs`. The body receives the carry and one slice, and returns the new carry and one output.

<figure class="plate" data-fig="scan"><figcaption><b>scan.</b> The carry travels along the bottom, the outputs are stacked on top. Shapes and types of the carry must stay the same in every round.</figcaption></figure>

```python
import jax, jax.numpy as jnp

def body(balance, payment):
    balance = balance * 1.01 + payment
    return balance, balance                    # new carry, output of this round

final, history = jax.lax.scan(body, 100.0, jnp.array([10.0, 10.0, -50.0, 10.0]))
print(final, history.round(2))
print("what a payment is worth at the end:", jax.grad(lambda p: jax.lax.scan(body, 100.0, p)[0])(jnp.zeros(4)).round(4))
```
```text
84.06441 [111.   122.11  73.33  84.06]
what a payment is worth at the end: [1.0303 1.0201 1.01   1.    ]
```

The second result shows why `scan` is preferred: it can be differentiated in both directions.

The largest use of `scan` today is not over time but over **layers**. The layers of a transformer have the same shape, so their weights can be stacked along a new first axis:

```python
# timed
import time, jax, jax.numpy as jnp

def layer(h, w):
    return h + jnp.tanh(h @ w["a"]) @ w["b"], None

n, d = 48, 64
ws = {k: jax.random.normal(jax.random.key(i), (n, d, d)) / d for i, k in enumerate("ab")}
h = jnp.ones((8, d))

def python_loop(ws, h):
    for i in range(n):
        h, _ = layer(h, jax.tree.map(lambda w: w[i], ws))
    return h.sum()
def with_scan(ws, h):
    return jax.lax.scan(layer, h, ws)[0].sum()

for f in (python_loop, with_scan):
    t = time.perf_counter(); c = jax.jit(jax.grad(f)).lower(ws, h).compile()
    print(f"{f.__name__:12} compiled in {time.perf_counter() - t:5.2f} s")
print("same answer:", jnp.allclose(python_loop(ws, h), with_scan(ws, h), rtol=1e-4))
```
```text
python_loop  compiled in  0.64 s
with_scan    compiled in  0.20 s
same answer: True
```

## cond and while_loop

```python
import jax, jax.numpy as jnp

@jax.jit
def step(x):
    return jax.lax.cond(x.sum() > 0, lambda x: x * 2, lambda x: -x, x)
print(step(jnp.array([1.0, 2.0])), step(jnp.array([-1.0, -2.0])))

@jax.jit
def collatz(n):                    # how many rounds until 1?
    def body(s): n, k = s; return jnp.where(n % 2 == 0, n // 2, 3 * n + 1), k + 1
    return jax.lax.while_loop(lambda s: s[0] != 1, body, (n, 0))[1]
print([int(collatz(n)) for n in (6, 27, 97)])

try:
    jax.grad(lambda x: jax.lax.while_loop(lambda x: x < 10, lambda x: x * 2, x))(1.0)
except ValueError as e:
    print(str(e)[:88])
```
```text
[2. 4.] [1. 2.]
[8, 111, 118]
Reverse-mode differentiation does not work for lax.while_loop or lax.fori_loop with dyna
```

Generating text is a `while_loop`: write a token, look whether it was the end sign, repeat. Its arrays have to be made at full length before the loop starts, since nothing inside a compiled program can grow. That is where the fixed-size KV cache of JAX language models comes from.

## Which one?

| You have | Use | Differentiable in reverse |
| --- | --- | --- |
| A choice that depends on a shape or a setting | Python `if` | yes |
| A cheap choice per element | `jnp.where` | yes |
| Two expensive branches, one of them needed | `lax.cond`, `lax.switch` | yes |
| A few different steps | Python `for` | yes |
| Many equal steps, number known | `lax.scan` | yes |
| Steps until something happens | `lax.while_loop` | no |

<div class="lab" data-lab="which"></div>
