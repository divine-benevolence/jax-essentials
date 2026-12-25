---
title: Randomness
dek: There is no hidden random state. You hold a key, you split it, and the same key always gives the same numbers, on one device or on a thousand.
sum:
  - "`jax.random` functions are pure: the key is an argument, and the same key gives the same numbers."
  - "Never use a key twice. Split it, or derive one per step with `jax.random.fold_in(key, step)`."
  - "Reusing a key gives numbers that are identical, not merely similar. `jax.debug_key_reuse` turns it into an error."
  - "Keys make random numbers reproducible across `vmap`, across restarts and across devices."
near:
  - { u: "training/36_hyperparameters_and_reproducibility", t: "Training: Reproducibility", w: "What else has to be fixed besides the seed." }
  - { u: "pytorch-essentials/17_debugging", t: "PyTorch: Debugging", w: "Bugs that come from a global random state." }
quiz:
  - { q: "You draw weights for layer 1 and layer 2 with the same key and shape. What is wrong?", a: "Both layers get identical weights. Split the key first and give each layer its own." }
  - { q: "Training stops at step 5,000 and you restart from a checkpoint. How do you get the same dropout masks as without the stop?", a: "Compute the key of each step from the step number: `jax.random.fold_in(base_key, step)`. Then there is no random state to save." }
  - { q: "Why can this not be a global generator as in NumPy?", a: "A traced function runs its Python once, so a hidden state would be read once and frozen. And when many devices draw numbers in parallel, a shared state would force them into an order." }
ten: |
  Most dice are different every time. JAX uses a magic book instead. You open it at a page number, and there is a long list of mixed-up numbers. If you open the same page tomorrow, the same list is there.

  So you must not use the same page for two different games, or both games go exactly the same way. When you need more pages, the book has a rule: from one page number you can make two new ones that nobody else has.
try: "Agree with a friend on a book, a page and a line. Both of you separately take the first letter of each word as your secret code. Do you have the same code? What if one of you takes the next page?"
src: [jax-random, jax-prng-design, threefry, jax-errors]
---

```python
import jax

key = jax.random.key(0)
print(jax.random.normal(key, (3,)))
print(jax.random.normal(key, (3,)), " same key, same numbers")

key, sub = jax.random.split(key)
print(jax.random.normal(sub, (3,)), " a new key")
```
```text
[ 1.6226422   2.0252647  -0.43359435]
[ 1.6226422   2.0252647  -0.43359435]  same key, same numbers
[-2.4424562  -2.0356805   0.20554423]  a new key
```

NumPy keeps a generator in the background, and each call moves it on. A traced function cannot work that way: it runs once in Python, and the hidden state would be frozen into the program. So JAX passes the state openly.

## Split, never reuse

<figure class="plate" data-fig="keys"><figcaption><b>Keys form a tree.</b> Use each leaf once. A key that has been split should not be used to draw numbers any more.</figcaption></figure>

<div class="lab" data-lab="keys"></div>

The dangerous mistake is reuse, because nothing looks wrong:

```python
import jax, jax.numpy as jnp

key = jax.random.key(1)
noise, dropout = jax.random.normal(key, (5,)), jax.random.normal(key, (5,))
print("correlation of two 'independent' draws:", jnp.corrcoef(noise, dropout)[0, 1])

with jax.debug_key_reuse(True):
    try:
        jax.random.normal(key); jax.random.normal(key)
    except jax.errors.KeyReuseError as e:
        print("KeyReuseError:", str(e).splitlines()[0])
```
```text
correlation of two 'independent' draws: 0.99999994
KeyReuseError: Previously-consumed key passed to jit-compiled function at index 0
```

Turn `debug_key_reuse` on in your tests.

## One key per step, one per example

In a training loop you do not have to carry a key along. Derive it:

```python
import jax, jax.numpy as jnp

base = jax.random.key(42)

def dropout(key, x, rate=0.5):
    keep = jax.random.bernoulli(key, 1 - rate, x.shape)
    return jnp.where(keep, x / (1 - rate), 0.0)

for step in (0, 1, 5000):
    k = jax.random.fold_in(base, step)
    per_example = jax.random.split(k, 2)                      # one key for each of two rows
    print(step, jax.vmap(dropout)(per_example, jnp.ones((2, 6))).tolist())
```
```text
0 [[2.0, 0.0, 2.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0, 0.0, 2.0]]
1 [[2.0, 0.0, 0.0, 2.0, 2.0, 2.0], [2.0, 0.0, 2.0, 0.0, 2.0, 2.0]]
5000 [[2.0, 2.0, 2.0, 0.0, 2.0, 2.0], [0.0, 2.0, 0.0, 0.0, 2.0, 0.0]]
```

Step 5,000 gives the same mask whether you arrive there directly or by way of a crash and a restart. Under the hood the generator is **Threefry**, a counter-based design: each number is computed from the key and its position, never from the number before it. That is why a thousand devices can each produce their part of one large random array without talking to each other.
