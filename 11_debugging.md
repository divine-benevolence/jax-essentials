---
title: Debugging
dek: Most JAX errors are one of six, and each says exactly which rule was broken. The silent mistakes are fewer and worse. Here are the switches that make them loud.
sum:
  - "`jax.debug.print` and `jax.debug.callback` work inside compiled code. Python's `print` shows tracers."
  - "`jax.disable_jit()` runs everything step by step, so that a normal debugger works."
  - "`jax.debug_nans(True)` stops at the operation that produced the first `nan`."
  - "The silent four: reused keys, out-of-range indexes, frozen globals, and constant recompilation. Each has a switch."
near:
  - { u: "training/14_debugging_training", t: "Training: Debugging a run", w: "When the code is right and the model still does not learn." }
  - { u: "quantization/47_debugging_playbook", t: "Quantization: Debugging playbook", w: "Finding the layer that broke after quantization." }
quiz:
  - { q: "What does `ConcretizationTypeError` tell you?", a: "Something needed the actual value of an array while tracing, for example as a shape or a loop bound. Make it a static argument, or restructure so that a shape is enough." }
  - { q: "`UnexpectedTracerError` appears long after the function has finished. How?", a: "The function stored a tracer somewhere outside, for example in a list or as `self.x`. The tracer outlived its trace, and later somebody used it. Return the value instead." }
  - { q: "Loss becomes `nan` at step 3,000. What do you do?", a: "Load the last good checkpoint, turn on `jax.debug_nans(True)` and run the failing step. JAX repeats it operation by operation and names the one that failed." }
ten: |
  If you make a mistake in a letter, someone may read it and say: this word is wrong. That is a kind mistake. An unkind mistake is a letter without any wrong word that goes to the wrong house.

  JAX tells you the kind mistakes at once, in long sentences. For the unkind ones there are special lamps that you can switch on. They make everything slower, so you only use them while you are searching.
try: "Write a note with instructions and hide one mistake in it that nobody can see from the words alone, such as left instead of right. Let someone follow it. How did they notice, and how late?"
src: [jax-errors, jax-debugging, jax-gotchas, jax-changelog]
---

## Looking inside a compiled function

```python
import jax, jax.numpy as jnp

@jax.jit
def f(x):
    y = jnp.log(x)
    print("print:          ", y)
    jax.debug.print("jax.debug.print: {y}, smallest {m:.2f}", y=y, m=y.min())
    return y.sum()

f(jnp.array([1.0, 2.0])); f(jnp.array([3.0, 4.0]))
```
```text
print:           JitTracer(float32[2])
jax.debug.print: [0.        0.6931472], smallest 0.00
jax.debug.print: [1.0986123 1.3862944], smallest 1.10
```

`print` ran once and saw a tracer. `jax.debug.print` became part of the program and runs each time, on the device, under `jit`, `vmap` and `grad` alike.

## The first nan

```python
import jax, jax.numpy as jnp

def loss(x): return jnp.sum(jnp.sqrt(x - 1.0))

print(jax.jit(loss)(jnp.array([2.0, 0.5])))
with jax.debug_nans(True):
    try:
        jax.jit(loss)(jnp.array([2.0, 0.5]))
    except FloatingPointError as e:
        print(e)
```
```text
nan
Invalid nan value encountered in the output of a jax.jit function. Calling the de-optimized version.
Invalid nan value encountered in the output of a jax.jit function. Calling the de-optimized version.
invalid value (nan) encountered in sqrt
```

With the switch on, a `nan` in the result makes JAX run the function again without compiling, operation by operation, until it finds the culprit: `sqrt`.

## Six errors and what they want

<figure class="plate" data-fig="errors"><figcaption><b>Where each error comes from.</b> Five of the six are about the border between tracing and running.</figcaption></figure>

| Error | You did | Do instead |
| --- | --- | --- |
| `TracerBoolConversionError` | `if x > 0:` on a traced value | `jnp.where`, `lax.cond` |
| `ConcretizationTypeError` | used a value as a shape, or in `range()` | `static_argnums`, or a fixed maximum |
| `TracerIntegerConversionError` | indexed a Python list with a traced integer | make the list an array |
| `NonConcreteBooleanIndexError` | `x[x > 0]`, whose size depends on data | `jnp.where(mask, x, 0)`, or `size=` in `jnp.nonzero` |
| `UnexpectedTracerError` | stored a tracer outside the function | return the value |
| `KeyReuseError` | drew twice from one key | `jax.random.split` |

<div class="lab" data-lab="errs"></div>

## Mistakes that raise nothing

```python
import jax, jax.numpy as jnp
from jax.experimental import checkify

@jax.jit
def pick(table, i):
    return table[i]
print("silently clamped:", pick(jnp.arange(5), 7))

checked = checkify.checkify(pick, errors=checkify.index_checks)
err, value = checked(jnp.arange(5), 7)
print(err.get().splitlines()[0])
```
```text
silently clamped: 4
out-of-bounds indexing for array of shape (5,): index 7 is out of bounds for axis 0 with size 5.
```

`checkify` rewrites a function so that it carries an error value along with its result. It can check indexes, divisions and `nan`, and conditions of your own with `checkify.check`.

| Silent mistake | What you see | Switch |
| --- | --- | --- |
| Key used twice | results slightly too good or too bad | `jax.debug_key_reuse(True)` |
| Index out of range | plausible wrong numbers | `checkify.index_checks` |
| Tracer leaks | an odd error much later | `jax.checking_leaks()` |
| Compiled again at every step | everything is slow | `jax.explain_cache_misses()`, `jax.log_compiles()` |
| Types drift to 64 or 32 bits | memory, small differences | `jax.numpy_dtype_promotion("strict")` |
| Copies between host and device | slow, and hard to see | `jax.transfer_guard("disallow")` |

## Step by step

```python
import jax, jax.numpy as jnp

@jax.jit
def f(x):
    y = x * 2
    print("y is", y)            # a breakpoint() here would show numbers, too
    return y + 1

with jax.disable_jit():
    f(jnp.array([1.0, 2.0]))
```
```text
y is [2. 4.]
```

When you need to stop in the middle of a compiled function on the real device, `jax.debug.breakpoint()` opens a small prompt there.
