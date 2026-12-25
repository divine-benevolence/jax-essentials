---
title: Arrays that never change
dek: jax.numpy looks like NumPy. The one difference that matters is that an array, once made, is never written to again, and every transformation in this guide depends on it.
sum:
  - "`jax.numpy` copies NumPy's interface. A JAX array adds three things to it: it lives on a device, its shape and type are fixed, and it is **immutable**."
  - "`x.at[i].set(v)` returns a new array. Under `jit` the compiler usually turns it back into a write in place, so the copy costs nothing."
  - "Indexing out of range raises no error. Reads are clamped to the last element and writes are dropped."
  - "Everything is 32 bits unless you ask for 64. Results come back before they are computed; `block_until_ready()` waits for them."
near:
  - { u: "pytorch-essentials/01_tensors", t: "PyTorch: Tensors", w: "Views and strides, the idea that JAX hides from you." }
  - { u: "vectorization/11_array_programming", t: "Vectorization: One call for a million numbers", w: "Why array code is fast in the first place." }
  - { u: "language-modelling/19_data_types_and_precision", t: "Language Modelling: Data types", w: "What float32 and bfloat16 look like inside." }
quiz:
  - { q: "What does `x.at[3].set(0)` do to `x`?", a: "Nothing. It returns a new array that has 0 in place 3. If you do not keep the result, the line has no effect." }
  - { q: "Why does `jnp.arange(5)[10]` give 4 instead of an error?", a: "The code may run on an accelerator, in the middle of a compiled program, where there is no way to raise a Python error. JAX defines the behaviour instead: out-of-range reads are clamped to the last valid index." }
  - { q: "You time `y = jnp.dot(a, b)` and it takes 40 microseconds for a huge matrix. What went wrong?", a: "You measured how long it takes to order the work, not to do it. JAX returns at once and computes in the background. Call `y.block_until_ready()` before you stop the clock." }
ten: |
  Imagine a drawing in pen. You cannot rub anything out. If you want the sun to be red instead of yellow, you take a fresh sheet and copy the drawing with a red sun.

  That sounds like a lot of work. But it has one big advantage: nobody can ever secretly change your drawing. If you gave it to a friend, you know exactly what your friend is looking at. JAX does this with numbers, and because nothing is ever changed behind its back, it is allowed to be very clever about when and where it does the work.
try: "Write the numbers 1 to 5 on a strip of paper. Now follow the rule: no crossing out. Change the 3 into a 9 by making a new strip. Which numbers did you not really need to copy, if you were allowed to cut and tape?"
src: [jax-101, jax-gotchas, jax-async, jax-at, numpy-2]
---

If you know NumPy, you know most of `jax.numpy`. The functions have the same names, the same arguments and the same broadcasting rules.

```python
import jax, jax.numpy as jnp

x = jnp.arange(6.0).reshape(2, 3)
print(x * 10 + jnp.array([1, 2, 3]))
print(x.dtype, x.shape, x.device)
```
```text
[[ 1. 12. 23.]
 [31. 42. 53.]]
float32 (2, 3) cpu:0
```

Three things differ. The array lives on a **device**: here a processor, elsewhere a GPU or TPU. Its type is `float32`, although NumPy would have chosen `float64`. And it cannot be changed.

## Updates return a new array

```python
import jax.numpy as jnp

x = jnp.arange(5)
try:
    x[1] = 100
except TypeError as e:
    print(type(e).__name__, str(e)[:72])

print("set ", x.at[1].set(100))
print("add ", x.at[1].add(100))
print("add ", x.at[jnp.array([0, 1, 1])].add(1), "  the 1 at index 1 was added twice")
print("x   ", x)
```
```text
TypeError JAX arrays are immutable and do not support in-place item assignment. In
set  [  0 100   2   3   4]
add  [  0 101   2   3   4]
add  [1 3 2 3 4]   the 1 at index 1 was added twice
x    [0 1 2 3 4]
```

The `at` notation reads like an assignment and is a function: old array in, new array out. The last update shows a detail that NumPy gets wrong for most people. When an index appears twice, both additions count.

<figure class="plate" data-fig="at"><figcaption><b>One update, seen twice.</b> In your program two arrays exist. In the compiled program the old one is no longer needed, so the compiler writes over it.</figcaption></figure>

Does this waste memory? Outside `jit`, yes: every update copies the array. Inside `jit`, the compiler sees that nobody reads the old array again and writes in place. This is why code with many small updates belongs inside `jit`.

## Out of range is not an error

A compiled program on an accelerator cannot stop and raise a Python exception. JAX therefore defines what happens.

```python
import jax.numpy as jnp

x = jnp.arange(5)
print("read  x[10]        ", x[10])
print("write x.at[10]     ", x.at[10].set(-1))
print("ask for a fill     ", x.at[10].get(mode="fill", fill_value=-1))
```
```text
read  x[10]         4
write x.at[10]      [0 1 2 3 4]
ask for a fill      -1
```

Reads are clamped to the last element, writes are dropped. An index computed one step too far therefore gives a plausible wrong number, not a crash. The [debugging chapter](./11_debugging.md) shows how to turn this into an error.

<div class="lab" data-lab="oob"></div>

## 32 bits unless you ask

JAX was built for neural nets, where 64-bit numbers are waste. A request for `float64` is quietly given `float32` unless you allow it.

```python
import jax, jax.numpy as jnp, warnings

warnings.simplefilter("ignore")                    # JAX warns when it truncates
print(f"{float(jnp.float32(0.1) + 0.2):.17f}", jnp.zeros(1, "float64").dtype)
with jax.enable_x64(True):
    print(f"{float(jnp.float64(0.1) + 0.2):.17f}", jnp.zeros(1, "float64").dtype)

a = jnp.ones(2, jnp.bfloat16)
print((a + 1.5).dtype, (a + jnp.ones(2, jnp.float32)).dtype)
```
```text
0.30000001192092896 float32
0.30000000000000004 float64
bfloat16 float32
```

The last line is **type promotion**. A bare Python number such as `1.5` is *weakly typed*: it adapts to the array. Two arrays of different types meet at the wider one. In mixed-precision code this is how a `bfloat16` computation silently becomes `float32`: somewhere an array, not a number, had the wider type.

## The answer comes later

JAX does not wait. A call hands the work to the device and returns an array that will be filled in.

```python
# timed
import time, jax, jax.numpy as jnp

a = jnp.ones((3000, 3000))
t = time.perf_counter(); b = a @ a; ordered = time.perf_counter() - t
b.block_until_ready(); done = time.perf_counter() - t
print(f"returned after {ordered * 1e3:.1f} ms, finished after {done * 1e3:.0f} ms")
```
```text
returned after 8.7 ms, finished after 208 ms
```

This is **asynchronous dispatch**. Python runs ahead and prepares the next step while the device still computes the current one, so the device is never idle. Printing an array, or turning it into a NumPy array, waits for it.
