---
title: Tracing
dek: JAX does not read your source code. It runs your function once with stand-ins for the arrays, writes down every operation they meet, and works with that list from then on.
sum:
  - "Tracing calls your Python function with **tracers**: objects that know a shape and a type but hold no numbers."
  - "The result is a **jaxpr**, a short typed list of primitive operations. `jit`, `grad` and `vmap` all work on this list, never on your Python."
  - "Python side effects happen while tracing, once. `print`, appending to a list, or reading a global are not in the jaxpr."
  - "Anything that needs an actual number, such as `if x > 0`, fails while tracing. Anything that needs only the shape works."
near:
  - { u: "pytorch-essentials/02_autograd", t: "PyTorch: Autograd, the tape", w: "PyTorch records too, but every time, and with real numbers." }
  - { u: "inference/11_compiler_stack", t: "Inference: The compiler stack", w: "Where graphs like this one go next." }
  - { u: "programming/", t: "Programming", w: "Functions, closures and side effects in Python itself." }
quiz:
  - { q: "A function decorated with `jit` contains `print(x)`. You call it five times. How often does it print, and what?", a: "Once, during the first call, and it prints a tracer such as `JitTracer(float32[3])` instead of numbers. The later calls run the compiled program, in which there is no print. Use `jax.debug.print` to print values." }
  - { q: "Why does `if x.shape[0] > 3:` work under tracing when `if x[0] > 3:` does not?", a: "A shape is an ordinary Python tuple and is known while tracing. The value `x[0]` is only known when the program runs." }
  - { q: "Two calls with shapes (3,) and (4,): one jaxpr or two?", a: "Two. Shapes are part of the types in the jaxpr." }
ten: |
  A dance teacher wants to write down a dance. She asks one child to go through all the steps, and she notes them: two steps left, turn, jump. It does not matter which child it is. She only needs to know that it has two feet.

  Afterwards the notes are enough. She can give them to a hundred children, or read them backwards, or make the dance shorter. JAX does this with your calculation. It lets a pretend number walk through once and writes down every step.
try: "Ask someone to think of a number without telling you. Give them steps: add 4, double it, take away 8. You never learn the number, but you can still write down the steps. Can you find a shorter list of steps that always gives the same answer?"
src: [jax-101, jax-jaxpr, jax-paper, autodidax, jax-errors]
---

Every transformation in JAX starts in the same way: your function is called with stand-ins.

```python
import jax, jax.numpy as jnp

def f(x):
    print("Python is running, x =", x)
    y = jnp.tanh(x)
    return jnp.sum(y * y)

print(jax.make_jaxpr(f)(jnp.ones(3)))
```
```text
Python is running, x = JitTracer(float32[3])
{ lambda ; a:f32[3]. let
    b:f32[3] = tanh a
    c:f32[3] = mul b b
    d:f32[] = reduce_sum[axes=(0,) out_sharding=None] c
  in (d,) }
```

Your `print` ran, and what it printed is not an array. It is a **tracer**: something that behaves like a `float32` array with 3 elements but contains no numbers. Every operation that touches the tracer is written down. The result is the **jaxpr**, the JAX expression.

## Reading a jaxpr

<figure class="plate" data-fig="jaxpr"><figcaption><b>One line per operation.</b> Name and type of the result, then the primitive with its fixed parameters in brackets, then its inputs.</figcaption></figure>

The language is small. There are no loops over elements, no classes and no Python left. There are only about two hundred kinds of **primitive**, and every function in `jax.numpy` is made of them. Each primitive knows a few things about itself: what shape comes out, how to compute it, how to differentiate it, how to run it on a batch. That is the whole trick. If every step can be transformed, any list of steps can be.

<div class="lab" data-lab="trace"></div>

## What tracing cannot see

The tracer walks through your code once. Whatever Python does along the way, it does once.

```python
import jax, jax.numpy as jnp

log = []
scale = 2.0

@jax.jit
def f(x):
    log.append("called")
    return x * scale

print(f(jnp.ones(2)), len(log))
scale = 100.0
print(f(jnp.ones(2)), len(log))
```
```text
[2. 2.] 1
[2. 2.] 1
```

The second call did not run your Python at all, so `log` did not grow, and the new value of `scale` was never read. The old one had been woven into the program as a constant.

This is the reason behind JAX's most repeated advice: write **pure functions**. A pure function uses only its arguments and has no effect except its result. For such a function, one walk really does say everything.

## When a number is needed

```python
import jax, jax.numpy as jnp

@jax.jit
def relu(x):
    if x > 0:
        return x
    return 0.0

try:
    relu(1.0)
except jax.errors.TracerBoolConversionError as e:
    print(str(e).splitlines()[0])

@jax.jit
def fine(x):
    if x.shape[0] > 2:             # a shape is known while tracing
        x = x[:2]
    return jnp.where(x > 0, x, 0)  # both sides are computed, one is kept
print(fine(jnp.array([-1.0, 5.0, 7.0])))
```
```text
Attempted boolean conversion of traced array with shape bool[].
[0. 5.]
```

`if` needs a definite yes or no, and a tracer has none to give. There are three ways out: decide on something static such as a shape, compute both sides with `jnp.where`, or use the structured forms of [chapter 7](./07_control_flow.md).

<div class="lab" data-lab="static"></div>

<div class="note" markdown="1">
**A look at the types only.** `jax.eval_shape(f, x)` traces without computing anything. It answers "what would come out of this 70-billion-parameter model?" in a fraction of a second on a laptop.
</div>
