---
title: Precision
dek: Fewer bits per number mean less memory, less traffic and more arithmetic per second. JAX has every small format as an ordinary dtype, and leaves the scaling to you.
sum:
  - "`bfloat16` is the default for training and serving: the range of `float32`, between two and three decimal digits, half the memory."
  - "In a matrix product, choose the type of the **inputs** and the type of the **accumulator** separately. Adding up in 32 bits costs little and saves the result."
  - "8-bit integers need a **scale**. With one scale per row and column, the int8 product of two random matrices is off by about 1 percent; with 4 bits by 18 percent."
  - "JAX has dtypes down to `int1`, and since 0.12.2 a contraction that takes block scales directly."
near:
  - { u: "quantization/03_the_quantization_formula", t: "Quantization: The formula", w: "Scale and zero point, derived." }
  - { u: "quantization/29_fp8_and_fp4", t: "Quantization: FP8 and FP4", w: "The small floating-point formats in depth." }
  - { u: "training/34_low_precision_training", t: "Training: Low-precision training", w: "Using them while the weights still move." }
  - { u: "hardware/11_fixed_point", t: "Hardware: Fixed point", w: "The same arithmetic seen from inside the chip." }
quiz:
  - { q: "Why is `bfloat16` preferred to `float16` for training, although it has fewer precise digits?", a: "It has the exponent of `float32`, so gradients neither overflow nor vanish and no loss scaling is needed. `float16` ends at 65,504." }
  - { q: "An int8 × int8 product is stored in 16 bits. Why is the accumulator 32 bits?", a: "Because many products are added. Each can reach 16,129, and a few of them already exceed 32,767, the largest 16-bit integer." }
  - { q: "What does `preferred_element_type` do?", a: "It asks for a result type wider than the inputs. The hardware can then multiply small numbers and keep the sum in full precision, instead of rounding after each addition." }
ten: |
  You measure your desk with a ruler: 119.7 centimetres. Your friend asks how long it is, and you say: about a metre twenty. For carrying it through the door that is good enough, and it is much quicker to say.

  But if you glue a hundred boards together and call each one "about" something, the small errors add up. So measure each board roughly if you like, but keep the running total exactly.
try: "Take ten things from your pencil case. Estimate each length to a whole centimetre and add the estimates. Then lay them in a row and measure. How far off were you? Were some errors positive and some negative?"
src: [jax-dtypes, jax-changelog, ml-dtypes, bf16-paper, fp8-paper, ocp-mx]
---

```python
import jax.numpy as jnp

print("type              bytes   largest      step after 1")
for name in ("float32", "float16", "bfloat16", "float8_e5m2", "float8_e4m3fn", "float4_e2m1fn"):
    t = getattr(jnp, name); i = jnp.finfo(t)
    print(f"{name:16} {i.bits / 8:5}   {float(i.max):10.4g}   {float(i.eps):.4g}")
```
```text
type              bytes   largest      step after 1
float32            4.0    3.403e+38   1.192e-07
float16            2.0     6.55e+04   0.0009766
bfloat16           2.0     3.39e+38   0.007812
float8_e5m2        1.0    5.734e+04   0.25
float8_e4m3fn      1.0          448   0.125
float4_e2m1fn      0.5            6   0.5
```

A floating-point number spends its bits on two things: the exponent gives **range**, the mantissa gives **precision**. `bfloat16` is `float32` with most of the mantissa cut off. The 8-bit formats come as a pair: one with more range (`e5m2`), one with more precision (`e4m3`). The 4-bit format has eight values from 0 to 6, and their negatives.

<div class="lab" data-lab="round"></div>

## Inputs small, sum large

```python
import jax, jax.numpy as jnp

key = jax.random.key(0)
a, b = jax.random.uniform(key, (1, 4096)), jax.random.uniform(jax.random.key(1), (4096, 1))
exact = (a @ b)[0, 0]
a16, b16 = a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)

wide = jnp.matmul(a16, b16, preferred_element_type=jnp.float32)[0, 0]
one_by_one = jax.lax.scan(lambda s, p: (s + p, None), jnp.bfloat16(0), a16[0] * b16[:, 0])[0]
print(f"exact {exact:.1f}   sum kept in float32 {wide:.1f}   sum kept in bfloat16 {float(one_by_one):.1f}")
```
```text
exact 1000.5   sum kept in float32 1000.5   sum kept in bfloat16 256.0
```

With the running total in `bfloat16`, the sum gets stuck. At 256 the distance between neighbouring numbers is 2, so adding 0.3 changes nothing. All accelerators therefore accumulate in 32 bits, and `preferred_element_type` asks for it.

## int8 by hand

Integers have no exponent, so you carry the scale yourself. This is a **symmetric** scheme with one scale per row of `a` and one per column of `b`:

```python
import jax, jax.numpy as jnp

def quantize(x, axis, bits=8):
    top = 2 ** (bits - 1) - 1
    scale = jnp.max(jnp.abs(x), axis=axis, keepdims=True) / top
    return jnp.clip(jnp.round(x / scale), -top, top).astype(jnp.int8), scale

def matmul_quantized(a, b, bits):
    qa, sa = quantize(a, 1, bits); qb, sb = quantize(b, 0, bits)
    return jnp.matmul(qa, qb, preferred_element_type=jnp.int32) * sa * sb       # integers inside, two scales outside

a, b = jax.random.normal(jax.random.key(0), (256, 256)), jax.random.normal(jax.random.key(1), (256, 256))
exact = a @ b
error = lambda y: float(jnp.linalg.norm(y - exact) / jnp.linalg.norm(exact))
for bits in (8, 6, 4):
    print(f"{bits} bits: relative error {error(matmul_quantized(a, b, bits)):.4f}")
print("bfloat16:", round(error(jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)), 4))
```
```text
8 bits: relative error 0.0097
6 bits: relative error 0.0400
4 bits: relative error 0.1774
bfloat16: 0.0023
```

<figure class="plate" data-fig="prec"><figcaption><b>The price of fewer bits</b>, for one product of two random 256 × 256 matrices, recorded on the machine that built this page. A net tolerates more than this suggests, because its later layers average much of the error away.</figcaption></figure>

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

## Formats that carry their own scale

The newest accelerators work on **blocks**: 32 numbers of 4 bits that share one 8-bit scale. The OCP standard calls this format MXFP4. JAX offers it through `jax.nn.scaled_dot_general` with the configuration `"mxfp4"`, and version 0.12.2 added `jax.lax.dot_general_ext`, whose `BlockScaling` argument passes the scales to the hardware. On chips without support both fall back to ordinary arithmetic, so the code runs everywhere and is fast in a few places.

<div class="note" markdown="1">
**You rarely write this yourself.** For models there are libraries: Qwix quantizes Flax and other JAX models for training and serving, and [Quantization](https://divine-benevolence.github.io/quantization/) explains the methods that choose the scales well.
</div>

<details class="walk" id="walk-fp4" data-walk="qat/fp4"><summary>Block-scaled FP4: MXFP4 and NVFP4</summary></details>
