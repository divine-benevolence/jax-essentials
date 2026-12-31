---
title: Your own kernels
dek: When XLA's own code is not good enough for the one operation that takes 80 percent of the time, you can write that operation yourself and keep the rest of JAX.
sum:
  - "First try to help XLA: other shapes, `scan`, `dot_general`, a fused library function. Most custom kernels turn out to be unnecessary."
  - "**Pallas** lets you write a kernel in Python that works on blocks in fast memory. It targets TPUs and NVIDIA GPUs, and an interpreter runs it anywhere."
  - "The **FFI** calls compiled C++ or CUDA code from inside a jitted program."
  - "A custom kernel has no derivative and no batching rule of its own. Add `custom_vjp` where you need them."
near:
  - { u: "nvidia/03_cuda_programming", t: "NVIDIA: CUDA programming", w: "What a kernel looks like one level lower." }
  - { u: "vectorization/16_matrix_engines", t: "Vectorization: From a row to a square", w: "The hardware these kernels feed." }
  - { u: "quantization/41_quantized_kernels", t: "Quantization: Quantized kernels", w: "The most common reason to write one." }
quiz:
  - { q: "What does a Pallas kernel do that `jit` does not do for you?", a: "You decide which block sits in fast memory at which moment, and what is read and written next. `jit` leaves that to the compiler." }
  - { q: "Why does fast memory have to be managed in blocks?", a: "It is small. A matrix does not fit, but a tile of it does, and if the tiles are chosen well, each is used many times before it is replaced." }
  - { q: "You wrap a CUDA function with the FFI. What will `jax.grad` say?", a: "That the call cannot be differentiated. JAX cannot see inside. Give it a rule with `jax.custom_vjp`, for example another FFI call that computes the derivative." }
ten: |
  You bake with a small worktop and a big cupboard. Everything you need is in the cupboard, but walking there takes time. So you fetch flour and eggs for one cake, bake it, clear up, fetch the next.

  A clever baker plans what stands on the worktop, so that she walks as little as possible. Usually the kitchen does this by itself. Only for the one cake that you bake a thousand times a day do you think about each walk.
try: "Do a jigsaw with only a tray to work on, while all the pieces lie in the next room. You may carry ten at a time. How do you choose the ten?"
src: [jax-pallas, jax-ffi, jax-changelog, flash-attention, jax-scaling-book]
---

## The two memories

<figure class="plate" data-fig="hier"><figcaption><b>What a kernel manages.</b> Large memory is slow, fast memory is small. The figures are for one TPU7x chip, from the scaling book by the JAX team, and are rounded.</figcaption></figure>

A kernel is a loop over blocks: copy a block into fast memory, compute on it, copy the result back. On TPUs all three happen at the same time for different blocks, like a bucket chain.

<details class="walk" id="walk-gemm" data-walk="sys/gemm"><summary>Tiled matrix product: finish a block while it is in the cache</summary></details>

## Pallas

The kernel is a Python function that receives references to blocks. Reading and writing with `[...]` moves data between references and values. `BlockSpec` says which block belongs to which step of the grid.

```python
import jax, jax.numpy as jnp
import jax.pallas as pl

def scale_add(x_ref, y_ref, out_ref):
    out_ref[...] = 2.0 * x_ref[...] + y_ref[...]          # one block of 4 rows

def run(x, y, block=4):
    rows = lambda i: (i, 0)                                # step i of the grid works on block i
    spec = pl.BlockSpec((block, x.shape[1]), rows)
    return pl.pallas_call(scale_add, grid=(x.shape[0] // block,), in_specs=[spec, spec], out_specs=spec,
                          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), interpret=True)(x, y)

x, y = jnp.arange(32.0).reshape(8, 4), jnp.ones((8, 4))
print(jnp.array_equal(run(x, y), 2 * x + y))
```
```text
True
```

`interpret=True` runs the kernel step by step on an ordinary processor. That is how you develop and test it. On a TPU you leave it out and the same code is compiled for the matrix unit.

<div class="lab" data-lab="tile"></div>

Since version 0.12.1 Pallas lives at `jax.pallas`. The older Triton backend for GPUs is gone from 0.12.2; on GPUs, Pallas now uses its Mosaic GPU backend, which wants a rather new card.

## The foreign function interface

Code that already exists in C++ or CUDA can be called from a compiled program without a trip through Python.

```python
# no-run
import ctypes, jax
lib = ctypes.cdll.LoadLibrary("./librms_norm.so")                      # compiled against jax.ffi.include_dir()
jax.ffi.register_ffi_target("rms_norm", jax.ffi.pycapsule(lib.RmsNorm), platform="cpu")

@jax.jit
def rms_norm(x, eps=1e-6):
    return jax.ffi.ffi_call("rms_norm", jax.ShapeDtypeStruct(x.shape, x.dtype), vmap_method="broadcast_all")(x, eps=eps)
```

If speed does not matter, for example to call SciPy or a simulator, a **callback** is simpler. The compiled program stops, Python runs, the program goes on:

```python
import jax, jax.numpy as jnp, numpy as np

@jax.jit
def median_filter(x):
    slow = lambda x: np.median(np.lib.stride_tricks.sliding_window_view(np.asarray(x), 3), axis=1).astype("float32")
    return jax.pure_callback(slow, jax.ShapeDtypeStruct((x.shape[0] - 2,), jnp.float32), x)

print(median_filter(jnp.array([1.0, 9.0, 2.0, 3.0, 50.0, 4.0])))
```
```text
[2. 3. 3. 4.]
```

## Before you write one

1. **Profile.** Is it really one operation that costs the time?
2. **Look for an existing kernel.** `jax.nn.dot_product_attention(..., implementation="cudnn")` already calls FlashAttention on NVIDIA cards.
3. **Try other shapes.** A batch size that is a multiple of 8 or 128 can change more than any kernel.
4. **Keep the simple version** and test the kernel against it, on random inputs, at every change.
