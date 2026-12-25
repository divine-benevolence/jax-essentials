---
title: XLA and StableHLO
dek: The jaxpr is JAX's own language. On its way to the machine it becomes StableHLO, then optimized HLO, then machine code. Each stage can be printed, and reading them answers most performance questions.
sum:
  - "Stages: Python, jaxpr, **StableHLO**, optimized **HLO**, machine code. `lower()` and `compile()` stop at each."
  - "**Fusion** is the most valuable optimization: many operations become one loop, so memory is read once."
  - "Compiled objects report their cost: `cost_analysis()` for operations and bytes, `memory_analysis()` for buffers."
  - "Shapes are fixed in the program. This lets XLA plan all memory in advance, and it is why a new shape means a new compilation."
near:
  - { u: "export/", t: "Export: Lowering a model", w: "The same descent for models that leave their framework." }
  - { u: "inference/11_compiler_stack", t: "Inference: The compiler stack", w: "XLA beside TVM, TensorRT and the others." }
  - { u: "chips/16_tpus_and_systolic_arrays", t: "Chips: TPUs", w: "The machine that XLA was written for." }
quiz:
  - { q: "The jaxpr has twelve lines and the compiled program one. Where did the others go?", a: "Into one fusion. The compiler merged the operations into a single loop, whose body still contains them." }
  - { q: "Why does XLA want fixed shapes?", a: "It decides at compile time where each buffer lives and which ones share memory, how loops are split over cores, and how data is laid out. All of that depends on sizes." }
  - { q: "What is the difference between HLO and StableHLO?", a: "HLO is XLA's internal language and may change any day. StableHLO is a dialect with versions and compatibility promises, meant for storing programs and passing them between tools." }
ten: |
  You tell your robot: fetch me a sandwich. The robot turns this into a list: go to the kitchen, open the bread bin, take two slices. Then it makes a better list: on the way to the bread bin I pass the fridge, so I take the cheese along. In the end the list says which motor turns, and how far.

  Every list means the same thing. Each one is a bit further from you and a bit closer to the motors. If your sandwich takes too long, you can read the lists and find the place where the robot walks twice.
try: "Write 'make tea' as three lists: one for a friend, one for a little child, one for a robot that knows only 'arm up', 'arm down', 'grip', 'let go'. How much longer is each one than the one before?"
src: [xla-arch, stablehlo-spec, jax-aot, openxla, xla-ops]
---

<figure class="plate" data-fig="stages"><figcaption><b>Five stages.</b> The names on the right are the calls that stop there and let you look.</figcaption></figure>

```python
import jax, jax.numpy as jnp

def f(w, x):
    return jnp.sum(jnp.tanh(w * x) ** 2)

lowered = jax.jit(f).lower(jnp.ones(3), jnp.ones(3))
print(lowered.as_text())
```
```text
module @jit_f attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> (tensor<f32> {jax.result_info = "result"}) {
    %0 = stablehlo.multiply %arg0, %arg1 : tensor<3xf32>
    %1 = stablehlo.tanh %0 : tensor<3xf32>
    %2 = stablehlo.multiply %1, %1 : tensor<3xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %3 = stablehlo.reduce(%2 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
    return %3 : tensor<f32>
  }
}
```

This is **StableHLO**, written in the syntax of the MLIR compiler framework. Every value has a tensor type with fixed sizes. It is still a list of whole-array operations, much like the jaxpr, but no longer tied to JAX: PyTorch/XLA and TensorFlow produce the same language.

## After the compiler

```python
import jax, jax.numpy as jnp, re

def f(w, x):
    return jnp.sum(jnp.tanh(w * x) ** 2)

compiled = jax.jit(f).lower(jnp.ones(3), jnp.ones(3)).compile()
text = re.sub(r", metadata=\{[^}]*\}|, backend_config=.*", "", compiled.as_text())
print(text[text.index("%fused_computation"):].strip())
```
```text
%fused_computation (param_0.4: f32[3], param_1.2: f32[3]) -> f32[] {
  %param_0.4 = f32[3]{0} parameter(0)
  %param_1.2 = f32[3]{0} parameter(1)
  %mul.0 = f32[3]{0} multiply(%param_0.4, %param_1.2)
  %tanh.0 = f32[3]{0} tanh(%mul.0)
  %integer_pow.0 = f32[3]{0} multiply(%tanh.0, %tanh.0)
  %constant.0 = f32[] constant(0)
  ROOT %reduce_sum.0 = f32[] reduce(%integer_pow.0, %constant.0), dimensions={0}, to_apply=%region_0.1
}

ENTRY %main.2 (w.1: f32[3], x.1: f32[3]) -> f32[] {
  %w.1 = f32[3]{0} parameter(0)
  %x.1 = f32[3]{0} parameter(1)
  ROOT %multiply_reduce_fusion = f32[] fusion(%w.1, %x.1), kind=kLoop, calls=%fused_computation
}
```

Three elementwise operations and a sum have become one **fusion**. The computation at the top is its body, the `ENTRY` at the bottom only calls it. In machine terms: one loop that reads `w[i]` and `x[i]`, does everything to them while they are in a register, and moves on.

<div class="lab" data-lab="fuse"></div>

## What will it cost?

```python
import jax, jax.numpy as jnp

def mlp(w1, w2, x):
    return jnp.sum(jax.nn.relu(x @ w1) @ w2)

s = lambda *shape: jax.ShapeDtypeStruct(shape, jnp.float32)      # shapes only, no data
c = jax.jit(jax.grad(mlp)).lower(s(1024, 4096), s(4096, 1024), s(256, 1024)).compile()
cost, mem = c.cost_analysis(), c.memory_analysis()
print(f"operations {cost['flops'] / 1e9:.2f} billion")
print(f"arguments  {mem.argument_size_in_bytes / 2**20:.1f} MiB, results {mem.output_size_in_bytes / 2**20:.1f} MiB, scratch {mem.temp_size_in_bytes / 2**20:.1f} MiB")
```
```text
operations 6.44 billion
arguments  33.0 MiB, results 16.0 MiB, scratch 5.0 MiB
```

No array was made. You can ask on a laptop whether a training step will fit on a device with 32 GB, as long as you compile for a similar target. The arithmetic checks out by hand: a matrix product of 256 × 1024 × 4096 needs 2.15 billion operations, and this forward and backward pass contains three of that size.

## Reading a slow program

1. **Look for many small fusions** where you expected one. Something stands between them: a transpose, a reshape that changes the layout, a value used in two places.
2. **Look for `transpose` and `copy`.** They move data without computing.
3. **Look for `f32` where you wanted `bf16`.** One `convert` marks the place where the type went wrong.
4. **On several devices, look for `all-gather`, `all-reduce` and `collective-permute`.** Those are the messages, and [chapter 15](./15_sharding.md) is about them.

<div class="deeper" markdown="1">
**Under XLA.** On processors and NVIDIA GPUs XLA emits LLVM IR, and calls libraries for the big matrix products: YNNPACK and oneDNN on processors, cuBLAS and cuDNN on GPUs. On TPUs a closed compiler, delivered as `libtpu`, does the last step. All of them sit behind one interface called PJRT, through which other vendors plug in their chips.
</div>
