---
title: Export and serving
dek: A trained function can leave Python. jax.export writes it as versioned StableHLO, with free batch sizes if you want, and other programs can load it months later.
sum:
  - "`jax.export.export(jax.jit(f))(shapes)` gives an object that can be saved, loaded and called without the original code."
  - "Symbolic dimensions such as `'batch, 64'` leave sizes open. The program is specialized when the size is known."
  - "The weights are not included unless your function closes over them. Usually you ship weights and program separately."
  - "The promise covers six months: a newer JAX can read files that old, and a JAX up to three weeks older than the one that wrote the file can read it too. For longer storage keep the source code and the weights."
near:
  - { u: "export/", t: "Export", w: "The whole subject: formats, runtimes and devices, for models from any framework." }
  - { u: "inference/09_serving_and_middleware", t: "Inference: Serving", w: "What happens around the model." }
  - { u: "pytorch-essentials/18_deployment", t: "PyTorch: Out of the notebook", w: "torch.export, the counterpart." }
quiz:
  - { q: "Why export `lambda params, x:` instead of a function with the weights inside?", a: "Weights inside the function become constants in the program. The file is as large as the model, and new weights need a new export. As an argument they stay separate." }
  - { q: "The program was exported on a processor and should run on a GPU. What do you have to do?", a: "Name the platforms at export: `export(f, platforms=['cpu', 'cuda'])`. By default a file is only accepted on the platform where it was made." }
  - { q: "Why does an exported function not support `grad` by default?", a: "Derivatives have to be prepared before the source is gone. Ask for them with `serialize(vjp_order=1)`, which stores the backward pass in the file too." }
ten: |
  You have invented a game, and only you know how it goes. As long as you are there, everything works. When you move away, your friends can only play if you have written the rules down.

  Exporting is writing down the rules, so clearly that somebody can play who has never met you. You may leave blanks, such as "for any number of players". And you should write the date on it, because words change over the years.
try: "Write down the rules of a game you made up. Give them to someone and say nothing at all. What was missing?"
src: [jax-export, stablehlo-compat, jax-changelog, openxla, orbax-export]
---

```python
import pathlib, jax, jax.numpy as jnp
from jax import export
import digits as D

params = D.train(D.init(jax.random.key(42)), epochs=5)
shapes = jax.tree.map(lambda p: jax.ShapeDtypeStruct(p.shape, p.dtype), params)
batch = export.symbolic_shape("batch, 64")                     # the batch size stays open

exported = export.export(jax.jit(D.predict))(shapes, jax.ShapeDtypeStruct(batch, jnp.float32))
pathlib.Path("digits.jaxexport").write_bytes(exported.serialize())
print("in ", exported.in_avals[-1], "\nout", exported.out_avals[0])
print("size of the file:", pathlib.Path("digits.jaxexport").stat().st_size, "bytes")

loaded = export.deserialize(pathlib.Path("digits.jaxexport").read_bytes())
x, y, xt, yt = D.data()
for n in (1, 360):
    print(n, "pictures, accuracy", (loaded.call(params, xt[:n]).argmax(1) == yt[:n]).mean())
```
```text
in  float32[batch,64]
out float32[batch,10]
size of the file: 3372 bytes
1 pictures, accuracy 1.0
360 pictures, accuracy 0.9444445
```

The file holds the program, not the 2,410 weights. They are arguments, and can be replaced after the next training run without a new export.

<figure class="plate" data-fig="export"><figcaption><b>What leaves Python.</b> The program, the weights and a little text about shapes. On the right, who can read them.</figcaption></figure>

## What is inside

```python
import jax, jax.numpy as jnp
from jax import export

f = jax.jit(lambda w, x: jnp.tanh(x @ w))
e = export.export(f)(jax.ShapeDtypeStruct((64, 10), jnp.float32), jax.ShapeDtypeStruct((8, 64), jnp.float32))
print(e.mlir_module()[:760])
print("platforms", e.platforms, " calling convention", e.calling_convention_version)
```
```text
#loc1 = loc("w")
#loc2 = loc("x")
module @jit__lambda attributes {jax.uses_shape_polymorphism = false, mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<64x10xf32> loc("w"), %arg1: tensor<8x64xf32> loc("x")) -> (tensor<8x10xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [1] x [0] : (tensor<8x64xf32>, tensor<64x10xf32>) -> tensor<8x10xf32> loc(#loc8)
    %1 = stablehlo.tanh %0 : tensor<8x10xf32> loc(#loc9)
    return %1 : tensor<8x10xf32> loc(#loc5)
  } loc(#loc)
} loc(#loc)
#loc = loc(unknown)
#loc3 = loc("<string>":4:34 to :39)
#loc4 = loc("<string>":4:25 to :40)
#loc5 = loc("jit(<lambda>)")
#loc6 = loc("<lambda>"(#loc3))
#loc7 = loc("<lambda>"(#
platforms ('cpu',)  calling convention 10
```

It is StableHLO, the language from [chapter 12](./12_xla.md), packed in a versioned binary form that starts with the letters `StableHLO_v…`. Newer versions of XLA promise to read files of older ones. JAX itself adds a calling convention and guarantees six months backwards and three weeks forwards; since version 0.11.1 it refuses files that are too old instead of failing in odd ways.

<div class="lab" data-lab="ship"></div>

## Routes to users

| Where it should run | Route |
| --- | --- |
| Another JAX program | `jax.export`, then `deserialize` |
| A Python-free server | StableHLO through PJRT, or a TensorFlow SavedModel through Orbax Export |
| Phones and small devices | LiteRT, the successor of TensorFlow Lite, through its JAX converter |
| Language models at scale | not a file at all: engines such as vLLM bring their own JAX model code and load only the weights |

The last row is the most common today. An engine needs control over the KV cache, batching and sharding, and a frozen program does not leave it any. For all other models an exported file is the simplest contract between the people who train and the people who serve. The guide [Export](https://divine-benevolence.github.io/export/) follows this road to the end.
