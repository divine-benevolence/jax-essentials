---
title: Pytrees
dek: The weights of a model are hundreds of arrays in nested dictionaries. JAX treats the whole nest as one value, so grad, jit and vmap work on models without knowing what a model is.
sum:
  - "A pytree is any nesting of lists, tuples, dictionaries and registered classes. What is not a container is a **leaf**."
  - "`jax.tree.map(f, a, b)` applies `f` to matching leaves. An optimizer step is one such line."
  - "`jax.tree.flatten` separates leaves from structure. The structure is part of the `jit` cache key."
  - "Your own classes join in with `jax.tree_util.register_dataclass`. Settings that are not arrays belong in its `meta_fields`."
near:
  - { u: "pytorch-essentials/03_nn_module", t: "PyTorch: Modules", w: "PyTorch solves the same problem with objects that own their weights." }
  - { u: "design-patterns/", t: "Design Patterns: Composite", w: "One value or many, the same interface." }
quiz:
  - { q: "What are the leaves of `{'w': x, 'opt': (m, None, 3)}`?", a: "`x`, `m` and `3`. `None` is an empty container and has no leaves." }
  - { q: "Why does JAX sort dictionary keys?", a: "So that two dictionaries with the same keys in a different order have the same structure and do not cause a new compilation." }
  - { q: "`tree.map` complains about different structures when you apply the gradients. What is a likely reason?", a: "The gradients were taken with respect to something else than the weights you update, for example only the trainable half, or one of the trees has a `None` where the other has an array." }
ten: |
  You have a big box. Inside are smaller boxes, and in those are bags, and somewhere at the very bottom are marbles. If you want to paint every marble blue, you have to open everything and later pack it exactly as it was.

  JAX does the unpacking for you. You say: paint one marble blue. It goes through all the boxes, paints each marble, and hands you back a box that is packed just like the first one.
try: "Draw your home as a tree: the house, its rooms, the shelves, the things on them. What are the leaves? Now 'map' over it: next to each leaf, write how many you have."
src: [jax-pytrees, jax-101, jax-cookbook, optax-docs]
---

```python
import jax, jax.numpy as jnp

model = {"embed": jnp.ones((10, 4)), "layers": [{"w": jnp.ones((4, 4)), "b": jnp.zeros(4)}, {"w": jnp.ones((4, 4)), "b": jnp.zeros(4)}]}

print("numbers in total:", sum(x.size for x in jax.tree.leaves(model)))
print(jax.tree.map(jnp.shape, model))
print(jax.tree.structure(model))
```
```text
numbers in total: 80
{'embed': (10, 4), 'layers': [{'b': (4,), 'w': (4, 4)}, {'b': (4,), 'w': (4, 4)}]}
PyTreeDef({'embed': *, 'layers': [{'b': *, 'w': *}, {'b': *, 'w': *}]})
```

`jax.tree.structure` prints the same nest with a star in the place of each array. Leaves and structure are all there is to a pytree.

<div class="lab" data-lab="tree"></div>

## One line for a whole model

`jax.tree.map` takes one function and one or more trees of the same structure. With it, an optimizer is a few lines.

```python
import jax, jax.numpy as jnp

def sgd_momentum(params, grads, velocity, lr=0.1, beta=0.9):
    velocity = jax.tree.map(lambda v, g: beta * v + g, velocity, grads)
    params = jax.tree.map(lambda p, v: p - lr * v, params, velocity)
    return params, velocity

params = {"w": jnp.array([3.0, -2.0]), "b": jnp.array(1.0)}
velocity = jax.tree.map(jnp.zeros_like, params)
loss = lambda p: jnp.sum(p["w"] ** 2) + p["b"] ** 2
for _ in range(60):
    params, velocity = sgd_momentum(params, jax.grad(loss)(params), velocity)
print(loss(params))
```
```text
0.018627908
```

Paths help when different leaves need different treatment, for example weight decay on matrices only, or which layers to quantize:

```python
import jax, jax.numpy as jnp

model = {"embed": jnp.ones((10, 4)), "layers": [{"w": jnp.ones((4, 4)), "b": jnp.zeros(4)}]}

def plan(path, x):
    name = jax.tree_util.keystr(path, simple=True, separator=".")
    return f"{name}: " + ("int4" if x.ndim == 2 and "embed" not in name else "bfloat16")
print(jax.tree.leaves(jax.tree.map_with_path(plan, model)))
```
```text
['embed: bfloat16', 'layers.0.b: bfloat16', 'layers.0.w: int4']
```

## Your own classes

```python
import jax, jax.numpy as jnp
from dataclasses import dataclass
from functools import partial

@partial(jax.tree_util.register_dataclass, data_fields=["weight", "scale"], meta_fields=["bits"])
@dataclass
class Quantized:
    weight: jax.Array
    scale: jax.Array
    bits: int                       # a setting: part of the structure, not a leaf

    def dequantize(self): return self.weight * self.scale

q = Quantized(jnp.array([3, -7, 1], jnp.int8), jnp.array(0.1), 4)
print(jax.tree.leaves(q))
print(jax.jit(lambda q: q.dequantize())(q))
print(jax.tree.structure(q))
```
```text
[Array([ 3, -7,  1], dtype=int8), Array(0.1, dtype=float32, weak_type=True)]
[ 0.3 -0.7  0.1]
PyTreeDef(CustomNode(Quantized[(4,)], [*, *]))
```

Fields in `meta_fields` become part of the structure, and so of the cache key. That is right for a number of bits or the name of an activation. An array does not belong there: JAX would have to compare it at every call.

<figure class="plate" data-fig="tree"><figcaption><b>Everything that enters a jitted function is flattened.</b> The leaves become the arguments of the program, the structure becomes part of the key.</figcaption></figure>
