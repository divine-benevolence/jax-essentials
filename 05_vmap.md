---
title: vmap
dek: Write the calculation for one example. vmap returns the version for a whole batch, without a loop and without a batch axis anywhere in your code.
sum:
  - "`jax.vmap(f)` gives a function that maps `f` over a new axis. It rewrites each primitive into its batched form; there is no loop at run time."
  - "`in_axes` says, per argument, which axis is the batch. `None` means the same value for everybody, such as the weights."
  - "`vmap(grad(loss))` gives one gradient per example, which is awkward in most other frameworks."
  - "On this machine a batch of 1,024 through the digits net took 0.14 ms with `vmap` and 17.6 ms with a loop over jitted calls."
near:
  - { u: "vectorization/12_vmap", t: "Vectorization: Write it for one", w: "The same idea across NumPy, JAX and PyTorch." }
  - { u: "vectorization/19_batching_systems", t: "Vectorization: A thousand people in one boat", w: "Batching in serving systems." }
  - { u: "reinforcement-learning/", t: "Reinforcement Learning", w: "Thousands of simulated worlds at once, by vmap." }
quiz:
  - { q: "`f(w, x)` takes a matrix and a vector. You have one `w` and a batch of `x` in rows. What are the `in_axes`?", a: "`(None, 0)`: do not map over `w`, map over axis 0 of `x`." }
  - { q: "Is `vmap` a loop?", a: "No. Each primitive is replaced by one that handles an extra axis, for example a matrix-vector product by a matrix-matrix product. The hardware then does the work in parallel." }
  - { q: "What happens to `lax.cond` under `vmap`?", a: "Different examples may take different branches, so both are computed for everyone and the right result is selected. A cheap branch no longer saves time." }
ten: |
  You know how to butter one slice of bread. Now thirty children want breakfast. You could butter thirty slices one after the other.

  Or you lay all the slices in a row, take a brush as wide as the table, and do one long stroke. You did not learn anything new. The movement is the same as for one slice, only the brush is wider. In JAX you describe one slice, and vmap brings the brush.
try: "Draw a smiley: circle, eye, eye, mouth. Now draw ten. Compare finishing one after the other with doing all ten circles first, then all left eyes, and so on. Which is faster, and why?"
src: [jax-vmap, jax-101, jax-paper, jax-cookbook, dp-sgd]
---

```python
import jax, jax.numpy as jnp

def predict(w, b, x):              # x is ONE example: a vector
    return jnp.tanh(w @ x + b)

w, b = jnp.ones((2, 3)) / 10, jnp.array([0.0, 1.0])
xs = jnp.arange(12.0).reshape(4, 3)  # four examples

batched = jax.vmap(predict, in_axes=(None, None, 0))
print(batched(w, b, xs).shape)
print(jax.make_jaxpr(batched)(w, b, xs))
```
```text
(4, 2)
{ lambda ; a:f32[2,3] b:f32[2] c:f32[4,3]. let
    d:f32[2,4] = dot_general[
      dimension_numbers=(([1], [1]), ([], []))
      preferred_element_type=float32
    ] a c
    e:f32[4,2] = transpose[permutation=(1, 0)] d
    f:f32[1,2] = broadcast_in_dim[broadcast_dimensions=(np.int64(1),)] b
    g:f32[4,2] = add e f
    h:f32[4,2] = tanh g
  in (h,) }
```

`predict` knows nothing about batches. `vmap` traced it, saw a matrix times a vector, and wrote a matrix times a matrix. The numbers `4` in the jaxpr are the batch.

<figure class="plate" data-fig="vmap"><figcaption><b>One rule per primitive.</b> The function for one example on the left, and what vmap makes of each line on the right.</figcaption></figure>

<div class="lab" data-lab="vloop"></div>

## Axes in and out

`in_axes` has one entry per argument. Nesting `vmap` gives you a table of all pairs, and no transpose or `None`-indexing to get wrong:

```python
import jax, jax.numpy as jnp

cosine = lambda a, b: a @ b / (jnp.linalg.norm(a) * jnp.linalg.norm(b))   # two vectors, one number
queries, docs = jax.random.normal(jax.random.key(0), (2, 8)), jax.random.normal(jax.random.key(1), (5, 8))

table = jax.vmap(jax.vmap(cosine, in_axes=(None, 0)), in_axes=(0, None))(queries, docs)
print(table.shape); print(table.round(2))
```
```text
(2, 5)
[[-0.06       -0.04       -0.01       -0.19999999  0.51      ]
 [ 0.45        0.12        0.55        0.28       -0.14      ]]
```

<div class="lab" data-lab="axes"></div>

<details class="walk" id="walk-strides" data-walk="sys/strides"><summary>Strides and broadcasting: a tensor is a list and a rule</summary></details>

## One gradient per example

A training step averages the gradients of the batch. Sometimes you want them apart: to find the examples that pull hardest, to clip each one for differential privacy, or to measure gradient noise.

```python
import jax, jax.numpy as jnp
import digits as D

x, y, _, _ = D.data()
params = D.init(jax.random.key(0))
one = lambda p, x, y: D.loss(p, x[None], y[None])

grads = jax.vmap(jax.grad(one), in_axes=(None, 0, 0))(params, x[:64], y[:64])
size = jnp.sqrt(sum(jnp.sum(g.reshape(64, -1) ** 2, axis=1) for g in jax.tree.leaves(grads)))
print("weights of layer 1:", params["inp"]["w"].shape, "  their gradients:", grads["inp"]["w"].shape)
print("smallest and largest gradient:", size.min().round(2), size.max().round(2))
mean = jax.grad(D.loss)(params, x[:64], y[:64])
print("their mean is the usual gradient:", jnp.allclose(grads["inp"]["w"].mean(0), mean["inp"]["w"], atol=1e-6))
```
```text
weights of layer 1: (64, 32)   their gradients: (64, 64, 32)
smallest and largest gradient: 1.89 3.76
their mean is the usual gradient: True
```

Read `vmap(grad(one))` from the inside: the loss of one example, its derivative, all of them at once. This is what *composable* means in descriptions of JAX.

<div class="pitfall" markdown="1">
**Memory grows with the batch.** Per-example gradients of a net with a million weights and a batch of 1,024 are a billion numbers. `jax.lax.map(f, xs, batch_size=32)` works through them in portions.
</div>
