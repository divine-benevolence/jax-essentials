---
title: grad
dek: grad takes a function and gives back another function, the one that computes its derivative. Because the result is an ordinary function, you can apply grad to it again.
sum:
  - "`jax.grad(f)` returns a function with the same arguments as `f` that computes the derivative with respect to the first one."
  - "`value_and_grad` returns the loss as well; `has_aux=True` lets extra results through."
  - "Reverse mode (`vjp`) costs about one extra pass per **output**, forward mode (`jvp`) one per **input**. A loss has one output, hence reverse mode."
  - "`custom_vjp` replaces the derivative rule. The straight-through estimator of quantization-aware training is five lines."
near:
  - { u: "training/02_backpropagation_and_autograd", t: "Training: Backpropagation", w: "The same computation, derived by hand." }
  - { u: "quantization/12_qat_foundations", t: "Quantization: QAT foundations", w: "Why rounding needs a derivative it does not have." }
  - { u: "math/", t: "Mathematics", w: "Derivatives, Jacobians and the chain rule." }
quiz:
  - { q: "`jax.grad(f)(x)` complains that the output must be a scalar. Why?", a: "A gradient answers how one number changes. If `f` returns a vector there is one gradient per entry. Reduce the output to one number, or ask for the full table with `jax.jacrev`." }
  - { q: "A function has 3 inputs and 10,000 outputs. Forward or reverse mode for the Jacobian?", a: "Forward. It needs one pass per input, so 3 passes. Reverse mode would need 10,000." }
  - { q: "Why does the straight-through estimator return `g` unchanged?", a: "Rounding is flat almost everywhere, so its true derivative is zero and no learning signal would pass. The estimator pretends that rounding was the identity, whose derivative is 1." }
ten: |
  You stand on a hill in thick fog and want to go down. You cannot see the valley, but you can feel with your foot which way the ground slopes. A small step that way, then feel again.

  The slope under your foot is called the gradient. JAX has a machine for it. You put in any hill, written as a calculation, and out comes a new machine that tells you the slope wherever you stand. And because the new machine is a calculation too, you can put it in again and learn how quickly the slope itself changes.
try: "Close your eyes and put a finger on a crumpled blanket. Find the lowest point nearby only by feeling the slope. Did you find the lowest point of the whole blanket, or just a hollow?"
src: [jax-autodiff, jax-cookbook, jax-custom, autodidax, ste-paper]
---

```python
import jax, jax.numpy as jnp

f = lambda x: x ** 3
df = jax.grad(f)
print(f(2.0), df(2.0), jax.grad(df)(2.0), jax.grad(jax.grad(df))(2.0))
```
```text
8.0 12.0 12.0 6.0
```

`df` is a function like any other. It can be compiled, batched and differentiated again. That is why JAX has no `.backward()` and no `.grad` field: a derivative is a result, not something that happens to your data.

<div class="lab" data-lab="grads"></div>

## The gradient of a loss

In practice `f` is a loss, its first argument is all the weights of a model, and you want the loss too.

```python
import jax, jax.numpy as jnp
import digits as D

x, y, _, _ = D.data()
params = D.init(jax.random.key(0))
value, grads = jax.value_and_grad(D.loss)(params, x[:64], y[:64])

print("loss", round(float(value), 4))
print(jax.tree.map(lambda g: (g.shape, round(float(jnp.abs(g).max()), 4)), grads))
```
```text
loss 2.2686
{'inp': {'b': ((32,), 0.0364), 'w': ((64, 32), 0.0526)}, 'out': {'b': ((10,), 0.057), 'w': ((32, 10), 0.0813)}}
```

The gradient has exactly the structure of the weights: a dictionary of dictionaries goes in, and one comes out. [Chapter 8](./08_pytrees.md) is about this convenience.

## Two directions

<figure class="plate" data-fig="modes"><figcaption><b>The same chain, multiplied from either end.</b> With one output and a million inputs, starting at the output keeps the thing you carry small.</figcaption></figure>

`jvp` pushes a small change forwards through the program. `vjp` pulls a sensitivity backwards. Both are public, and the rest is built from them:

```python
import jax, jax.numpy as jnp

f = lambda x: jnp.sin(x) * x[::-1]
x = jnp.array([1.0, 2.0, 3.0])

y, change = jax.jvp(f, (x,), (jnp.array([1.0, 0.0, 0.0]),))
print("jvp: move x[0], see all outputs    ", change)
y, back = jax.vjp(f, x)
print("vjp: look at y[0], ask all inputs  ", back(jnp.array([1.0, 0.0, 0.0]))[0])
print(jax.jacrev(f)(x))

loss = lambda x: jnp.sum(f(x) ** 2)
hvp = lambda x, v: jax.jvp(jax.grad(loss), (x,), (v,))[1]
print("Hessian times vector", hvp(x, jnp.ones(3)))
```
```text
jvp: move x[0], see all outputs     [1.6209068 0.        0.14112  ]
vjp: look at y[0], ask all inputs   [1.6209068  0.         0.84147096]
[[ 1.6209068   0.          0.84147096]
 [ 0.          0.07700372  0.        ]
 [ 0.14112     0.         -0.9899925 ]]
Hessian times vector [-2.553859 -9.629925  8.23344 ]
```

The last lines compute a second derivative times a vector without ever building the matrix of second derivatives. It is forward mode applied to reverse mode, in one line, because both are ordinary functions.

<details class="walk" id="walk-autodiff" data-walk="sys/autodiff"><summary>Forward and reverse mode: two ways through the same graph</summary></details>

## Your own derivative

Rounding is a staircase. Its slope is zero almost everywhere, so a net that rounds its weights learns nothing. **Quantization-aware training** cheats on purpose: round on the way forward, and pretend on the way back that nothing happened.

```python
import jax, jax.numpy as jnp

@jax.custom_vjp
def fake_quant(w, scale):
    return jnp.clip(jnp.round(w / scale), -8, 7) * scale

def fwd(w, scale):
    inside = jnp.abs(w / scale) <= 8
    return fake_quant(w, scale), inside

def bwd(inside, g):
    return g * inside, None        # straight through, except where w was clipped

fake_quant.defvjp(fwd, bwd)

w = jnp.array([0.11, -0.26, 0.49, 3.0])
print("4-bit weights ", fake_quant(w, 0.1))
print("gradient      ", jax.grad(lambda w: jnp.sum(fake_quant(w, 0.1) * jnp.arange(1.0, 5.0)))(w))
```
```text
4-bit weights  [ 0.1 -0.3  0.5  0.7]
gradient       [1. 2. 3. 0.]
```

<div class="lab" data-lab="ste"></div>

<div class="pitfall" markdown="1">
**The derivative of the branch you did not take.** `jnp.where(x > 0, jnp.sqrt(x), 0.0)` has a `nan` gradient at `x = 0`, because both branches are differentiated and the slope of the square root is infinite there. Make the input safe first: `safe = jnp.where(x > 0, x, 1.0)`, then use `jnp.sqrt(safe)`.
</div>
