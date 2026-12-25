---
title: Coming from PyTorch
dek: Twelve everyday tasks, side by side. Most lines translate directly. Four habits do not, and those are listed first.
sum:
  - "Models, gradients and random numbers are values that you pass around, not objects that change."
  - "The training step is one compiled function. In PyTorch the compiler is an extra, in JAX it is the normal case."
  - "Shapes must be fixed. Where PyTorch filters a tensor, JAX masks it."
  - "`requires_grad`, `.backward()`, `zero_grad()`, `.train()` and `.eval()` have no counterpart in plain JAX."
near:
  - { u: "pytorch-essentials/", t: "PyTorch Essentials", w: "The same digits and the same net from the other side." }
  - { u: "pytorch-essentials/appendix_b_pitfalls", t: "PyTorch: Thirty traps", w: "Which of them JAX rules out by design, and which it adds." }
quiz:
  - { q: "What is `model.eval()` in JAX?", a: "In plain JAX there is no mode; you pass `train=False`, or simply no dropout key. In Flax NNX `model.eval()` exists and sets a flag on the modules." }
  - { q: "How do you write `x[x > 0].sum()` under `jit`?", a: "`jnp.sum(jnp.where(x > 0, x, 0))`. The number of selected elements depends on the data, so a filtered array has no fixed shape." }
ten: |
  Two children cook the same soup. One has a pot on the stove and keeps putting things in. The other writes down the whole recipe first, and then cooks it in one go.

  In the end both have soup. With the first way you can taste at any time and add something. With the second you can cook for a thousand people, because the recipe can be handed to a thousand cooks.
try: "Describe how to make your favourite sandwich in two ways: by doing it and talking, and by writing it down for someone in another town. What did you have to say in the second that went without saying in the first?"
src: [jax-101, jax-gotchas, torch-func, flax-docs, torchax]
---

## Four habits to change

<figure class="plate" data-fig="habits"><figcaption><b>Objects that change, or values that flow.</b> On the left the model, the optimizer and the generator are changed where they are. On the right each step returns new ones.</figcaption></figure>

1. **Keep the result.** `x.at[0].set(1)` and `optax.apply_updates(params, updates)` do nothing visible unless you assign what they return.
2. **Pass everything in.** A jitted function that reads a global sees the value it had at the first call.
3. **Carry the key.** Every random operation needs one, and each key is used once.
4. **Think in fixed shapes.** Pad and mask instead of filtering and appending.

## Twelve tasks

| Task | PyTorch | JAX |
| --- | --- | --- |
| Make a tensor | `torch.zeros(3, 4)` | `jnp.zeros((3, 4))` |
| Move it | `x.to("cuda")` | `jax.device_put(x, device)`; new arrays start on the accelerator |
| Change an entry | `x[0] = 1` | `x = x.at[0].set(1)` |
| Gradient | `loss.backward(); w.grad` | `grads = jax.grad(loss)(w)` |
| No gradient | `with torch.no_grad():` | nothing; or `jax.lax.stop_gradient(x)` |
| Per-example gradient | `torch.func.vmap(grad(f))` | `jax.vmap(jax.grad(f))` |
| Compile | `torch.compile(f)` | `jax.jit(f)` |
| Random numbers | `torch.manual_seed(0); torch.randn(3)` | `jax.random.normal(jax.random.key(0), (3,))` |
| Optimizer step | `opt.step(); opt.zero_grad()` | `updates, s = tx.update(g, s, p); p = optax.apply_updates(p, updates)` |
| Mixed precision | `torch.autocast("cuda", torch.bfloat16)` | cast the inputs; `dtype=jnp.bfloat16` in Flax layers |
| Many devices | `DistributedDataParallel`, `FSDP` | `jax.device_put(x, P("data"))` on a mesh |
| Save | `torch.save(model.state_dict(), f)` | Orbax, or `safetensors.flax.save_file` |

<div class="lab" data-lab="translate"></div>

## The same step, checked

The two frameworks agree to the last digits when they get the same numbers. This page computed both.

```python
import numpy as np, torch, jax, jax.numpy as jnp, optax

rng = np.random.default_rng(0)
w0, x, y = rng.normal(size=(64, 10)).astype("float32"), rng.normal(size=(32, 64)).astype("float32"), rng.integers(0, 10, 32)

w = torch.tensor(w0, requires_grad=True); opt = torch.optim.AdamW([w], lr=1e-2, weight_decay=0.01)
for _ in range(5):
    loss = torch.nn.functional.cross_entropy(torch.tensor(x) @ w, torch.tensor(y)); opt.zero_grad(); loss.backward(); opt.step()

p, tx = jnp.array(w0), optax.adamw(1e-2, weight_decay=0.01); s = tx.init(p)
f = lambda p: optax.softmax_cross_entropy_with_integer_labels(x @ p, y).mean()
for _ in range(5):
    v, g = jax.value_and_grad(f)(p); u, s = tx.update(g, s, p); p = optax.apply_updates(p, u)

print(f"torch {loss.item():.5f}   jax {float(v):.5f}   largest difference in the weights {np.abs(w.detach().numpy() - np.asarray(p)).max():.1e}")
```
```text
torch 10.12765   jax 10.12766   largest difference in the weights 1.2e-06
```

## When to stay where you are

Choose JAX when you compute on TPUs, when you need `vmap`, higher derivatives or your own parallel layout, or when your work is closer to numerical science than to ready-made models. Stay with PyTorch when your model comes from the Hugging Face Hub and your team works there: since Transformers 5, its models are PyTorch only. The two can also meet: **torchax** runs PyTorch models on JAX, and DLPack passes arrays between them without copying.
