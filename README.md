---
title: JAX Essentials
permalink: /
wide: true
bodyclass: is-home no-terms
---
<section class="ho wide">
<div class="ho-t">
<h1>Punch the card once. Weave it anywhere.</h1>
<p>JAX runs your function a single time, on shapes instead of numbers, and keeps the list of steps. From that list it makes the derivative, the batch, the machine code, and the program for a thousand chips.</p>
</div>
<div class="deck" id="loom"><noscript><p>The loom needs JavaScript. The rest of the guide reads fine without it.</p></noscript></div>
</section>
<div class="go2 wide"><a href="big_picture.html">One function in sixteen pictures</a><a class="q" href="video.html">Watch the film</a><a class="q" href="table.html">The periodic table of JAX</a></div>
{% include index.html %}

## What you can rely on

Every example with an output below it was run, on JAX 0.12.1, Flax 0.12.12 and Optax 0.2.9. The chapters on many devices ran on one processor that JAX was told to split into eight. The messages between the devices are the same as on real accelerators, only the speed is not. What needs a GPU or TPU is described and marked.

The example that runs through the guide is a net with 2,410 numbers that reads handwritten digits, in [fifty lines](https://github.com/divine-benevolence/jax-essentials/blob/main/code/digits.py). [PyTorch Essentials](https://divine-benevolence.github.io/pytorch-essentials/) uses the same net, so you can lay the two guides side by side.

```bash
pip install "jax==0.12.1" flax optax orbax-checkpoint scikit-learn
```

## Where to begin

New to JAX: take the [Big Picture](./big_picture.md), then chapters 1 to 6 in order. Coming from PyTorch: read [the comparison](./a_from_pytorch.md) first, then [jit](./03_jit.md) and [sharding](./15_sharding.md). If an old example fails, look at [what changed lately](./b_versions.md).

The neighbours of this guide: [Vectorization](https://divine-benevolence.github.io/vectorization/) for the idea behind `vmap`, [Training](https://divine-benevolence.github.io/training/) for what the training step should contain, [Quantization](https://divine-benevolence.github.io/quantization/) for fewer bits, [Export](https://divine-benevolence.github.io/export/) for the way out of Python.
