---
title: The Big Picture
dek: Follow one small function from a line of Python to eight devices. Sixteen pictures, and everything in them is what JAX really does.
wide: true
bodyclass: no-terms
scripts: [/assets/js/bigpic.js]
ten: |
  You have an idea for a pattern and draw it on squared paper. A weaver looks at your drawing and punches holes in a card. From now on nobody needs you. The machine reads the card and weaves the pattern, today and tomorrow, narrow or wide.

  JAX makes such a card out of a calculation. And because the card says everything, it can do more with it: turn it round, make it wider, or give a copy to eight weavers who work side by side.
try: "Draw a small pattern on squared paper, using only filled and empty squares. Now read it out row by row to somebody who cannot see it, and let them draw it. That is a punched card."
src: [jax-101, jax-paper, xla-arch, jax-sharding, jacquard]
---
<div class="tour wide">
<div class="tour-stage"></div>
<div class="tour-cards">
<section class="stop-card"><h2>A function</h2><p>Three weights, three inputs: multiply, bend, square, add up. A tiny net. This is all the Python there will be.</p></section>
<section class="stop-card"><h2>A stand-in walks through</h2><p>JAX calls it once, and not with numbers. It sends a <strong>tracer</strong>, which knows that it stands for three 32-bit numbers and nothing more.</p><p class="go-to"><a href="02_tracing.html">Tracing</a></p></section>
<section class="stop-card"><h2>The card</h2><p>Every operation the tracer met is written down. This list is the <strong>jaxpr</strong>. Python has done its part and is not needed again.</p><p class="go-to"><a href="02_tracing.html">Tracing</a></p></section>
<section class="stop-card"><h2>One rule per line</h2><p>There are only about 170 kinds of line. For each one JAX knows four things: how to compute it, how to differentiate it, how to batch it, how to translate it for the compiler.</p><p class="go-to"><a href="02_tracing.html">Tracing</a></p></section>
<section class="stop-card"><h2>Read it backwards</h2><p><strong>grad</strong> goes through the list from the end and writes a new one. Out comes another function, which tells for each weight how much it matters.</p><p class="go-to"><a href="04_grad.html">grad</a></p></section>
<section class="stop-card"><h2>Make it wider</h2><p><strong>vmap</strong> gives every line an extra axis. Eight examples run through at once, without a loop, and your code still speaks of one.</p><p class="go-to"><a href="05_vmap.html">vmap</a></p></section>
<section class="stop-card"><h2>Do both</h2><p>What comes out is again a list, so you can go on. The gradient of one example, for all examples: <code>vmap(grad(f))</code>.</p><p class="go-to"><a href="05_vmap.html">One gradient per example</a></p></section>
<section class="stop-card"><h2>No hidden dice</h2><p>A function that is traced once cannot keep a secret state. So random numbers come from a <strong>key</strong> that you pass in and split, never use twice.</p><p class="go-to"><a href="06_random.html">Randomness</a></p></section>
<section class="stop-card"><h2>State in, state out</h2><p>Training is a function as well. Old weights and a batch go in, new weights come out. Call it 440 times and it reads digits.</p><p class="go-to"><a href="09_training.html">A training loop</a></p></section>
<section class="stop-card"><h2>A language for compilers</h2><p><strong>jit</strong> translates the list into <strong>StableHLO</strong>. From here on it no longer matters that it came from JAX.</p><p class="go-to"><a href="12_xla.html">XLA and StableHLO</a></p></section>
<section class="stop-card"><h2>One loop instead of four</h2><p>The compiler XLA merges the steps. Each number is fetched once, goes through all the operations, and is done. This is <strong>fusion</strong>, and most of the speed comes from it.</p><p class="go-to"><a href="12_xla.html">XLA and StableHLO</a></p></section>
<section class="stop-card"><h2>Compile once</h2><p>Compiling takes a while, so the program is kept. Same shapes, same program. A new shape means a new card.</p><p class="go-to"><a href="03_jit.html">jit</a></p></section>
<section class="stop-card"><h2>Forget on purpose</h2><p>The way back needs values from the way forward, and they fill the memory. You can keep a few of them and compute the others again.</p><p class="go-to"><a href="14_performance.html">Speed and memory</a></p></section>
<section class="stop-card"><h2>Cut the arrays</h2><p>One device is not enough. You arrange eight in a <strong>mesh</strong> and say along which axis each array is cut. The function stays as it is.</p><p class="go-to"><a href="15_sharding.html">Sharding</a></p></section>
<section class="stop-card"><h2>The messages write themselves</h2><p>Where a sum runs across devices, partial results have to meet. JAX sees this in the types and adds an all-reduce, or asks you which way you want it.</p><p class="go-to"><a href="16_shard_map.html">shard_map and collectives</a></p></section>
<section class="stop-card"><h2>Leave Python behind</h2><p>In the end the list becomes a file. A server can load it that has never seen your code.</p><p>One list, read in many ways. That is the whole of JAX, and the chapters go through it slowly.</p><p class="go-to"><a href="18_export.html">Export and serving</a></p></section>
</div>
</div>
