---
title: The Periodic Table of JAX
dek: Seventy building blocks on one page. Columns are tasks, colours say what kind of thing it is. Touch one to see what it does and what it printed.
wide: true
bodyclass: no-terms
ten: |
  A kitchen has a hundred tools, and nobody uses all of them. But it helps to know which drawer they live in: the ones that cut, the ones that measure, the ones that stir.

  This table is such a set of drawers. Each column is a kind of job. If you know in which drawer to look, you do not have to know everything by heart.
try: "Empty the cutlery drawer onto the table and lay everything out in rows and columns. What are your columns: what it is made of, what it does, or how big it is? Try two different ways."
src: [jax-101, jax-changelog, jacquard]
---
<div class="pt wide" id="ptable"><noscript>The table needs JavaScript. The same functions are explained in the chapters.</noscript></div>
{% include table_data.html %}

## How to read it

The columns run from plain arrays on the left to debugging on the right, roughly in the order in which you need them. The colour tells you what kind of thing you are looking at. The largest group, *function in, function out*, is what makes JAX different from other array libraries: you give it a program and get another program.

The dark box shows what the example really printed, on JAX 0.12.1 with one processor split into eight devices. The script is [`tools/run_elements.py`](https://github.com/divine-benevolence/jax-essentials/blob/main/tools/run_elements.py).
