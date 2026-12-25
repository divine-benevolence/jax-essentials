#!/usr/bin/env python3
"""Record what the figures and labs show: jaxprs, HLO sizes, timings, training curves. Writes assets/js/data.js.
Timings belong to the machine that ran this (4 cores of a cloud server); the pages say so."""
import json, os, pathlib, re, sys, time
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
root = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / "code"))
import jax, jax.numpy as jnp, numpy as np
import digits as D
out = {"version": jax.__version__}

def eqns(jx):
    r = []
    for e in jx.eqns:
        v = e.outvars[0].aval; r.append([e.primitive.name, list(getattr(v, "shape", ())), int(np.prod(v.shape) if hasattr(v, "shape") else 1)])
        for p in e.params.values():
            if hasattr(p, "jaxpr"): r[-1].append(len(p.jaxpr.eqns))
    return r
# the loom on the home page
def f(w, x): return jnp.sum(jnp.tanh(w * x) ** 2)
w, x, X = jnp.ones(3), jnp.arange(3.0), jnp.ones((8, 3)); L = {}
for g in (0, 1):
    for v in (0, 1):
        h = jax.grad(f) if g else f; h = jax.vmap(h, in_axes=(None, 0)) if v else h; a = (w, X if v else x)
        jx = jax.make_jaxpr(h)(*a); c = jax.jit(h).lower(*a).compile().as_text(); entry = c[c.index("ENTRY"):]
        ops = re.findall(r"^\s+(?:ROOT )?%[\w.\-]+ = \S+ (\w[\w\-]*)\(", entry, re.M)
        L[f"{g}{v}"] = {"text": str(jx), "eq": eqns(jx.jaxpr), "entry": [o for o in ops if o not in ("parameter", "bitcast")], "fused": len(re.findall(r"fusion\(", entry)),
                        "shape": [list(o.shape) for o in jax.tree.leaves(jax.eval_shape(h, *a))]}
out["loom"] = L

def clock(fn, n=30):
    fn(); t = []
    for _ in range(n): s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e6)
# jit against op by op, on arrays of growing size
def g(x):
    for _ in range(10): x = jnp.tanh(x) * 0.9 + 0.1
    return x
J = []
for n in (1, 10, 100, 1000, 10_000, 100_000, 1_000_000):
    z = jnp.ones(n); fj = jax.jit(g); s = time.perf_counter(); fj(z).block_until_ready(); first = (time.perf_counter() - s) * 1e6
    J.append([n, clock(lambda: g(z).block_until_ready(), 12), clock(lambda: fj(z).block_until_ready(), 25), first])
out["jit"] = J
# vmap against a loop
one = jax.jit(lambda p, x: D.predict(p, x)); many = jax.jit(jax.vmap(D.predict, in_axes=(None, 0))); p = D.init(jax.random.key(0)); xs = D.data()[0]; VM = []
for n in (1, 4, 16, 64, 256, 1024):
    b = xs[:n]; rows = [b[i] for i in range(n)]
    VM.append([n, clock(lambda: [one(p, r) for r in rows][-1].block_until_ready(), 8), clock(lambda: many(p, b).block_until_ready(), 20)])
out["vmap"] = VM
# training curves
x, y, xt, yt = D.data(); cur = []
p = D.init(jax.random.key(42)); k = 0
for e in range(20):
    o = jax.random.permutation(jax.random.key(e + 1), len(x)); ls = []
    for i in range(0, len(x) - 63, 64): p, v = D.step(p, x[o[i:i + 64]], y[o[i:i + 64]]); ls.append(float(v))
    cur.append([e + 1, round(float(np.mean(ls)), 4), round(float(D.loss(p, xt, yt)), 4), round(float(D.accuracy(p, xt, yt)), 4)])
out["curve"] = cur
b = (x[:64], y[:64]); st = jax.disable_jit
out["step"] = {"jit": clock(lambda: jax.block_until_ready(D.step(p, *b)), 50)}
raw = D.step.__wrapped__; out["step"]["eager"] = clock(lambda: jax.block_until_ready(raw(p, *b)), 10)
# rematerialization: temporary memory of a deep chain
def deep(remat, n=24, d=512):
    def layer(h, w): return jnp.tanh(h @ w)
    lay = jax.checkpoint(layer) if remat == 1 else layer
    def run(ws, h):
        if remat == 2:
            seg = jax.checkpoint(lambda h, ws: jax.lax.scan(lambda h, w: (layer(h, w), None), h, ws)[0])
            return jnp.sum(jax.lax.scan(lambda h, ws: (seg(h, ws), None), h, ws.reshape(4, n // 4, d, d))[0])
        return jnp.sum(jax.lax.scan(lambda h, w: (lay(h, w), None), h, ws)[0])
    c = jax.jit(jax.grad(run)).lower(jax.ShapeDtypeStruct((n, d, d), jnp.float32), jax.ShapeDtypeStruct((4096, d), jnp.float32)).compile()
    return [c.memory_analysis().temp_size_in_bytes, c.cost_analysis().get("flops", 0)]
out["remat"] = [deep(i) for i in (0, 1, 2)]
# precision
r = np.random.default_rng(0); a = r.standard_normal((256, 256)).astype("f4"); bb = r.standard_normal((256, 256)).astype("f4"); ref = a.astype("f8") @ bb
def err(m): m = np.asarray(m, "f8"); return float(np.linalg.norm(m - ref) / np.linalg.norm(ref))
P = {}
for n in ("float32", "bfloat16", "float16", "float8_e4m3fn"):
    t = getattr(jnp, n); P[n] = err(jnp.dot(jnp.asarray(a, t).astype("f4"), jnp.asarray(bb, t).astype("f4")))
def q(m, bits=8):
    lim = 2 ** (bits - 1) - 1; s = np.abs(m).max(axis=0 if m is bb else 1, keepdims=True) / lim; return np.clip(np.round(m / s), -lim, lim), s
for bits in (8, 4):
    qa, sa = q(a, bits); qb, sb = q(bb, bits); P[f"int{bits}"] = err((qa @ qb) * sa * sb)
out["prec"] = P
(root / "assets/js/data.js").write_text("/* Recorded by tools/make_data.py. */\nV.D = " + json.dumps(out, separators=(",", ":")) + ";\n")
print({k: (v if k not in ("loom",) else {a: (len(b["eq"]), b["entry"], b["shape"]) for a, b in v.items()}) for k, v in out.items()})
