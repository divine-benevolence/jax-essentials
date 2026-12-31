/* walk-train.js: gradients, optimizers and training on many devices. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, softmax, eye } = WALK.h, add = WALK.add;
const N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), N5 = x => n(x, 5), sub = (A, B) => zip(A, B, (x, y) => x - y), plus = (A, B) => zip(A, B, (x, y) => x + y), sq = A => map(A, v => v * v);

add('backprop', {
  t: 'Backpropagation through two layers, number by number',
  task: 'A network with one hidden layer makes a prediction. The error is then sent backwards: every operation multiplies the incoming gradient by its own slope. At the end, each weight knows which way to move.',
  ctl: [{ k: 'lr', label: 'Learning rate', v: 0.1, o: [[0.01, '0.01'], [0.1, '0.1'], [0.5, '0.5']] }],
  given: () => ({ x: [[1.0, -0.5], 'Input.', { d: 1 }], W: [[[0.6, -0.4], [-0.3, 0.8], [0.5, 0.2]], 'First layer: 3 hidden units × 2 inputs.', { d: 1 }], V: [[[0.7, -0.2, 0.4]], 'Second layer: 1 output × 3 hidden units.', { d: 1 }], t: [1.0, 'Wanted output.', { d: 1 }] }),
  run({ x, W, V, t }, c, s) {
    const a = W.map(r => dot(r, x)), h = a.map(v => Math.max(0, v)), y = dot(V[0], h), L = (y - t) ** 2 / 2, gy = y - t, gV = [h.map(v => gy * v)], gh = V[0].map(v => gy * v), ga = gh.map((v, i) => a[i] > 0 ? v : 0), gW = ga.map(v => x.map(u => v * u)), W2 = zip(W, gW, (w, g) => w - c.lr * g), V2 = zip(V, gV, (w, g) => w - c.lr * g), y2 = dot(V2[0], W2.map(r => Math.max(0, dot(r, x))));
    s('Forward: first layer', 'a = W x', ['W', 'x'], { a: [a, 'before the activation'] }, '', (i, j) => `(${N1(W[j][0])})(${N1(x[0])}) + (${N1(W[j][1])})(${N1(x[1])}) = ${N3(a[j])}`);
    s('Forward: activation', 'h = max(0, a)', ['a'], { h: [h, 'hidden values; negative ones are switched off'] }, 'They are kept in memory, because the backward pass needs them.');
    s('Forward: output and loss', 'y = V h,   L = ½ (y − t)^2', ['V', 'h', 't'], { y: [y, 'prediction'], L: [L, 'loss', { d: 5 }] }, `y = ${N3(y)},  L = ${N5(L)}`);
    s('Backward: start at the loss', 'g_y = @{∂L}{∂y} = y − t', ['y', 't'], { 'g_y': [gy, 'how the loss reacts to the output'] }, `${N3(y)} − ${N3(t)} = ${N3(gy)}`);
    s('Backward: second layer', 'G_V = g_y · h^T,   g_h = V^T g_y', ['g_y', 'h', 'V'], { 'G_V': [gV, 'gradient of the weights V'], 'g_h': [gh, 'gradient that travels on to the hidden units'] }, 'Each layer produces two gradients: one for its weights, one for its input.', { 'G_V': (i, j) => `${N3(gy)} · ${N3(h[j])} = ${N3(gV[0][j])}`, 'g_h': (i, j) => `${N1(V[0][j])} · (${N3(gy)}) = ${N3(gh[j])}` });
    s('Backward: activation', 'g_a = g_h ⊙ [a > 0]', ['g_h', 'a'], { 'g_a': [ga, 'units that were off pass nothing back'] }, '');
    s('Backward: first layer', 'G_W = g_a x^T', ['g_a', 'x'], { 'G_W': [gW, 'gradient of the weights W'] }, '', (i, j) => `(${N3(ga[i])})(${N1(x[j])}) = ${N3(gW[i][j])}`);
    s('Update', 'W ← W − η · G_W,   V ← V − η · G_V', ['W', 'V', 'G_W', 'G_V'], { W: [W2], V: [V2] }, `η = ${c.lr}.  The loss falls from ${N5(L)} to ${N5((y2 - t) ** 2 / 2)}`, { W: (i, j) => `${N1(W[i][j])} − ${c.lr} · (${N3(gW[i][j])}) = ${N3(W2[i][j])}` });
  }
});

add('adamw', {
  t: 'AdamW: two running averages for every weight',
  task: 'Adam remembers the average gradient and the average squared gradient. Dividing one by the root of the other gives every weight a step of about the same size. Weight decay is applied on its own, outside of that division.',
  ctl: [{ k: 't', label: 'Step number', v: 1, o: [[1, '1 (first)'], [10, '10'], [1000, '1000']] }, { k: 'wd', label: 'Weight decay', v: 0.1, o: [[0, '0'], [0.01, '0.01'], [0.1, '0.1']] }],
  given: c => ({ w: [[0.8, -0.3, 1.5, 0.02], 'Weights.', { d: 3 }], g: [[0.5, -0.002, 0.03, 4.0], 'Gradients of very different size.', { d: 3 }], m: [c.t === 1 ? [0, 0, 0, 0] : [0.4, -0.001, -0.02, 3.0], 'Running mean of the gradients.', { d: 4 }], v: [c.t === 1 ? [0, 0, 0, 0] : [0.2, 5e-6, 0.001, 12], 'Running mean of the squared gradients.', { d: 7 }] }),
  run({ w, g, m, v }, c, s) {
    const lr = 0.01, b1 = 0.9, b2 = 0.999, m2 = m.map((k, i) => b1 * k + (1 - b1) * g[i]), v2 = v.map((k, i) => b2 * k + (1 - b2) * g[i] ** 2), c1 = 1 - b1 ** c.t, c2 = 1 - b2 ** c.t, mh = m2.map(k => k / c1), vh = v2.map(k => k / c2), d = mh.map((k, i) => k / (Math.sqrt(vh[i]) + 1e-8)), w1 = w.map(k => k * (1 - lr * c.wd)), w2 = w1.map((k, i) => k - lr * d[i]);
    s('Average the gradients', 'm ← β_1 · m + (1 − β_1) · g', ['m', 'g'], { m: [m2] }, 'β_1 = 0.9: about the last ten steps', (i, j) => `0.9 · (${N4(m[j])}) + 0.1 · (${N3(g[j])}) = ${N4(m2[j])}`);
    s('Average the squares', 'v ← β_2 · v + (1 − β_2) · g^2', ['v', 'g'], { v: [v2] }, 'β_2 = 0.999: about the last thousand steps', (i, j) => `0.999 · ${n(v[j], 7)} + 0.001 · (${N3(g[j])})^2 = ${n(v2[j], 7)}`);
    s('Correct for the start at zero', 'm̂ = @{m}{1 − β_1^t},   v̂ = @{v}{1 − β_2^t}', ['m', 'v'], { 'm̂': [mh, 'unbiased mean', { d: 4 }], 'v̂': [vh, 'unbiased mean square', { d: 7 }] }, `t = ${c.t}:  1 − 0.9^t = ${N4(c1)},  1 − 0.999^t = ${N4(c2)}`);
    s('Divide', 'd = @{m̂}{√v̂ + ε}', ['m̂', 'v̂'], { d: [d, 'direction; its entries are about ±1 or smaller'] }, 'The gradients differed by a factor of 2,000. These numbers do not.', (i, j) => `@{${N4(mh[j])}}{√${n(vh[j], 7)}} = ${N3(d[j])}`);
    s('Decay the weights', 'w ← w · (1 − η · λ)', ['w'], { w: [w1, null, { d: 5 }] }, `η = ${lr}, λ = ${c.wd}. This does not pass through the division; that is the W in AdamW.`);
    s('Step', 'w ← w − η · d', ['w', 'd'], { w: [w2, null, { d: 5 }] }, 'Memory: m and v need as much space as the weights, each.', (i, j) => `${N5(w1[j])} − ${lr} · (${N3(d[j])}) = ${N5(w2[j])}`);
  }
});

add('muon', {
  t: 'Muon: an update that treats all directions alike',
  task: 'The gradient of a weight matrix is often dominated by one or two directions. Muon replaces it by the nearest matrix whose singular values are all about 1, with a few matrix products and no SVD.',
  ctl: [{ k: 'k', label: 'Newton–Schulz steps', v: 5, o: [[1, '1'], [3, '3'], [5, '5']] }],
  given: () => ({ W: [[[0.5, -0.2, 0.3], [0.1, 0.6, -0.4]], 'Weight matrix of a hidden layer.', { d: 1 }], G: [[[2.0, 1.8, -1.9], [0.3, 0.9, -0.4]], 'Its gradient (momentum included).', { d: 1 }] }),
  run({ W, G }, c, s) {
    const sv = A => { const M = mul(A, T(A)), tr = M[0][0] + M[1][1], de = M[0][0] * M[1][1] - M[0][1] * M[1][0], q = Math.sqrt(Math.max(0, tr * tr / 4 - de)); return [Math.sqrt(tr / 2 + q), Math.sqrt(Math.max(0, tr / 2 - q))]; }, f = Math.sqrt(sum(sq(G))), X0 = map(G, v => v / f); let X = X0; const h = [sv(X)], st = X => { const M = mul(X, T(X)), A = mul(M, X), B = mul(M, A); return map(X, (v, i, j) => 3.4445 * v - 4.775 * A[i][j] + 2.0315 * B[i][j]); }; const X1 = st(X0); for (let i = 0; i < c.k; i++) { X = st(X); h.push(sv(X)); }
    s('Look at the singular values', 'σ = singular values of G', ['G'], { σ: [sv(G), 'strength of the two directions of the gradient'] }, `ratio ${N1(sv(G)[0] / sv(G)[1])}: one direction would get almost the whole update`);
    s('Scale', 'X = @{G}{‖G‖_F}', ['G'], { X: [X0, 'the same matrix with length 1'] }, `‖G‖_F = ${N3(f)}`);
    s('One Newton–Schulz step', 'X ← 3.4445 X − 4.775 (X X^T) X + 2.0315 (X X^T)^2 X', ['X'], { X: [X1] }, `singular values ${list(sv(X0))} → ${list(sv(X1))}`);
    s('Repeat', 'X ← 3.4445 X − 4.775 (X X^T) X + 2.0315 (X X^T)^2 X', ['X'], { X: [X], 'σ_X': [T(h), 'singular values after each step', { r: ['first', 'second'], c: h.map((_, i) => 'step ' + i) }] }, `after ${c.k} step${c.k > 1 ? 's' : ''}. They are pushed towards 1 and stay between about 0.7 and 1.2.`);
    s('Update', 'W ← W − η · X', ['W', 'X'], { W: [zip(W, X, (a, b) => a - 0.1 * b)] }, 'η = 0.1.  Embeddings, norms and the output layer are still trained with AdamW.');
  }
});

add('lrsched', {
  t: 'Learning-rate schedule: warm up, then decay',
  task: 'The learning rate rises from zero while the optimizer collects its statistics, and falls along a cosine so that the last steps are small.',
  ctl: [{ k: 'w', label: 'Warm-up steps', v: 100, o: [[0, '0'], [100, '100'], [300, '300']] }, { k: 'm', label: 'Decay', v: 'cos', o: [['cos', 'Cosine'], ['lin', 'Linear'], ['const', 'Constant']] }],
  given: () => ({ t: [[0, 50, 100, 300, 550, 800, 1000], 'Steps at which we look.', 'int32'], η: [[3e-4, 3e-5], 'Highest and lowest learning rate.', { d: 6, c: ['max', 'min'] }] }),
  run({ t, η }, c, s) {
    const N = 1000, [hi, lo] = η, cc = { c: t.map(v => 't ' + v) }, a = t.map(v => c.w ? Math.min(1, v / c.w) : 1), p = t.map(v => clip((v - c.w) / (N - c.w), 0, 1)), f = p.map(v => c.m === 'cos' ? (1 + Math.cos(Math.PI * v)) / 2 : c.m === 'lin' ? 1 - v : 1), lr = f.map((v, i) => t[i] < c.w ? a[i] * hi : lo + (hi - lo) * v);
    s('Warm-up factor', 'a = min(1, @{t}{t_w})', ['t'], { a: [a, 'rises from 0 to 1', cc] }, `t_w = ${c.w}`);
    s('Progress after the warm-up', 'p = clip(@{t − t_w}{N − t_w}, 0, 1)', ['t'], { p: [p, 'from 0 to 1', cc] }, `N = ${N}`, (i, j) => `clip((${t[j]} − ${c.w}) / ${N - c.w}, 0, 1) = ${N3(p[j])}`);
    s('Decay factor', { cos: 'f = ½ (1 + cos(π p))', lin: 'f = 1 − p', const: 'f = 1' }[c.m], ['p'], { f: [f, 'from 1 to 0', cc] }, '');
    s('Learning rate', 'lr = a · η_{max}  during warm-up,   η_{min} + (η_{max} − η_{min}) · f  afterwards', ['a', 'f', 'η'], { lr: [lr, 'learning rate at each step', { d: 7, ...cc }] }, '', (i, j) => t[j] < c.w ? `${N3(a[j])} · 0.0003 = ${n(lr[j], 7)}` : `0.00003 + 0.00027 · ${N3(f[j])} = ${n(lr[j], 7)}`);
  }
});

add('accum', {
  t: 'Gradient accumulation and clipping: a large batch in small pieces',
  task: 'A batch of four does not fit into memory. It is processed in two halves, the gradients are added, and one step is taken. Before the step, the gradient is shortened if it is too long.',
  ctl: [{ k: 'c', label: 'Largest gradient length', v: 1, o: [[0.5, '0.5'], [1, '1.0'], [100, 'no clipping']] }],
  given: () => ({ X: [[[1.0, 0.5], [-0.8, 1.2], [0.3, -1.5], [2.0, 0.4]], 'Batch of four inputs.', { d: 1 }], y: [[1.0, 0.2, -0.5, 1.8], 'Targets.', { d: 1 }], w: [[0.2, -0.1], 'Weights of a linear model.', { d: 1 }] }),
  run({ X, y, w }, c, s) {
    const e = X.map((r, i) => dot(r, w) - y[i]), g = I => [0, 1].map(k => mean(I.map(i => e[i] * X[i][k]))), g1 = g([0, 1]), g2 = g([2, 3]), G = g1.map((v, i) => (v + g2[i]) / 2), F = g([0, 1, 2, 3]), L = norm(G), k = Math.min(1, c.c / L), Gc = G.map(v => v * k);
    s('Errors of the whole batch', 'e = X w − y', ['X', 'w', 'y'], { e: [e, 'prediction minus target'] }, '');
    s('First half', 'g_1 = @{1}{2} Σ_{i=1,2} e_i · X_i', ['e', 'X'], { 'g_1': [g1, 'mean gradient of samples 1 and 2'] }, 'Its activations are freed before the second half starts.');
    s('Second half', 'g_2 = @{1}{2} Σ_{i=3,4} e_i · X_i', ['e', 'X'], { 'g_2': [g2, 'mean gradient of samples 3 and 4'] }, '');
    s('Add up', 'G = @{g_1 + g_2}{2}', ['g_1', 'g_2'], { G: [G, 'gradient of the full batch'] }, `computed in one go: ${list(F)}. The division by the number of pieces is the part that is often forgotten.`);
    s('Clip', 'ℓ = ‖G‖,   G ← G · min(1, @{c}{ℓ})', ['G'], { ℓ: [L, 'length of the gradient'], G: [Gc] }, `factor ${N3(k)}. The direction does not change.`);
    s('Step', 'w ← w − η · G', ['w', 'G'], { w: [w.map((v, i) => v - 0.1 * Gc[i])] }, 'η = 0.1');
  }
});

add('initvar', {
  t: 'Initialisation: keep the signal the same size through the layers',
  task: 'Every layer multiplies the variance of its input by a factor. If that factor is not 1, the signal dies out or explodes after a few dozen layers. The right size of the first random weights makes it 1.',
  ctl: [{ k: 'g', label: 'Weight standard deviation', v: 'he', o: [['small', '0.02'], ['he', 'He: √(2 / n)'], ['big', '0.12']] }],
  given: () => ({ n: [512, 'Inputs of each neuron.', 'count'], 'v_0': [1.0, 'Mean square of the input.', { d: 1 }] }),
  run({ n: N, 'v_0': v0 }, c, s) {
    const sd = c.g === 'he' ? Math.sqrt(2 / N) : c.g === 'small' ? 0.02 : 0.12, a = N * sd * sd, k = a / 2, D = [0, 1, 2, 5, 10, 20, 50], q = D.map(d => v0 * k ** d), cc = { c: D.map(d => 'layer ' + d) };
    s('Choose the spread of the weights', c.g === 'he' ? 'σ = √(@{2}{n})' : 'σ = a fixed number', c.g === 'he' ? ['n'] : [], { σ: [sd, 'standard deviation of the random weights', { d: 5 }] }, '');
    s('What a linear layer does to the variance', 'a = n · σ^2', ['n', 'σ'], { a: [a, 'factor: n products are added, each with variance σ^2 · E[x^2]', { d: 4 }] }, `${N} · ${N5(sd)}^2 = ${N4(a)}`);
    s('What the ReLU does', 'k = @{a}{2}', ['a'], { k: [k, 'half of a symmetric signal is cut away', { d: 4 }] }, `factor of one whole layer: ${N4(k)}`);
    s('Repeat for many layers', 'v_d = v_0 · k^{d}', ['v_0', 'k'], { 'v_d': [q, 'mean square after d layers', { d: 3, ...cc }] }, `after 50 layers: ${N3(q[6])}`, (i, j) => `${N1(v0)} · ${N4(k)}^{${D[j]}} = ${N3(q[j])}`);
    s('Residual networks need one more correction', 'σ_{out} = @{σ}{√(2L)}', ['σ'], { 'σ_{out}': [[12, 48].map(L => sd / Math.sqrt(2 * L)), 'spread of the last weight of each block', { d: 6, c: ['L = 12', 'L = 48'] }] }, 'With 2L additions onto the residual stream, the variance would grow by one unit each time.');
  }
});

add('focal', {
  t: 'Focal loss: stop counting the easy examples',
  task: 'A detector sees thousands of background boxes for each object. Each one has a small loss, but together they drown the few that matter. Focal loss multiplies the loss by (1 − p)^γ, which is tiny for examples that are already right.',
  ctl: [{ k: 'γ', label: 'Focusing γ', v: 2, o: [[0, '0 (cross-entropy)'], [1, '1'], [2, '2'], [5, '5']] }],
  given: () => ({ p: [[0.9, 0.3, 0.02, 0.01, 0.4], 'Predicted probability of “object”.', { d: 2, c: ['object', 'object', 'backgr.', 'backgr.', 'backgr.'] }], y: [[1, 1, 0, 0, 0], 'Truth.', { ty: 'int32', fix: 1 }], N: [[1, 1, 5000, 4000, 10], 'How many boxes of this kind there are.', { ty: 'count' }] }),
  run({ p, y, N }, c, s) {
    const cc = { c: ['object', 'object', 'backgr.', 'backgr.', 'backgr.'] }, q = p.map((v, i) => y[i] ? v : 1 - v), a = y.map(v => v ? 0.25 : 0.75), ce = q.map(v => -Math.log(v)), w = q.map(v => (1 - v) ** c.γ), fl = ce.map((v, i) => a[i] * w[i] * v), sh = (l) => { const t = l.map((v, i) => v * N[i]); return t.map(v => v / sum(t)); };
    s('Probability of the right answer', 'p_t = p  if y = 1,   1 − p  if y = 0', ['p', 'y'], { 'p_t': [q, 'high for easy examples', { d: 2, ...cc }] }, '');
    s('Cross-entropy', 'CE = −ln p_t', ['p_t'], { CE: [ce, 'ordinary loss', { d: 4, ...cc }] }, '', (i, j) => `−ln ${N2(q[j])} = ${N4(ce[j])}`);
    s('Who dominates the sum?', 's = @{N · CE}{Σ N · CE}', ['N', 'CE'], { s: [sh(ce), 'share of the total loss', cc] }, 'The easy background carries most of the gradient.');
    s('Weight by difficulty', 'w = (1 − p_t)^{γ}', ['p_t'], { w: [w, 'modulating factor', { d: 5, ...cc }] }, `γ = ${c.γ}`, (i, j) => `(1 − ${N2(q[j])})^{${c.γ}} = ${N5(w[j])}`);
    s('Focal loss', 'FL = α_t · w · CE', ['w', 'CE'], { FL: [fl, 'loss for each example; α_t is 0.25 for objects and 0.75 for background', { d: 6, ...cc }] }, '');
    s('Who dominates now?', "s' = @{N · FL}{Σ N · FL}", ['N', 'FL'], { "s'": [sh(fl), 'share of the total loss', cc] }, `the hard cases together: ${N1(100 * (sh(fl)[1] + sh(fl)[4]))} %, from ${N1(100 * (sh(ce)[1] + sh(ce)[4]))} %`);
  }
});

/* ------------------------------------------------------------------ many devices */
add('allreduce', {
  t: 'Ring all-reduce: everyone gets the sum, nobody waits for a leader',
  task: 'Four GPUs each hold a gradient. Each cuts it into four pieces and passes one piece at a time to its neighbour. After six rounds all hold the full sum, and every link has carried the same amount.',
  given: () => ({ G: [[[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400], [1000, 2000, 3000, 4000]], 'Gradients: one row for each GPU, one column for each piece.', { ty: 'int32', r: range(4).map(i => 'GPU ' + i), c: range(4).map(i => 'piece ' + i) }] }),
  run({ G }, c, s) {
    const P = 4, o = { ty: 'int32', r: range(4).map(i => 'GPU ' + i), c: range(4).map(i => 'piece ' + i) }; let B = G;
    const step = (B, t, ad) => { const N = B.map(r => r.slice()), hl = []; range(P).forEach(i => { const ch = ad ? (i - t + 2 * P) % P : (i + 1 - t + 2 * P) % P, d = (i + 1) % P; N[d][ch] = ad ? B[d][ch] + B[i][ch] : B[i][ch]; hl.push(d + ',' + ch); }); return [N, hl]; };
    s('Before the exchange', 'B = G', ['G'], { B: [B, 'buffer of each GPU', o] }, 'In the end every row should hold the column sums.');
    for (let t = 0; t < 3; t++) { const [N, hl] = step(B, t, true); B = N; s(`Reduce, round ${t + 1}: pass a piece on and add it`, 'B_{i+1, k} ← B_{i+1, k} + B_{i, k}', ['B'], { B: [B, null, { ...o, hl: (i, j) => hl.includes(i + ',' + j) }] }, 'Framed: the pieces that have just been received. All links work at the same time.'); }
    s('One finished piece on every GPU', 'done_i = piece i + 1', ['B'], { done: [range(4).map(i => B[i][(i + 1) % 4]), 'complete sums, spread over the ring', { ty: 'int32', c: o.r }] }, 'This half alone is called reduce-scatter.');
    for (let t = 0; t < 3; t++) { const [N, hl] = step(B, t, false); B = N; s(`Gather, round ${t + 1}: pass the finished pieces on`, 'B_{i+1, k} ← B_{i, k}', ['B'], { B: [B, null, { ...o, hl: (i, j) => hl.includes(i + ',' + j) }] }, ''); }
    s('Data sent by each GPU', '2 · @{P − 1}{P} · size', [], { ratio: [[2 * 3 / 4, 2 * 7 / 8, 2 * 63 / 64], 'multiples of the gradient size that each link carries', { d: 3, c: ['4 GPUs', '8 GPUs', '64 GPUs'] }] }, 'It never exceeds 2, however many GPUs take part.');
  }
});

add('zero', {
  t: 'ZeRO and FSDP: each GPU keeps a part of the training state',
  task: 'With plain data parallelism, every GPU stores all weights, gradients and optimizer states. ZeRO cuts them into shards. Before a layer runs, its weights are gathered, and afterwards they are dropped again.',
  ctl: [{ k: 'z', label: 'Stage', v: 3, o: [[0, 'Plain data parallel'], [1, 'ZeRO-1: optimizer'], [2, 'ZeRO-2: + gradients'], [3, 'ZeRO-3 / FSDP: + weights']] }],
  given: () => ({ w: [[0.5, -0.2, 0.8, 0.1], 'Weights of a layer, shared between two GPUs.', { d: 2 }], g: [[[0.4, 0.2, -0.6, 0.0], [0.2, -0.4, -0.2, 0.8]], 'Gradient that each GPU computed on its own data.', { d: 1, r: ['GPU 0', 'GPU 1'] }], N: [7, 'Size of a real model in billions of weights, for the memory estimate.', { d: 0 }] }),
  run({ w, g, N }, c, s) {
    const m = T(g).map(mean), w2 = w.map((v, i) => v - 0.1 * m[i]), P = 8, wt = 4 * N, gr = 4 * N, op = 8 * N, f = (x, on) => on ? x / P : x;
    s('Who owns what', 'shard_0 = w[1..2],   shard_1 = w[3..4]', ['w'], { S: [[w.slice(0, 2), w.slice(2)], 'each GPU keeps one row for good', { d: 2, r: ['GPU 0', 'GPU 1'] }] }, '');
    s('All-gather before the layer runs', 'w = [S_0 | S_1]', ['S'], { 'ŵ': [w, 'the full weights, for a moment, on both GPUs', { d: 2 }] }, c.z === 3 ? 'After the forward pass of this layer they are freed again.' : 'Only stage 3 has to do this. In the other stages the weights stay complete.');
    s('Reduce-scatter the gradients', 'ḡ_i = mean over the GPUs of piece i', ['g'], { 'ḡ': [[m.slice(0, 2), m.slice(2)], 'each GPU receives the mean of its own piece only', { r: ['GPU 0', 'GPU 1'] }] }, '', (i, j) => `(${N1(g[0][2 * i + j])} + ${N1(g[1][2 * i + j])}) / 2 = ${N3(m[2 * i + j])}`);
    s('Each GPU updates its shard', 'S ← S − η · ḡ', ['S', 'ḡ'], { S: [[w2.slice(0, 2), w2.slice(2)], null, { d: 3, r: ['GPU 0', 'GPU 1'] }] }, 'η = 0.1. The optimizer states m and v exist only for the own shard.');
    s('Same result as one GPU', 'w_{new} = w − η · mean(g)', ['w', 'g'], { 'w_{new}': [w2, 'both rows of S, one after the other'] }, '');
    s('Memory of each GPU', 'M = weights + gradients + optimizer states', ['N'], { GB: [[f(wt, c.z >= 3), f(gr, c.z >= 2), f(op, c.z >= 1), f(wt, c.z >= 3) + f(gr, c.z >= 2) + f(op, c.z >= 1)], 'GB on each of 8 GPUs, with 4 bytes for each weight and gradient and 8 for Adam', { d: 1, c: ['weights', 'gradients', 'Adam', 'sum'] }] }, `plain data parallelism needs ${16 * N} GB`);
  }
});

add('tensorpar', {
  t: 'Tensor parallelism: cut the matrix, not the batch',
  task: 'A weight matrix is too large for one GPU. The first layer of a block is cut by output columns, the second by input rows. Then only one exchange is needed for the two layers.',
  given: () => ({ X: [[[1.0, 2.0], [0.5, -1.0]], 'Input, the same on both GPUs: 2 tokens × 2 features.', { d: 1 }], A: [[[0.5, -0.3, 0.8, 0.1], [0.2, 0.7, -0.4, 0.6]], 'First weight: 2 × 4.', { d: 1 }], B: [[[0.3, 0.1], [-0.2, 0.5], [0.6, 0.4], [0.7, -0.1]], 'Second weight: 4 × 2.', { d: 1 }] }),
  run({ X, A, B }, c, s) {
    const rl = M => map(M, v => Math.max(0, v)), A1 = A.map(r => r.slice(0, 2)), A2 = A.map(r => r.slice(2)), B1 = B.slice(0, 2), B2 = B.slice(2), H1 = rl(mul(X, A1)), H2 = rl(mul(X, A2)), Y1 = mul(H1, B1), Y2 = mul(H2, B2), Y = mul(rl(mul(X, A)), B);
    s('Cut the first matrix by columns', 'A = [A_1 | A_2]', ['A'], { 'A_1': [A1, 'on GPU 1', { d: 1 }], 'A_2': [A2, 'on GPU 2', { d: 1 }] }, '');
    s('Cut the second matrix by rows', 'B = [B_1 ; B_2]', ['B'], { 'B_1': [B1, 'on GPU 1', { d: 1 }], 'B_2': [B2, 'on GPU 2', { d: 1 }] }, 'The cuts fit together: what GPU 1 computes in the first layer is what it needs in the second.');
    s('GPU 1 works alone', 'H_1 = ReLU(X A_1),   Y_1 = H_1 B_1', ['X', 'A_1', 'B_1'], { 'H_1': [H1, 'half of the hidden features'], 'Y_1': [Y1, 'a part of every output number'] }, '');
    s('GPU 2 works alone', 'H_2 = ReLU(X A_2),   Y_2 = H_2 B_2', ['X', 'A_2', 'B_2'], { 'H_2': [H2, 'the other half'], 'Y_2': [Y2, 'the other part'] }, '');
    s('One all-reduce', 'Y = Y_1 + Y_2', ['Y_1', 'Y_2'], { Y: [zip(Y1, Y2, (a, b) => a + b), 'output, now on both GPUs'] }, '', (i, j) => `${N3(Y1[i][j])} ${sg(Y2[i][j], 3)} = ${N3(Y[i][j])}`);
    s('Compare with a single GPU', 'Y* = ReLU(X A) B', ['X', 'A', 'B'], { 'Y*': [Y, 'the same numbers'] }, 'Sent for each token: d numbers for each block and direction. That is why the GPUs of one group should share a fast link.');
  }
});

add('pipeline', {
  t: 'Pipeline parallelism: an assembly line for layers',
  task: 'Each GPU holds a few layers. The batch is cut into micro-batches so that the GPUs can work on different ones at the same time. At the start and the end some have nothing to do: the bubble.',
  ctl: [{ k: 'm', label: 'Micro-batches', v: 4, o: [[1, '1'], [2, '2'], [4, '4'], [8, '8']] }],
  given: () => ({ S: [3, 'Number of GPUs, called stages.', 'int32'] }),
  run({ S }, c, s) {
    S = clip(S, 1, 6); const m = c.m, L = m + S - 1, F = range(S).map(i => range(L).map(t => t - i >= 0 && t - i < m ? t - i + 1 : 0)), rr = range(S).map(i => 'GPU ' + (i + 1)), cc = range(L).map(t => 't ' + (t + 1)), idle = flat(F).filter(v => !v).length, u = m / L;
    s('When does each GPU work on which piece?', 'F_{it} = t − i,   if that is a micro-batch', ['S'], { F: [F, 'number of the micro-batch, 0 for idle', { ty: 'int32', r: rr, c: cc }] }, `${m} micro-batch${m > 1 ? 'es' : ''} on ${S} stages`);
    s('Length of the schedule', 'T = m + S − 1', ['S'], { T: [L, 'time slots of the forward pass', 'int32'] }, `${m} + ${S} − 1 = ${L}. The backward pass looks the same, mirrored.`);
    s('Count the idle slots', 'idle = Σ [F = 0]', ['F'], { idle: [idle, 'slots in which a GPU waits', 'int32'] }, `${idle} of ${S * L}`);
    s('Efficiency', 'u = @{m}{m + S − 1}', ['T'], { u: [u, 'share of the time that is used'] }, `bubble: ${N1(100 * (1 - u))} %`);
    s('Try other splits', 'u(m) for the same stages', ['S'], { 'u(m)': [[1, 2, 4, 8, 16, 32].map(k => k / (k + S - 1)), 'efficiency for more micro-batches', { c: [1, 2, 4, 8, 16, 32].map(k => 'm = ' + k) }] }, 'More pieces mean a smaller bubble, but more activations to keep and smaller matrix products.');
  }
});
})();
