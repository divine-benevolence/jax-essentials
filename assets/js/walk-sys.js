/* walk-sys.js: vectors, memory, serving, and world models in latent space. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, n, sg, list, norm } = WALK.h, add = WALK.add;
const N0 = x => n(x, 0), N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), sub = (A, B) => zip(A, B, (x, y) => x - y);

add('simd', {
  t: 'A loop with an if, four lanes at a time',
  task: 'Ten numbers, and a rule: double the positive ones, set the others to zero, and add everything up. A vector unit does four at once. The if becomes a mask, and the last two numbers do not fill a vector.',
  ctl: [{ k: 'L', label: 'Lanes', v: 4, o: [[2, '2'], [4, '4'], [8, '8']] }],
  given: () => ({ x: [[3, -1, 4, 1, -5, 9, -2, 6, 5, -3], 'Ten numbers.', { ty: 'int32' }] }),
  run({ x }, c, s) {
    const L = c.L, V = Math.ceil(10 / L), X = range(V).map(i => range(L).map(j => x[i * L + j] === undefined ? 0 : x[i * L + j])), A = range(V).map(i => range(L).map(j => i * L + j < 10 ? 1 : 0)), M = map(X, v => v > 0 ? 1 : 0), D = map(X, v => 2 * v), Y = zip(D, zip(M, A, (a, b) => a * b), (a, b) => a * b), S = T(Y).map(sum), rr = { r: range(V).map(i => 'vector ' + (i + 1)), c: range(L).map(i => 'lane ' + (i + 1)), ty: 'int32' };
    s('Load', 'X = x in rows of L', ['x'], { X: [X, 'one vector register for each row; missing numbers are 0', rr], A: [A, 'active lanes: the tail mask', { ...rr, ty: 'bool' }] }, `L = ${L}: ${V} vectors instead of 10 numbers`);
    s('Compare: the if becomes a mask', 'M = [X > 0]', ['X'], { M: [M, 'one bit for each lane', { ...rr, ty: 'bool' }] }, 'No jump, so the processor has nothing to guess.');
    s('Compute both sides', 'D = 2 · X', ['X'], { D: [D, 'result of the “then” side, for every lane', rr] }, 'Also for lanes that will not use it. That is fine as long as it has no side effects.');
    s('Blend', 'Y = D  where M and A,   0 elsewhere', ['D', 'M', 'A'], { Y: [Y, 'result of the loop body', rr] }, '', (i, j) => `${M[i][j] && A[i][j] ? D[i][j] : 0}`);
    s('Add up the rows', 'S = Σ_{vectors} Y', ['Y'], { S: [S, 'one partial sum in each lane', { ty: 'int32', c: rr.c }] }, 'Vertical additions are fast.');
    s('Add up the lanes', 'r = Σ_{lanes} S', ['S'], { r: [sum(S), 'final sum', 'int32'] }, `the loop gives ${sum(x.map(v => v > 0 ? 2 * v : 0))}. For floats the order of the additions changes the last digits, which is why a compiler asks for permission.`);
  }
});

add('strides', {
  t: 'Strides and broadcasting: a tensor is a list and a rule',
  task: 'In memory a matrix is one long list. Its strides say how far to jump for the next row and the next column. Transposing or repeating it changes only the strides and copies nothing.',
  given: () => ({ m: [[1, 2, 3, 4, 5, 6], 'The list in memory.', { ty: 'int32' }], b: [[10, 20, 30], 'A row vector.', { ty: 'int32' }] }),
  run({ m, b }, c, s) {
    const a = [[0, 1, 2], [3, 4, 5]], X = map(a, k => m[k]), at = T(a), ab = [[0, 1, 2], [0, 1, 2]], o = 'int32';
    s('The rule for a 2 × 3 matrix', 'address = 3 · i + 1 · j', ['m'], { address: [a, 'position in the list; strides (3, 1)', o], X: [X, 'the matrix we see', o] }, '', { X: (i, j) => `m[3 · ${i} + ${j}] = m[${a[i][j]}] = ${X[i][j]}` });
    s('Transpose by swapping the strides', "address' = 1 · i + 3 · j", ['m'], { "address'": [at, 'strides (1, 3) on the same list', o], 'X^T': [T(X), 'no number was moved', o] }, 'The numbers are no longer next to each other in a row. .contiguous() would copy them into order.');
    s('Broadcast a row vector', 'address_b = 0 · i + 1 · j', ['b'], { address_b: [ab, 'stride 0: every row reads the same three numbers', o], B: [map(ab, k => b[k]), 'looks like a 2 × 3 matrix and takes the memory of 3 numbers', o] }, '');
    s('Add', 'Y = X + B', ['X', 'B'], { Y: [zip(X, map(ab, k => b[k]), (p, q) => p + q), 'a new tensor', o] }, '', (i, j) => `${X[i][j]} + ${b[j]} = ${X[i][j] + b[j]}`);
    s('Which shapes fit?', 'compare from the right: equal, or one of them is 1', [], { ok: [[1, 1, 0], '1 if the pair of shapes can be broadcast', { ty: 'bool', c: ['(2,3) + (3)', '(2,3) + (2,1)', '(2,3) + (2)'] }] }, 'The last one fails: 3 against 2.');
  }
});

add('autodiff', {
  t: 'Forward and reverse mode: two ways through the same graph',
  task: 'The function y = sin(x₁ · x₂) + x₂² is a chain of four small operations. Forward mode carries the effect of one input to the end. Reverse mode carries the interest of the output back to all inputs.',
  given: () => ({ x: [[1.5, 0.5], 'Inputs.', { d: 1, c: ['x_1', 'x_2'] }] }),
  run({ x }, c, s) {
    const [a, b] = x, v1 = a * b, v2 = Math.sin(v1), v3 = b * b, y = v2 + v3, nm = { c: ['v_1', 'v_2', 'v_3', 'y'] }, d1 = [b, 0], d2 = d1.map(v => v * Math.cos(v1)), J1 = [b, Math.cos(v1) * b, 0, Math.cos(v1) * b], J2 = [a, Math.cos(v1) * a, 2 * b, Math.cos(v1) * a + 2 * b], w1 = Math.cos(v1); void d2;
    s('Run the function and keep every step', 'v_1 = x_1 · x_2,   v_2 = sin v_1,   v_3 = x_2^2,   y = v_2 + v_3', ['x'], { v: [[v1, v2, v3, y], 'the tape', { d: 4, ...nm }] }, '');
    s('Forward mode, for x_1', 'v̇ = ∂v/∂x_1,   computed along with v', ['x', 'v'], { 'v̇': [J1, 'effect of x_1 on every step', { d: 4, ...nm }] }, 'It starts with (1, 0) at the inputs.');
    s('Forward mode, for x_2', 'v̇ = ∂v/∂x_2', ['x', 'v'], { "v̇'": [J2, 'effect of x_2 on every step', { d: 4, ...nm }] }, 'A second pass is needed: one for each input.');
    s('Reverse mode: start at the end', 'v̄ = ∂y/∂v,   from right to left', ['v'], { 'v̄': [[w1, 1, 1, 1], 'how much y reacts to every step', { d: 4, ...nm }] }, 'ȳ = 1,  then v̄_2 = v̄_3 = ȳ,  then v̄_1 = v̄_2 · cos v_1');
    s('Arrive at all inputs at once', 'x̄_1 = v̄_1 · x_2,   x̄_2 = v̄_1 · x_1 + v̄_3 · 2 x_2', ['v̄', 'x'], { 'x̄': [[w1 * b, w1 * a + 2 * b], 'gradient, from a single pass', { d: 4, c: ['x_1', 'x_2'] }] }, 'x_2 is used twice, and its two shares are added.', (i, j) => j ? `${N4(w1)} · ${N1(a)} + 1 · 2 · ${N1(b)} = ${N4(w1 * a + 2 * b)}` : `${N4(w1)} · ${N1(b)} = ${N4(w1 * b)}`);
    s('Which one is cheaper?', 'passes: forward = number of inputs,   reverse = number of outputs', [], { passes: [[1e6, 1], 'for a loss with a million parameters', { ty: 'count', c: ['forward', 'reverse'] }] }, 'Reverse mode has to keep the tape in memory. In JAX these are jvp and vjp.');
  }
});

add('vnni', {
  t: 'One int8 dot-product instruction, from the inside',
  task: 'A processor with VNNI multiplies 64 pairs of bytes in one instruction and adds them in groups of four. Here is one register of 16 bytes: four groups.',
  given: () => ({ a: [[12, 200, 33, 5, 90, 18, 255, 17, 0, 64, 101, 3, 77, 21, 9, 150], 'Activations, unsigned 8-bit.', { ty: 'uint8' }], w: [[-3, 25, 100, -128, 7, -9, 127, 44, 12, -60, 5, 81, -2, 30, 99, -45], 'Weights, signed 8-bit.', { ty: 'int8' }], s: [[1000, 0, -500, 20], 'Running sums, 32-bit.', { ty: 'int32' }] }),
  run({ a, w, s: ac }, c, s) {
    const G = v => range(4).map(i => v.slice(4 * i, 4 * i + 4)), A = G(a), W = G(w), P = zip(A, W, (x, y) => x * y), S = P.map(sum), g = { r: range(4).map(i => 'lane ' + (i + 1)), ty: 'int32' }, pr = P.map(r => [r[0] + r[1], r[2] + r[3]]), sat = pr.map(r => r.map(v => clip(v, -32768, 32767))), zc = W.map(r => 128 * sum(r));
    s('Four bytes form a group', 'A = a in groups of 4,   W = w in groups of 4', ['a', 'w'], { A: [A, 'activations', { ...g, ty: 'uint8' }], W: [W, 'weights', { ...g, ty: 'int8' }] }, '');
    s('Multiply', 'P = A ⊙ W', ['A', 'W'], { P: [P, 'products need 16 bits', { ...g, ty: 'int16' }] }, '', (i, j) => `${A[i][j]} · (${N0(W[i][j])}) = ${N0(P[i][j])}`);
    s('Add each group and the old sum', 'S = Σ_{group} P + s', ['P', 's'], { S: [S.map((v, i) => v + ac[i]), 'new 32-bit sums', { ty: 'int32', c: g.r }] }, 'All of this is one instruction: vpdpbusd.', (i, j) => `${P[j].map(N0).join(' + ').replace(/\+ −/g, '− ')} ${sg(ac[j], 0)} = ${N0(S[j] + ac[j])}`);
    s('What the older instruction did', 'pairs = P_1 + P_2,   P_3 + P_4,   cut off at ±32,767', ['P'], { pairs: [pr, 'sums of two products', g], cut: [sat, 'what 16 bits can hold; framed values were cut off', { ...g, ty: 'int16', hl: (i, j) => sat[i][j] !== pr[i][j] }] }, 'maddubs added only pairs, in 16 bits, and could overflow without a warning.');
    s('When both sides are signed', "Σ a·w = Σ (a + 128)·w − 128 · Σ w", ['W'], { z: [zc, 'correction, computed once when the weights are packed', { ty: 'int32', c: g.r }] }, 'The instruction wants unsigned activations, so signed ones are shifted by 128 and the shift is taken out again.');
  }
});

add('gemm', {
  t: 'Tiled matrix product: finish a block while it is in the cache',
  task: 'The product of two 4 × 4 matrices is cut into 2 × 2 tiles. Each tile of the result is a sum of tile products. The arithmetic is the same, but the numbers that are needed stay close at hand.',
  given: () => ({ A: [[[1, 2, 0, 1], [3, 1, 2, 0], [0, 1, 1, 2], [2, 0, 1, 1]], 'Left matrix.', { ty: 'int32' }], B: [[[2, 0, 1, 1], [1, 1, 0, 2], [0, 3, 1, 0], [1, 0, 2, 1]], 'Right matrix.', { ty: 'int32' }] }),
  run({ A, B }, c, s) {
    const t = (M, i, j) => [0, 1].map(a => [0, 1].map(b => M[2 * i + a][2 * j + b])), A0 = t(A, 0, 0), A1 = t(A, 0, 1), B0 = t(B, 0, 0), B1 = t(B, 1, 0), P0 = mul(A0, B0), P1 = mul(A1, B1), C = mul(A, B), o = 'int32';
    s('Cut out the tiles for one block of the result', 'A_1 = A[0:2, 0:2],   A_2 = A[0:2, 2:4]', ['A'], { 'A_1': [A0, 'first tile of the row', o], 'A_2': [A1, 'second tile of the row', o] }, '');
    s('And from the right matrix', 'B_1 = B[0:2, 0:2],   B_2 = B[2:4, 0:2]', ['B'], { 'B_1': [B0, 'first tile of the column', o], 'B_2': [B1, 'second tile of the column', o] }, 'Real kernels copy them into one compact piece of memory (packing).');
    s('First tile product', 'C_{00} = A_1 B_1', ['A_1', 'B_1'], { 'C_{00}': [P0, 'partial result, held in registers', o] }, '', (i, j) => `${A0[i][0]}·${B0[0][j]} + ${A0[i][1]}·${B0[1][j]} = ${P0[i][j]}`);
    s('Second tile product, added on top', 'C_{00} ← C_{00} + A_2 B_2', ['C_{00}', 'A_2', 'B_2'], { 'C_{00}': [zip(P0, P1, (x, y) => x + y)] }, 'This is a fused multiply-add in hardware.', (i, j) => `${P0[i][j]} + ${P1[i][j]} = ${P0[i][j] + P1[i][j]}`);
    s('The other three blocks in the same way', 'C = A B', ['A', 'B'], { C: [C, 'full result; the block from above is framed', { ty: o, hl: (i, j) => i < 2 && j < 2 }] }, '');
    s('Why it helps', 'loads ≈ @{N^3}{line · tile}  instead of  N^3', [], { loads: [[512 ** 3 / 1e6, 2 * 512 ** 3 / (16 * 32) / 1e6], 'million cache lines loaded for N = 512, a simple estimate', { d: 2, c: ['column by column', 'tiles of 32'] }] }, 'Both do 134 million multiplications.');
  }
});

add('paging', {
  t: 'Paged KV cache: small blocks and a table',
  task: 'Nobody knows how long an answer will be. Reserving the maximum for each request wastes most of the memory. PagedAttention hands out small blocks when they are needed, and requests with the same beginning share theirs.',
  ctl: [{ k: 'n', label: 'Tokens in one block', v: 4, o: [[2, '2'], [4, '4'], [8, '8']] }],
  given: () => ({ L: [[10, 13, 9], 'Present length of three requests in tokens.', { ty: 'int32', c: ['req 1', 'req 2', 'req 3'] }], p: [[0, 8, 8], 'How many first tokens each shares with request 1.', { ty: 'int32', c: ['req 1', 'req 2', 'req 3'] }], M: [32, 'Longest answer allowed.', 'int32'] }),
  run({ L, p, M }, c, s) {
    const cc = { c: ['req 1', 'req 2', 'req 3'] }, B = L.map(v => Math.ceil(v / c.n)), sh = p.map(v => Math.floor(v / c.n)); let nx = B[0]; const mb = Math.max(...B), tb = B.map((b, i) => range(mb).map(k => k >= b ? '–' : i && k < sh[i] ? k : i ? nx++ : k)), used = nx, tot = sum(L) - sum(sh) * c.n, rc = range(used).map(k => flat(tb).filter(v => v === k).length);
    s('The simple way: reserve the maximum', 'R = M · requests', ['M', 'L'], { R: [M * 3, 'token places reserved', 'count'], u: [sum(L) / (M * 3), 'share that is used'] }, `${sum(L)} of ${M * 3} places hold something`);
    s('Blocks needed', 'B = ⌈@{L}{n}⌉', ['L'], { B: [B, 'blocks for each request', { ty: 'int32', ...cc }] }, `n = ${c.n}`, (i, j) => `⌈${L[j]} / ${c.n}⌉ = ${B[j]}`);
    s('Whole blocks that can be shared', 'S = ⌊@{p}{n}⌋', ['p'], { S: [sh, 'blocks taken over from request 1', { ty: 'int32', ...cc }] }, 'Only full blocks with exactly the same tokens.');
    s('Fill the table', 'table[request, k] = physical block', ['B', 'S'], { table: [tb, 'where each part of a request lies; equal numbers are shared', { ty: 'block', r: cc.c, c: range(mb).map(k => 'k = ' + k) }] }, `${used} blocks in use`);
    s('Count the users of each block', 'refs = how often a block occurs in the table', ['table'], { refs: [rc, 'a block is freed when this falls to 0', { ty: 'int32', c: range(used).map(k => 'blk ' + k) }] }, 'Writing into a shared block makes a copy first.');
    s('Compare', "u' = @{different tokens}{places in used blocks}", ['table', 'L', 'p'], { "u'": [tot / (used * c.n), 'share that is used'] }, `${tot} tokens in ${used * c.n} places. Only the last block of a request has gaps.`);
  }
});

add('contbatch', {
  t: 'Continuous batching: a seat is free, the next one gets in',
  task: 'Four requests need different numbers of words, and the GPU can serve two at a time. With static batching, both wait until the longer one is done. With continuous batching, a new request starts as soon as a place is free.',
  given: () => ({ n: [[2, 7, 3, 4], 'Words each request will need.', { ty: 'int32', c: ['req 1', 'req 2', 'req 3', 'req 4'] }] }),
  run({ n: q }, c, s) {
    q = q.map(v => clip(v, 1, 20)); const cc = { c: ['req 1', 'req 2', 'req 3', 'req 4'] }, A = [[], []], fA = []; let t = 0; for (let b = 0; b < 4; b += 2) { const m = Math.max(q[b], q[b + 1]); [0, 1].forEach(k => { for (let i = 0; i < m; i++) A[k].push(i < q[b + k] ? b + k + 1 : 0); fA[b + k] = t + m; }); t += m; } const B = [[], []], fB = [], left = q.slice(), cur = [null, null]; let nx = 0, u = 0; while (nx < 4 || cur.some(v => v !== null)) { [0, 1].forEach(k => { if (cur[k] === null && nx < 4) cur[k] = nx++; }); [0, 1].forEach(k => { B[k].push(cur[k] === null ? 0 : cur[k] + 1); if (cur[k] !== null && --left[cur[k]] === 0) { fB[cur[k]] = u + 1; cur[k] = null; } }); u++; } const o = N => ({ ty: 'int32', r: ['seat 1', 'seat 2'], c: range(N).map(i => 't ' + (i + 1)) }), id = M => flat(M).filter(v => !v).length;
    s('Static batching', 'pairs (1, 2) and (3, 4),   each as long as its longest', ['n'], { A: [A, 'who sits where at each step; 0 is an empty seat', o(t)] }, `${t} steps, ${id(A)} seats empty`);
    s('When does each request finish?', 'f_A = end of its batch', ['A'], { 'f_A': [fA, 'step at which the answer is returned', { ty: 'int32', ...cc }] }, 'Request 1 is ready early and has to wait.');
    s('Continuous batching', 'after every step: finished ones out, waiting ones in', ['n'], { B: [B, 'the same seats', o(u)] }, `${u} steps, ${id(B)} seats empty`);
    s('When does each request finish now?', 'f_B = its own last step', ['B'], { 'f_B': [fB, 'step at which the answer is returned', { ty: 'int32', ...cc }] }, '');
    s('Compare', 'words per step = @{Σ n}{steps}', ['n', 'A', 'B'], { 'words/step': [[sum(q) / t, sum(q) / u], 'throughput', { d: 2, c: ['static', 'continuous'] }], 'mean wait': [[mean(fA), mean(fB)], 'average step of completion', { d: 2, c: ['static', 'continuous'] }] }, 'The more the lengths differ, the larger the gain.');
  }
});

/* ------------------------------------------------------------------ joint-embedding predictive architectures */
const R3 = [[0.6, -0.3], [0.2, 0.8]];
add('jepa', {
  t: 'One training step of a JEPA: predict the meaning, not the pixels',
  task: 'Four patches of an image. Two are hidden. One encoder sees the visible patches, and a predictor guesses what a second encoder, a slow copy of the first, says about the hidden ones. The comparison happens between descriptions, never between pixels.',
  ctl: [{ k: 'm', label: 'Speed of the copy (EMA)', v: 0.9, o: [[0, '0 (same weights)'], [0.9, '0.9'], [0.996, '0.996']] }],
  given: () => ({ X: [[[1.0, 0.2], [0.8, 0.4], [-0.5, 0.9], [-0.6, 1.1]], 'Four patches × 2 numbers.', { d: 1, r: range(4).map(i => 'patch ' + (i + 1)) }], E: [R3, 'Context encoder, shortened to one matrix.', { d: 1 }], 'Ē': [[[0.5, -0.2], [0.3, 0.7]], 'Target encoder: the slow copy.', { d: 1 }], P: [[[0.9, 0.1], [-0.2, 1.1]], 'Predictor.', { d: 1 }], O: [[[0.1, 0.0], [0.0, 0.2]], 'Position vectors of the two hidden patches: “tell me about this place”.', { d: 1 }] }),
  run({ X, E, 'Ē': Eb, P, O }, c, s) {
    const V = X.slice(0, 2), H = X.slice(2), Z = mul(V, E), ctx = T(Z).map(mean), Q = O.map(o => o.map((v, i) => v + ctx[i])), Yh = mul(Q, P), Y = mul(H, Eb), D = sub(Yh, Y), L = mean(map(D, v => v * v)), gY = map(D, v => 2 * v / 4), gP = mul(T(Q), gY), gQ = mul(gY, T(P)), gc = T(gQ).map(sum), gZ = Z.map(() => gc.map(v => v / 2)), gE = mul(T(V), gZ), E2 = zip(E, gE, (a, b) => a - 0.5 * b), rh = { r: ['patch 3', 'patch 4'] };
    s('Hide some patches', 'V = X[1, 2],   H = X[3, 4]', ['X'], { V: [V, 'visible to the context encoder', { d: 1, r: ['patch 1', 'patch 2'] }], H: [H, 'hidden', { d: 1, ...rh }] }, '');
    s('Encode what is visible', 'Z = V E,   c = mean(Z)', ['V', 'E'], { Z: [Z, 'descriptions of the visible patches'], c: [ctx, 'their summary; a real model uses attention'] }, '');
    s('Predict the hidden descriptions', 'Q = c + O,   Ŷ = Q P', ['c', 'O', 'P'], { Q: [Q, 'summary plus the place that is asked about', rh], 'Ŷ': [Yh, 'predicted descriptions', rh] }, '');
    s('What the slow copy says', 'Y = H Ē', ['H', 'Ē'], { Y: [Y, 'targets; no gradient flows here', rh] }, 'The target encoder may look at the hidden patches.');
    s('Compare the descriptions', 'D = Ŷ − Y,   L = mean(D^2)', ['Ŷ', 'Y'], { D: [D, 'error in the space of descriptions', rh], L: [L, 'loss', { d: 4 }] }, 'Details that cannot be predicted, such as the exact grass blades, can simply be left out of Y.');
    s('Learn', 'P ← P − η · G_P,   E ← E − η · G_E', ['P', 'E', 'D'], { P: [zip(P, gP, (a, b) => a - 0.5 * b)], E: [E2] }, 'η = 0.5. Predictor and context encoder receive gradients.');
    s('Let the copy follow', 'Ē ← m · Ē + (1 − m) · E', ['Ē', 'E'], { 'Ē': [zip(Eb, E2, (a, b) => c.m * a + (1 - c.m) * b)] }, `m = ${c.m}. This and the missing gradient keep the two from agreeing on “always say 0”.`, (i, j) => `${c.m} · ${N1(Eb[i][j])} + ${N3(1 - c.m)} · ${N3(E2[i][j])} = ${N3(c.m * Eb[i][j] + (1 - c.m) * E2[i][j])}`);
  }
});

add('vicreg', {
  t: 'Against collapse: variance and covariance',
  task: 'If an encoder says the same about everything, every prediction is right and nothing is learned. VICReg forbids this directly: every feature must vary, and no two features may say the same.',
  ctl: [{ k: 'k', label: 'Encoder', v: 0, data: 1, o: [[0, 'healthy'], [1, 'collapsed to a point'], [2, 'collapsed to a line']] }],
  given: c => ({ Z: [[[[1.2, -0.4], [-0.9, 1.1], [0.3, -1.3], [-0.6, 0.6]], [[0.50, 0.21], [0.51, 0.20], [0.49, 0.20], [0.50, 0.19]], [[1.2, 1.1], [-0.9, -0.8], [0.3, 0.3], [-0.6, -0.6]]][c.k], 'Descriptions of four images.', { d: 2 }], "Z'": [[[[1.0, -0.5], [-0.8, 0.9], [0.4, -1.1], [-0.7, 0.7]], [[0.50, 0.20], [0.50, 0.21], [0.50, 0.20], [0.49, 0.20]], [[1.1, 1.0], [-0.8, -0.8], [0.4, 0.3], [-0.7, -0.6]]][c.k], 'Descriptions of the same images, seen differently.', { d: 2 }] }),
  run({ Z, "Z'": W }, c, s) {
    const m = T(Z).map(mean), U = map(Z, (v, i, j) => v - m[j]), sd = T(U).map(r => Math.sqrt(sum(r.map(v => v * v)) / 3 + 1e-4)), C = map(mul(T(U), U), v => v / 3), i = mse(Z, W), v = mean(sd.map(q => Math.max(0, 1 - q))), k = 2 * C[0][1] ** 2 / 2;
    s('Invariance: both views should agree', "L_i = mean((Z − Z')^2)", ['Z', "Z'"], { 'L_i': [i, 'small if the description does not depend on the view', { d: 4 }] }, 'A collapsed encoder is perfect here. That is the trap.');
    s('Spread of every feature', 'U = Z − mean(Z),   σ = √(@{Σ U^2}{n − 1})', ['Z'], { U: [U, 'centred descriptions'], σ: [sd, 'standard deviation of each feature'] }, '');
    s('Variance: each feature must vary', 'L_v = mean(max(0, 1 − σ))', ['σ'], { 'L_v': [v, 'zero as soon as every feature has a spread of 1', { d: 4 }] }, '');
    s('Covariance of the features', 'C = @{U^T U}{n − 1}', ['U'], { C: [C, 'off the diagonal: do two features say the same?'] }, '');
    s('Covariance: no two features may repeat each other', 'L_c = @{1}{d} Σ_{i≠j} C_{ij}^2', ['C'], { 'L_c': [k, 'zero if the features are uncorrelated', { d: 4 }] }, '');
    s('Together', 'L = 25 · L_i + 25 · L_v + L_c', ['L_i', 'L_v', 'L_c'], { L: [25 * i + 25 * v + k, 'loss', { d: 3 }] }, 'Compare the three encoders: each kind of collapse is caught by another term.');
  }
});

add('sigreg', {
  t: 'SIGReg: look at the cloud from many sides',
  task: 'LeJEPA wants the descriptions to form a round, bell-shaped cloud. Testing that in many dimensions is hard. Seen from one direction it is easy: the shadow of the cloud must be a normal distribution.',
  given: () => ({ Z: [[[1.1, -0.2], [-0.7, 0.9], [0.4, 1.3], [-1.2, -0.6], [0.2, -1.4], [0.3, 0.1]], 'Descriptions of six images.', { d: 1 }] }),
  run({ Z }, c, s) {
    const an = [0, 45, 90, 135], A = an.map(a => [Math.cos(a * Math.PI / 180), Math.sin(a * Math.PI / 180)]), P = mul(Z, T(A)), t = [0.5, 1, 2], ph = t.map(k => T(P).map(r => mean(r.map(v => Math.cos(k * v))))), ps = t.map(k => T(P).map(r => mean(r.map(v => Math.sin(k * v))))), g = t.map(k => Math.exp(-k * k / 2)), S = an.map((_, j) => sum(t.map((k, i) => ((ph[i][j] - g[i]) ** 2 + ps[i][j] ** 2) * g[i]))), dc = { c: an.map(a => a + '°') };
    s('Choose directions', 'A = unit vectors', [], { A: [A, 'four directions; real training draws new random ones at every step', { r: dc.c }] }, '');
    s('Project the cloud on each', 'P = Z A^T', ['Z', 'A'], { P: [P, 'one column for each direction: the shadow of the six points', dc] }, '', (i, j) => `${N1(Z[i][0])} · ${N3(A[j][0])} + (${N1(Z[i][1])}) · ${N3(A[j][1])} = ${N3(P[i][j])}`);
    s('Describe the shadow by waves', 'φ = mean cos(t · P),   ψ = mean sin(t · P)', ['P'], { φ: [ph, 'one row for each t', { r: t.map(k => 't = ' + k), ...dc }], ψ: [ps, 'the same with a sine', { r: t.map(k => 't = ' + k), ...dc }] }, 'Together they form the empirical characteristic function.');
    s('What a normal distribution would give', 'g = e^{−t^2/2}', [], { g: [g, 'target for φ; the target for ψ is 0', { c: t.map(k => 't = ' + k) }] }, '');
    s('Compare', 'S = Σ_t ((φ − g)^2 + ψ^2) · g', ['φ', 'ψ', 'g'], { S: [S, 'distance from a normal distribution, for each direction', { d: 4, ...dc }], L: [mean(S), 'regulariser', { d: 4 }] }, 'It is smooth, so gradients can repair the cloud. A collapsed encoder would have P = 0, φ = 1 and a large S. No slow copy is needed any more.');
  }
});

add('cem', {
  t: 'Planning in latent space: imagine, choose the best, imagine again',
  task: 'A world model predicts how a description changes when one acts. To reach a goal, many sequences of actions are tried in imagination. The best ones decide where to search next.',
  ctl: [{ k: 'r', label: 'Rounds', v: 3, o: [[1, '1'], [3, '3'], [6, '6']] }],
  given: () => ({ z: [[0, 0], 'Where we are.', { d: 1 }], g: [[1.5, -0.6], 'Where we want to be.', { d: 1 }], B: [[[0.8, 0.1], [-0.2, 0.9]], 'World model: z ← z + a B.', { d: 1 }] }),
  run({ z, g, B }, c, s) {
    let q = 11; const u = () => (q = (q * 1103515245 + 12345) % 2147483648) / 2147483648, nr = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()), roll = a => { let v = z; for (let t = 0; t < 2; t++) v = v.map((x, i) => x + a[2 * t] * B[0][i] + a[2 * t + 1] * B[1][i]); return v; }, cost = a => sum(roll(a).map((v, i) => (v - g[i]) ** 2)) + 0.01 * sum(a.map(v => v * v)), nm = { c: ['a_1 x', 'a_1 y', 'a_2 x', 'a_2 y'] }; let mu = [0, 0, 0, 0], sd = [1, 1, 1, 1], hist = [cost(mu)], f = null;
    for (let k = 0; k < c.r; k++) { const A = range(60).map(() => mu.map((m, i) => m + sd[i] * nr())), J = A.map(cost), id = range(60).sort((a, b) => J[a] - J[b]).slice(0, 6), E = id.map(i => A[i]); if (!k) f = { A, J, id, E, mu, sd }; mu = T(E).map(mean); sd = T(E).map(r => Math.sqrt(mean(r.map((v) => (v - mean(r)) ** 2))) + 0.02); if (!k) f.m2 = [mu, sd]; hist.push(cost(mu)); }
    s('Draw plans at random', 'A = μ + σ · noise', [], { A: [f.A.slice(0, 5), 'five of 60 plans, two actions of two numbers each', { d: 2, ...nm }] }, 'μ = 0 and σ = 1 at the start');
    s('Imagine where each leads', 'ẑ = z + a_1 B + a_2 B', ['A', 'z', 'B'], { 'ẑ': [f.A.slice(0, 5).map(roll), 'predicted description at the end of each plan', { d: 2 }] }, 'Nothing moves in the real world.');
    s('How far from the goal?', 'J = ‖ẑ − g‖^2 + 0.01 · ‖A‖^2', ['ẑ', 'g', 'A'], { J: [f.J.slice(0, 5), 'cost of the five plans; large actions cost a little'] }, `best of all 60: ${N3(f.J[f.id[0]])}`);
    s('Keep the best tenth', 'μ, σ ← mean and spread of the 6 cheapest plans', ['A', 'J'], { μ: [f.m2[0], 'centre of the next search', { d: 3, ...nm }], σ: [f.m2[1], 'its width', { d: 3, ...nm }] }, '');
    s('Repeat', 'draw, imagine, choose', ['μ', 'σ'], { μ: [mu], σ: [sd], H: [hist, 'cost of the central plan after each round', { d: 4, c: hist.map((_, i) => 'round ' + i) }] }, `${c.r} round${c.r > 1 ? 's' : ''}`);
    s('Do the first action, then plan anew', 'a = first two numbers of μ', ['μ'], { a: [mu.slice(0, 2), 'action that is carried out', { d: 3 }], 'z_1': [z.map((x, i) => x + mu[0] * B[0][i] + mu[1] * B[1][i]), 'where the model expects to be after it', { d: 3 }] }, 'After looking again, the whole search starts from the new place, because the model is never quite right.');
  }
});
})();
