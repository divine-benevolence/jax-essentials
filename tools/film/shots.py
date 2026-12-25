"""Blender shots for the film of JAX Essentials. Run: see bl.py."""
from bl import *
PATTERN = ["..####....####..", ".######..######.", "################", "################", "################", ".##############.", "..############..", "...##########...", "....########....", ".....######.....", "......####......", ".......##......."]
def loom():
    new(bg="#120B2E", strength=.6); wd, br = mat("#4A2C1A", .45), mat("#E3B23C", .25, 1.); wp, wf = mat("#EDE8FF", .55), [mat(k, .5) for k in ("#7E63FF", "#FFD24D")]; n = 48; X = [(i - n / 2 + .5) * .1 for i in range(n)]
    for y in (-2.4, 3.6): cyl((0, y, 0), .22, 5.6, wd, (0, pi / 2, 0), bevel=.03)
    for s in (-1, 1): box((s * 2.95, .6, -.3), (.22, 6.6, .3), wd, bevel=.03); box((s * 2.95, 1.5, .9), (.2, .3, 2.6), wd, bevel=.03)
    A = [(box((0, 0, 0), (.022, 1, .022), wp, bevel=0), box((0, 0, 0), (.022, 1, .022), wp, bevel=0), x) for x in X]; rows = 44; C = []
    for r in range(rows):
        l = PATTERN[(r // 3) % 14 % 12] if (r // 3) % 14 < 12 else "." * 16
        for i in range(0, n, 1): f = l[(i // 3) % 16] == "#"; C.append((box((X[i], -2.2 + r * .055, .02 if (i + r) % 2 else -.004), (.098, .05, .035), wf[1 if f else 0], bevel=.008), r))
    reed = [box((0, 0, 0), (5.3, .1, .16), wd, bevel=.02), box((0, 0, 0), (5.3, .1, .16), wd, bevel=.02)]; teeth = [box((0, 0, 0), (.012, .03, .8), br, bevel=0) for _ in range(54)]; sh = bpy.data.objects.new("s", None); bpy.context.collection.objects.link(sh)
    for o in (box((0, 0, 0), (.95, .17, .13), mat("#7A3F22", .3, coat=.7), bevel=.06), box((0, 0, .06), (.5, .09, .03), wf[1], bevel=.01)): o.parent = sh
    area((-4, -4, 6), (0, 0, 0), 3, 620, "#EDE6FF"); area((5, 1, 3), (0, 0, 0), 2, 260, "#FFD08A"); c = Cam(42, 3.2)
    def seg(o, x, y0, z0, y1, z1): o.location = (x, (y0 + y1) / 2, (z0 + z1) / 2); L = math.hypot(y1 - y0, z1 - z0); o.scale = (1, L, 1); o.rotation_euler = (math.atan2(z1 - z0, y1 - y0), 0, 0)
    def up(t):
        k = 12 + t * 30; row = int(k); f = k - row; fell = -2.2 + row * .055; lift = math.sin(pi * min(1, f * 1.15)) * .42; sy = 1.5
        for i, (a, b, x) in enumerate(A): s = 1 if (i // 3 + row) % 2 else -1; seg(a, x, fell, 0, sy, s * lift); seg(b, x, sy, s * lift, 3.6, .2)
        for o, r in C: o.hide_render = r > row
        by = fell + .12 + (1 - abs(2 * f - 1)) * .75; reed[0].location = (0, by, .42); reed[1].location = (0, by, -.42)
        for i, o in enumerate(teeth): o.location = ((i - 27) * .098 + .05, by, 0)
        d = 1 if row % 2 else -1; sh.location = (d * (-3.4 + 6.8 * ease(f)), fell + .55, 0); c.at((-2.9 + 2.2 * t, -5.4 + .5 * t, 3.1 - .5 * t), (0, -.55, 0), (0, -1.0, 0))
    return up
def cards():
    new(bg="#120B2E", strength=.6); R = random.Random(6); cd, hole = mat("#F1E2B8", .7), mat("#1B1144", .8); br, wd = mat("#E3B23C", .25, 1.), mat("#4A2C1A", .45); P = []; box((0, 3.4, 0), (20, .1, 14), mat("#2A1A66", .7), bevel=0)
    for k in range(15):
        e = bpy.data.objects.new("c", None); bpy.context.collection.objects.link(e); O = [box((0, 0, 0), (2.7, .045, .82), cd, bevel=.02)]
        for r in range(4):
            for i in range(14):
                if R.random() < .46: O.append(cyl(((i - 6.5) * .175, 0, (r - 1.5) * .175), .052, .05, hole, (pi / 2, 0, 0), 20))
        for s in (-1, 1): O.append(cyl((s * 1.24, 0, .36), .035, .06, br, (pi / 2, 0, 0), 16)); O.append(cyl((s * 1.24, 0, -.36), .035, .06, br, (pi / 2, 0, 0), 16))
        for o in O: o.parent = e
        P.append(e)
    dr = bpy.data.objects.new("d", None); bpy.context.collection.objects.link(dr); dr.location = (0, .52, 1.15)
    for o in [box((0, 0, 0), (2.9, .8, .8), wd, bevel=.05)] + [cyl((s * 1.62, 0, 0), .1, .5, br, (0, pi / 2, 0)) for s in (-1, 1)]: o.parent = dr
    for s in (-1, 1): box((s * 1.95, .5, .4), (.18, .5, 5.4), wd, bevel=.03)
    area((-4, -5, 4), (0, 0, 0), 3, 560, "#EDE6FF"); area((4, -2, 1), (0, 0, 0), 2, 220, "#FFD08A"); c = Cam(46, 3.2)
    def up(t):
        u = t * 4.5
        for k, e in enumerate(P):
            p = (k - 9 + u) * .9
            if p < 1.15: e.location = (0, .07 + .1 * math.sin(p * 2.2 + 1) * (p < .5), p); e.rotation_euler = (0, 0, 0)
            else: a = min((p - 1.15) / .9 * pi / 2, pi); q = max(0, p - 1.15 - 1.8); e.location = (0, .52 - .5 * math.cos(a), 1.15 + .5 * math.sin(a) - q); e.rotation_euler = (-a, 0, 0)
        dr.rotation_euler = (-u * pi / 2, 0, 0); c.at((2.9 - 1.5 * t, -5.6, 1.3 - .6 * t), (0, .1, .1 + .3 * t), (0, 0, .2))
    return up
def batch():
    new(bg="#120B2E", strength=.6); box((0, 0, -.05), (40, 40, .1), mat("#2A1A66", .4), bevel=0); a, b = mat("#FFD24D", .3, coat=.6), [mat(k, .3, coat=.6) for k in ("#7E63FF", "#9B86FF", "#6448E8")]; R = random.Random(3); P = []
    for x in range(-6, 7):
        for y in range(-3, 9): h = math.exp(-((x * .5) ** 2 + ((y - 1.5) * .42) ** 2)) * 1.6 + .25; P.append((box((0, 0, 0), (.52, .52, 1.), a if x == 0 and y == 0 else R.choice(b), bevel=.05), x, y, h, math.hypot(x, y)))
    area((-5, -5, 7), (0, 0, 0), 3, 760, "#EDE6FF"); area((6, 2, 4), (0, 0, 0), 2, 260, "#FFD08A"); c = Cam(40, 3.2)
    def up(t):
        for o, x, y, h, d in P: s = 1 if d == 0 else ease((t - .22 - d * .045) / .16); q = h * s if d else 1.85; o.location = (x * .62 * (1 if d == 0 else s), y * .62 * s, q / 2); o.scale = (max(.01, s),) * 2 + (max(.01, q),); o.hide_render = s < .02
        c.at((-2.6 + 1.2 * t, -4.6 - 1.6 * ease(t), 1.9 + 1.9 * ease(t)), (0, .2 + .5 * t, .7 - .2 * t), (0, 0, .7))
    return up
def chips():
    new(bg="#0D0824", strength=.55); pcb, tr = mat("#23165A", .5), mat("#5A45C8", .4, .3); box((0, 0, -.06), (16, 12, .12), pcb, bevel=0); al, dk, gd = mat("#D7D9E4", .22, 1.), mat("#15101F", .35, .3), mat("#E3B23C", .25, 1.); X = [(x, y) for y in (1.35, -1.35) for x in (-4.2, -1.4, 1.4, 4.2)]
    for i, (x, y) in enumerate(X):
        box((x, y, .1), (1.7, 1.7, .14), dk, bevel=.03); box((x, y, .22), (1.2, 1.2, .12), al, bevel=.03); text((x, y, .285), str(i), .5, mat("#3A2A86", .4), (0, 0, 0), .004)
        for s in (-1, 1): [box((x + s * .76, y + (k - 1) * .5, .2), (.18, .4, .1), gd, bevel=.02) for k in range(3)]
    L = []
    for i in range(4):
        if i < 3: L += [((X[i][0] + .85, 1.35), (X[i + 1][0] - .85, 1.35), i), ((X[i + 5][0] - .85, -1.35), (X[i + 4][0] + .85, -1.35), 6 - i)]
    L += [((4.2, .5), (4.2, -.5), 3), ((-4.2, -.5), (-4.2, .5), 7)]
    for (a, b, k) in L: d = (abs(b[0] - a[0]) + .0, abs(b[1] - a[1])); [box(((a[0] + b[0]) / 2 + (0 if d[0] else q), (a[1] + b[1]) / 2 + (q if d[0] else 0), .005), (d[0] or .05, d[1] or .05, .02), tr, bevel=0) for q in (-.3, -.1, .1, .3)]
    pu = mat("#FFD24D", emit=14.); Q = [[ball((0, 0, 0), .075, pu, 16) for q in range(4)] for _ in L]; area((-5, -5, 6), (0, 0, 0), 3, 560, "#E6DEFF"); area((6, 3, 4), (0, 0, 0), 2, 240, "#FFC98A"); G = [area((x, y, 1.1), (x, y, 0), .8, 0, "#FFD24D") for x, y in X]; c = Cam(40, 3.)
    def up(t):
        u = (t * 14) % 8.0001; tot = t * 14
        for (a, b, k), W_ in zip(L, Q):
            s = (tot - k) % 8; on = 0 <= s < 1 and tot >= k
            for j, o in enumerate(W_): o.hide_render = not on; f = ease(s) if on else 0; q = (j - 1.5) * .2; hx = abs(a[0] - b[0]) > 0; o.location = (a[0] + (b[0] - a[0]) * f + (0 if hx else q), a[1] + (b[1] - a[1]) * f + (q if hx else 0), .09)
        for i, g in enumerate(G): n = i if i < 4 else 11 - i; d = tot - n; g.data.energy = 26 * max(0, 1 - abs((d % 8) - .1)) if d > -.5 else 0
        c.at((-4.6 + 4. * t, -7.4, 4.4 - .3 * t), (-.4 + .4 * t, 0, 0))
    return up
def cloth():
    new(bg="#120B2E", strength=.65); nx, ny = 72, 44; wf = [mat(k, .55) for k in ("#5B3FE0", "#FFD24D", "#EDE8FF")]; P = []
    for i in range(nx):
        for j in range(ny):
            u, v = (i // 2) % 18, (j // 2) % 14; f = v < 12 and 1 <= u < 17 and PATTERN[11 - v if False else v][u - 1] == "#"; m = wf[1] if f else (wf[2] if (i + j) % 11 == 0 else wf[0]); P.append((box((0, 0, 0), (.098, .098, .03), m, bevel=.012), i, j))
    area((-5, -4, 5), (0, 0, 0), 3, 760, "#EDE6FF"); area((5, 2, 3), (0, 0, 0), 2, 320, "#FFD08A"); c = Cam(44, 4)
    def up(t):
        for o, i, j in P: x, y = (i - nx / 2) * .1, (j - ny / 2) * .1; w = .28 * math.sin(x * 1.1 + t * 3.) + .16 * math.sin(y * 1.9 - t * 2.2 + x * .5); dx = .28 * 1.1 * math.cos(x * 1.1 + t * 3.); o.location = (x, y, w + (.012 if (i + j) % 2 else -.012)); o.rotation_euler = (.16 * 1.9 * math.cos(y * 1.9 - t * 2.2 + x * .5), -dx, 0)
        c.at((-2.6 + 3. * t, -4.7 + .4 * t, 3.5 - .5 * t), (0, -.1, 0))
    return up
SHOTS = dict(loom=loom, cards=cards, batch=batch, chips=chips, cloth=cloth)
if __name__ == "__main__": main(SHOTS)
