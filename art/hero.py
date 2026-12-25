"""Paints a dusk view of Pittsburgh, then redraws it in colored ASCII characters.

python3 hero.py TITLE_FONT MONO_FONT OUT.png [PAINTING.png]   (needs numpy, scipy, pillow)
"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

COLS, ROWS, CW, CH = 336, 98, 10, 18
W, H = COLS * CW, ROWS * CH
WATER = 1190
SUN = (2440, 900, 400)
rng = np.random.default_rng(412)
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def fbm(sx, sy, octaves=6):
    out, amp = np.zeros((H, W), np.float32), 1.0
    for o in range(octaves):
        gh, gw = int(H / sy * 2 ** o) + 4, int(W / sx * 2 ** o) + 4
        if gh > H or gw > W:
            break
        g = zoom(rng.random((gh, gw)).astype(np.float32), (H / (gh - 3), W / (gw - 3)), order=3)[:H, :W]
        out += amp * g
        amp *= 0.5
    return (out - out.min()) / (out.max() - out.min())


def mix(a, b, t):
    return a + (b - a) * np.clip(t, 0, 1)[..., None]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def paint(img, draw, blur=0):
    """Composite an RGBA PIL drawing over the float image."""
    layer = Image.new('RGBA', (W, H))
    draw(ImageDraw.Draw(layer))
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(layer, np.float32)
    return mix(img, a[..., :3], a[..., 3] / 255)


def sky():
    stops = [(0, '#0c0a1c'), (330, '#241330'), (620, '#5c1f35'), (850, '#b23c22'), (1040, '#f0812c'), (WATER, '#ffcb7a')]
    ys = [s[0] for s in stops]
    cols = np.array([rgb(s[1]) for s in stops])
    img = np.stack([np.interp(Y, ys, cols[:, c]) for c in range(3)], -1)
    r = np.hypot(X - SUN[0], Y - SUN[1])
    img += np.exp(-(r / 900) ** 2)[..., None] * rgb('#8a3a10') * 0.7
    for k, rad in enumerate((560, 740, 940, 1170)):          # halo rings
        img += (smooth(rad, rad - 6, r) * (0.10 - 0.02 * k))[..., None] * rgb('#ff9a3d')
    stars = np.zeros((H, W), np.float32)
    n = 900
    sx, sy = rng.integers(0, W, n), (rng.random(n) ** 1.6 * 640).astype(int)
    for x, y, b in zip(sx, sy, rng.random(n) ** 3):
        stars[y:y + 5, x:x + 5] = 60 + 195 * b
    img += (stars * smooth(700, 120, Y))[..., None] * np.array([1, .93, .85])
    disk = smooth(SUN[2] + 2, SUN[2] - 2, r)
    face = mix(np.broadcast_to(rgb('#ff8a2a'), img.shape), rgb('#fff3cf'), 1 - (Y - SUN[1] + SUN[2]) / 700)
    img = img + (face - img) * disk[..., None]
    # Clouds: long streaks, dark on top and lit from below.
    warp = fbm(900, 260, 4)
    c = fbm(1500, 170, 7)
    yy = np.clip(Y + (warp - .5) * 160, 0, H - 1)
    c = map_coordinates(c, [yy, X], order=1)
    under = np.roll(c, -16, 0)
    band = smooth(260, 560, Y) * smooth(1180, 960, Y)
    d = smooth(.50, .72, c) * band
    lit = smooth(-.02, .06, c - under) * np.exp(-(r / 1300) ** 2)
    cloud = mix(np.broadcast_to(rgb('#3b1630'), img.shape), rgb('#ffb060'), lit)
    return img + (cloud - img) * (d * .82)[..., None]


def ridge(img, base, amp, scale, color, haze, trees):
    n = zoom(rng.random(int(W / scale) + 4), W / (int(W / scale) + 1), order=3)[:W]
    n2 = zoom(rng.random(int(W / 60) + 4), W / (int(W / 60) + 1), order=3)[:W]
    top = base - amp * n - amp * .12 * n2
    if trees:
        for x in range(0, W, trees):
            h, w = trees * rng.uniform(1.0, 2.6), trees * .8
            xs = np.arange(max(0, int(x - w)), min(W, int(x + w)))
            top[xs] = np.minimum(top[xs], top[x] - h * (1 - np.abs(xs - x) / w))
    m = smooth(-1.5, 1.5, Y - top[None])
    col = mix(np.broadcast_to(rgb(color), img.shape), rgb(haze), (Y - top[None]) / (amp * 1.3))
    return img + (col - img) * m[..., None]


def tower(d, x, w, top, color, lit, roof='flat', win=(CW, CH), base=WATER, on=.45, ribs=False):
    x, w, top = round(x / CW) * CW, round(w / CW) * CW, round(top / CH) * CH
    c = rgb(color)
    for i in range(w):                                    # side facing the sun is brighter
        t = i / w
        side = 1 - t if x + w / 2 > SUN[0] else t
        d.line([(x + i, top), (x + i, base)], fill=tuple((c * (.7 + 1.1 * side ** 2)).astype(int)) + (255,))
    ww, wh = win
    for yy in range(top + CH, base - 12, wh):
        floor = rng.random() < .12
        for xx in range(x + CW, x + w - ww, ww):
            if ribs and (xx - x) // ww % 4 == 3:
                continue
            if floor or rng.random() < on:
                k = rng.uniform(.55, 1)
                d.rectangle([xx + 1, yy + 3, xx + ww - 3, yy + wh - 5], fill=tuple((rgb(lit) * k).astype(int)) + (255,))
            else:
                d.rectangle([xx + 1, yy + 3, xx + ww - 3, yy + wh - 5], fill=tuple((c * .6).astype(int)) + (255,))
    dark, edge = tuple((c * .8).astype(int)) + (255,), tuple(np.minimum(c * 2.6 + 30, 255).astype(int)) + (255,)
    mid = x + w // 2
    if roof == 'pyramid':
        d.polygon([(x, top), (mid, top - w * .95), (x + w, top)], fill=dark)
        d.line([(mid, top - w * .95), (x + w if mid < SUN[0] else x, top)], fill=edge, width=5)
        d.line([(mid, top - w * .9), (mid, top - w * .95 - 60)], fill=edge, width=5)
    elif roof == 'step':
        for k in range(5):
            s = w * (.42 - .08 * k)
            d.rectangle([mid - s, top - 24 * (k + 1), mid + s, top - 24 * k], fill=dark)
            d.line([(mid - s, top - 24 * (k + 1)), (mid + s, top - 24 * (k + 1))], fill=edge, width=3)
        d.line([(mid, top - 120), (mid, top - 190)], fill=edge, width=5)
        d.ellipse([mid - 9, top - 205, mid + 9, top - 187], fill=(255, 80, 50, 255))
    elif roof == 'spires':                                # PPG Place
        n = max(3, w // 34)
        for k in range(n + 1):
            sx = x + k * w / n
            h = 74 if k in (0, n) else 44
            d.polygon([(sx - 10, top + 4), (sx, top - h), (sx + 10, top + 4)], fill=dark)
            d.line([(sx, top - h), (sx + 9, top)], fill=edge, width=3)
    elif roof == 'mast':
        d.rectangle([x + w * .2, top - 20, x + w * .8, top], fill=dark)
        for k in (.35, .62):
            d.line([(x + w * k, top - 20), (x + w * k, top - 95)], fill=edge, width=4)
    elif roof == 'slant':
        d.polygon([(x, top), (x, top - w * .55), (x + w, top)], fill=dark)
        d.line([(x, top - w * .55), (x + w, top)], fill=edge, width=5)
    d.line([(x, top), (x + w, top)], fill=edge, width=5)
    sun_side = x + w - 3 if mid < SUN[0] else x + 2
    d.line([(sun_side, top), (sun_side, base)], fill=edge, width=5)


def city(img):
    def far(d):
        x = 1500
        while x < W:
            w = rng.integers(40, 95)
            h = 90 + 210 * np.exp(-((x - 2500) / 520) ** 2) * rng.uniform(.6, 1.2)
            tower(d, x, w, WATER - h, '#8a4230', '#ffd48a', on=.22)
            x += w + rng.integers(-8, 14)

    def mid(d):
        tower(d, 2560, 235, 470, '#5a2a26', '#ffc46a', 'flat', on=.36, ribs=True)     # U.S. Steel Tower
        tower(d, 2290, 150, 640, '#6a3430', '#ffd890', 'mast', on=.4)                           # BNY Mellon
        tower(d, 2850, 118, 730, '#74392c', '#ffd08a', 'step', on=.45)                          # Gulf Tower
        tower(d, 2130, 118, 745, '#5e2f30', '#ffe0a0', 'flat', on=.4)
        tower(d, 3010, 120, 860, '#6e3a2e', '#ffc070', 'slant', on=.4)                          # Koppers

    def front(d):
        tower(d, 1985, 124, 800, '#3d2030', '#ffdc92', 'pyramid', on=.5)                        # Fifth Avenue Place
        tower(d, 2400, 172, 800, '#4a3560', '#ffe9bd', 'spires', on=.55)               # PPG Place
        tower(d, 2700, 112, 905, '#2b171c', '#ffd27c', 'flat', on=.5)
        tower(d, 2230, 100, 935, '#2c181d', '#ffcf80', 'flat', on=.5)
        tower(d, 2900, 150, 970, '#2b181b', '#ffcf80', 'mast', on=.45)
        x = 1900
        while x < W - 60:
            w = rng.integers(60, 130)
            tower(d, x, w, WATER - rng.integers(55, 150), '#24131a', '#ffcc78', on=.5)
            x += w + rng.integers(0, 10)

    img = paint(img, far)
    haze = np.exp(-((WATER - Y) / 230) ** 2) * (Y < WATER)
    img = mix(img, rgb('#ff9c4a'), haze * .38)
    img = paint(img, mid)
    img = mix(img, rgb('#ff8a3c'), haze * .22)
    img = paint(img, front)
    # Point State Park: tree line.
    def park(d):
        for x in range(1780, W, 15):
            r = rng.integers(11, 25)
            d.ellipse([x - r, WATER - 14 - r, x + r, WATER - 8 + r], fill=(30, 18, 18, 255))
            if rng.random() < .25:
                d.ellipse([x - 4, WATER - 26, x + 4, WATER - 18], fill=(255, 226, 150, 255))
    return paint(img, park)


def bridge(img):
    """One of the gold Three Sisters bridges, side on."""
    gold, shade, light = (246, 178, 62, 255), (150, 84, 24, 255), (255, 226, 150, 255)
    deck, t1, t2, top = 1065, 900, 1560, 800

    def chain(x):
        if x < t1:
            return top + (deck - 16 - top) * ((t1 - x) / 330) ** .85 if x > t1 - 330 else deck
        if x > t2:
            return top + (deck - 16 - top) * ((x - t2) / 330) ** .85 if x < t2 + 330 else deck
        return deck - 40 - (deck - 40 - top) * ((x - (t1 + t2) / 2) / ((t2 - t1) / 2)) ** 2

    def draw(d):
        for px in (t1, t2):                               # stone piers
            d.polygon([(px - 52, WATER + 14), (px - 38, deck + 20), (px + 38, deck + 20), (px + 52, WATER + 14)], fill=(92, 52, 40, 255))
            for k in range(deck + 32, WATER + 10, 17):
                d.line([(px - 46, k), (px + 46, k)], fill=(48, 25, 24, 255), width=3)
            d.line([(px + 38, deck + 20), (px + 50, WATER + 12)], fill=(220, 140, 80, 255), width=5)
        for x in range(t1 - 312, t2 + 313, 33):           # hangers
            d.line([(x, chain(x)), (x, deck)], fill=gold, width=4)
        for off, col, w in ((7, shade, 10), (0, gold, 11), (-5, light, 4)):
            d.line([(x, chain(x) + off) for x in range(t1 - 330, t2 + 331, 6)], fill=col, width=w)
        d.rectangle([0, deck, 1960, deck + 30], fill=shade)
        d.rectangle([0, deck, 1960, deck + 11], fill=gold)
        d.line([(0, deck - 1), (1960, deck - 1)], fill=light, width=3)
        for x in range(0, 1960, 26):
            d.line([(x, deck + 11), (x + 13, deck + 28), (x + 26, deck + 11)], fill=gold, width=3)
        for px in (t1, t2):                               # towers
            d.rectangle([px - 20, top - 14, px + 20, deck + 30], fill=gold)
            d.rectangle([px + 9, top - 14, px + 20, deck + 30], fill=light)
            d.rectangle([px - 20, top - 14, px - 11, deck + 30], fill=shade)
            for k in range(top + 14, deck - 20, 44):
                d.line([(px - 11, k), (px + 9, k + 30)], fill=shade, width=4)
            d.polygon([(px - 27, top - 12), (px, top - 48), (px + 27, top - 12)], fill=light)
        for x in range(30, 1960, 118):                    # lamps and cars
            d.line([(x, deck), (x, deck - 34)], fill=shade, width=4)
            d.ellipse([x - 7, deck - 46, x + 7, deck - 32], fill=(255, 246, 208, 255))
        for x in (690, 1010, 1190, 1395, 1690):
            d.rounded_rectangle([x, deck - 17, x + 42, deck - 3], 6, fill=(44, 20, 26, 255))
            d.ellipse([x + 38, deck - 13, x + 47, deck - 5], fill=(255, 250, 220, 255))

    glow = paint(np.zeros_like(img), lambda d: [d.ellipse([x - 26, deck - 65, x + 26, deck - 13], fill=(255, 170, 70, 190)) for x in range(30, 1960, 118)], 14)
    return paint(img + glow * .7, draw)


def river(img):
    depth = np.clip((Y - WATER) / (H - WATER), 0, 1)
    n = fbm(240, 26, 5) - .5
    fine = fbm(90, 11, 4) - .5
    sy = WATER - (Y - WATER) * 1.15 + n * (18 + 110 * depth)
    sx = X + n * (30 + 170 * depth) + fine * 40
    ref = np.stack([map_coordinates(img[..., c], [np.clip(sy, 0, WATER - 1), np.clip(sx, 0, W - 1)], order=1) for c in range(3)], -1)
    ref = ref * (.80 - .42 * depth)[..., None]
    ref = mix(ref, rgb('#1a1026'), .18 + .42 * depth)
    path = np.exp(-((X - SUN[0]) / (170 + 380 * depth)) ** 2)
    glint = smooth(.05, .16, fine + n * .5) * path * (1 - .45 * depth)
    ref = mix(ref, rgb('#ffd486'), glint * .95)
    crest = smooth(.13, .22, fine) * .28
    ref = mix(ref, rgb('#c8603a'), crest * (1 - path))
    return np.where((Y >= WATER)[..., None], ref, img)


def pine(d, x, base, h, rim):
    d.rectangle([x - h * .014, base - h * .94, x + h * .014, base], fill=(20, 10, 14, 255))
    n = int(h / 34)
    for k in range(n):
        t = (k + 1) / n
        y = base - h + h * .93 * k / n
        for s in (-1, 1):
            reach = h * (.035 + .2 * t) * rng.uniform(.75, 1.15)
            tip = (x + s * reach, y + 30 + reach * .38)
            low = (x + s * reach * .45, y + 44 + reach * .2)
            d.polygon([(x, y - 12), tip, low, (x, y + 52)], fill=(18 + int(10 * t), 11, 20, 255))
            for q in np.linspace(.3, 1, 6):               # hanging needles
                nx, ny = x + s * reach * q, y - 12 + (42 + reach * .38) * q
                d.line([(nx, ny), (nx - s * 4, ny + 15)], fill=(18, 11, 20, 255), width=5)
            if s > 0:
                d.line([(x + reach * .35, y + 3 + reach * .13), tip], fill=rim, width=5)


def foreground(img):
    # Rock ledge: heightfield shaded by the low sun.
    prof = np.interp(np.arange(W), [0, 130, 300, 430, 640, 780, 900, 1040, 1190, 1330, 1460], [1265, 1240, 1262, 1290, 1282, 1330, 1420, 1470, 1590, 1680, 1790])
    prof = prof + (zoom(rng.random(64), W / 61, order=1)[:W] - .5) * 46 * (np.arange(W) > 660)
    n = fbm(300, 190, 7)
    crack = np.abs(fbm(260, 330, 5) - .5)
    gy, gx = np.gradient(gaussian_filter(n, 2.2))
    shade = np.clip(.32 + gx * 52 - gy * 34, 0, 1)
    depth = Y - prof[None]
    rock = mix(np.broadcast_to(rgb('#160c14'), img.shape), rgb('#d8743c'), shade * smooth(760, 0, depth) * .95 + .08)
    rock = rock * (.35 + .65 * smooth(.0, .03, crack))[..., None]
    rim = smooth(26, 0, depth) * (depth > 0)
    rock = mix(rock, rgb('#ffae5c'), rim * (.35 + .65 * smooth(0, 700, X)))
    img = img + (rock - img) * smooth(-1.5, 1.5, depth)[..., None]

    def trees(d):
        for x, b, h in ((36, 1420, 640), (300, 1390, 380), (185, 1480, 560)):
            pine(d, x, b, h, (196, 92, 44, 255))
        for x, b, h in ((3330, 1800, 640), (3190, 1810, 440), (3060, 1810, 290)):
            pine(d, x, b, h, (120, 54, 40, 255))

    def hiker(d):
        # Standing on the ledge, back to us, looking at the city.
        x, y, s = 590, 1288, 1.18
        dark, rim = (22, 12, 18, 255), (255, 190, 106, 255)
        P = lambda pts: [(x + a * s, y + b * s) for a, b in pts]
        d.polygon(P([(-30, 0), (-27, -98), (-32, -140), (32, -140), (28, -98), (33, 0), (13, 0), (3, -92), (-3, -92), (-11, 0)]), fill=dark)
        d.polygon(P([(-32, -134), (-43, -232), (-22, -250), (22, -250), (43, -232), (32, -134)]), fill=(38, 20, 28, 255))
        d.polygon(P([(-28, -146), (-33, -226), (-19, -242), (19, -242), (33, -226), (28, -146)]), fill=(118, 48, 34, 255))
        d.line(P([(-21, -240), (-23, -150)]), fill=dark, width=7)
        d.line(P([(21, -240), (23, -150)]), fill=dark, width=7)
        d.line(P([(-29, -196), (29, -196)]), fill=(226, 130, 62, 255), width=5)
        d.line(P([(-39, -230), (-56, -180), (-46, -132)]), fill=dark, width=18, joint='curve')
        d.line(P([(39, -230), (56, -180), (46, -132)]), fill=dark, width=18, joint='curve')
        d.rectangle(P([(-9, -262), (9, -246)]), fill=dark)
        d.ellipse(P([(-20, -300), (20, -254)]), fill=dark)
        d.pieslice(P([(-22, -306), (22, -262)]), 180, 360, fill=(52, 24, 30, 255))
        d.ellipse(P([(-40, -8), (-8, 6)]), fill=dark)
        d.ellipse(P([(10, -8), (42, 6)]), fill=dark)
        d.line(P([(20, -296), (22, -272), (18, -256)]), fill=rim, width=6)
        d.line(P([(24, -248), (45, -231), (63, -180), (54, -134)]), fill=rim, width=6, joint='curve')
        d.line(P([(32, -136), (29, -98), (34, -4)]), fill=rim, width=6)

    def birds(d):
        for x, y, s in ((1180, 712, 30), (1262, 676, 24), (1330, 722, 20), (1120, 660, 20)):
            d.line([(x - s, y - s * .5), (x - s * .4, y - s * .75), (x, y), (x + s * .4, y - s * .75), (x + s, y - s * .5)], fill=(20, 10, 18, 255), width=6)

    img = paint(img, trees)
    img = paint(img, hiker)
    return paint(img, birds)


def title(img, font):
    f = ImageFont.truetype(font, 315)
    lines = (('STEVEN', 90), ('DELPERCIO', 360))

    def text(d, dx=0, dy=0, fill=(255, 255, 255, 255)):
        for t, y in lines:
            d.text((112 + dx, y + dy), t, font=f, fill=fill, anchor='lt')
    img = img * (1 - .5 * paint(np.zeros_like(img), text, 40)[..., :1] / 255)
    img = paint(img, lambda d: text(d, 16, 18, (150, 48, 24, 255)))
    m = paint(np.zeros_like(img), text)[..., 0] / 255
    face = mix(np.broadcast_to(rgb('#fff6e2'), img.shape), rgb('#ffab4e'), ((Y - 90) % 270) / 230)
    return img + (face - img) * m[..., None]


def ascii_art(img, mono):
    """Each cell gets the character whose shape best matches the picture under it."""
    chars = [chr(c) for c in range(33, 127)]
    size = 10
    while ImageFont.truetype(mono, size + 1).getlength('M') <= CW + .6:
        size += 1
    f = ImageFont.truetype(mono, size)
    glyphs = []
    for c in chars:
        g = Image.new('L', (CW, CH))
        ImageDraw.Draw(g).text((CW / 2, CH * .76), c, font=f, fill=255, anchor='ms')
        glyphs.append(np.asarray(g, np.float32) / 255)
    G = np.array(glyphs)
    cells = img.reshape(ROWS, CH, COLS, CW, 3).transpose(0, 2, 1, 3, 4).reshape(-1, CH * CW, 3)
    lum = cells @ np.array([.299, .587, .114], np.float32)
    lo, hi = lum.min(1, keepdims=True), lum.max(1, keepdims=True)
    span = hi - lo
    # Compare blurred shapes so near misses still match.
    blur = lambda a: gaussian_filter(a, (0, 2.0, 1.3)).reshape(len(a), -1)
    shape = blur(((lum - lo) / np.maximum(span, 1)).reshape(-1, CH, CW))
    Gb = blur(G)
    Gb = Gb / Gb.max()
    cost = (shape ** 2).sum(1)[:, None] - 2 * shape @ Gb.T + (Gb ** 2).sum(1)[None]
    edge = cost.argmin(1)
    # Flat cells: pick by brightness, with a little variety.
    order = np.argsort(G.mean((1, 2)))
    tone = np.clip(lum.mean(1) / 255, 0, 1) ** .75
    idx = np.clip(tone * (len(order) - 1) + rng.normal(0, 3.2, len(tone)), 0, len(order) - 1).astype(int)
    pick = np.where(span[:, 0] > 34, edge, order[idx])
    # Ink from the bright pixels of the cell, paper from the dark ones.
    wt = np.clip((lum - lo) / np.maximum(span, 1), 0, 1) ** 2 + 1e-3
    ink = (cells * wt[..., None]).sum(1) / wt.sum(1)[:, None]
    inv = (1 - np.clip((lum - lo) / np.maximum(span, 1), 0, 1)) ** 2 + 1e-3
    paper = (cells * inv[..., None]).sum(1) / inv.sum(1)[:, None]
    ink = ink * np.minimum(1.35, 255 / np.maximum(ink.max(1, keepdims=True), 1))   # brighten, keep hue
    paper = np.clip(paper * .62, 0, 255)
    out = paper[:, None] + (ink - paper)[:, None] * G[pick].reshape(-1, CH * CW, 1)
    return out.reshape(ROWS, COLS, CH, CW, 3).transpose(0, 2, 1, 3, 4).reshape(H, W, 3)


def scene(font):
    img = sky()
    img = ridge(img, 1150, 190, 520, '#8c3a34', '#f08a45', 0)
    img = ridge(img, WATER, 150, 380, '#5a2530', '#c9603c', 12)
    img = city(img)
    img = bridge(img)
    img = river(np.clip(img, 0, 255))
    img = foreground(img)
    return np.clip(title(img, font), 0, 255)


if __name__ == '__main__':
    title_font, mono_font, out = sys.argv[1:4]
    src = scene(title_font)
    if len(sys.argv) > 4:
        Image.fromarray(src.astype(np.uint8)).save(sys.argv[4])
    art = ascii_art(src, mono_font)
    assert art.shape == src.shape and abs(art.mean() - src.mean()) < 60, 'ASCII pass drifted from the painting'
    Image.fromarray(art.astype(np.uint8)).save(out)
