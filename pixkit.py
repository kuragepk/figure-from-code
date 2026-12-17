# SPDX-License-Identifier: Apache-2.0
"""Small helpers for drawing pixel art from code: masks, parts with their own line and shade,
ribbons along curves, and nearest-neighbour export. Native pixels only; scale up at the end."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_rect = ImageDraw.ImageDraw.rectangle


def _rect_sorted(self, xy, *a, **k):
    """座標の左右・上下が逆でも描く（関節の左右は案ごとに入れ替わるため）。"""
    x0, y0, x1, y1 = xy
    return _rect(self, [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], *a, **k)


ImageDraw.ImageDraw.rectangle = _rect_sorted


def hexc(h, a=255):
    h = h.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def bez(pts, n=48):
    out = []
    for i in range(n + 1):
        t = i / n
        p = [tuple(q) for q in pts]
        while len(p) > 1:
            p = [((1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1]) for a, b in zip(p, p[1:])]
        out.append(p[0])
    return out


def edge(m):
    p = np.pad(m, 1)
    core = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~core


def outer(m):
    p = np.pad(m, 1)
    near = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return near & ~m


def shift(m, dx, dy):
    """out[y, x] = m[y + dy, x + dx]"""
    h, w = m.shape
    out = np.zeros_like(m)
    ys = slice(max(0, -dy), min(h, h - dy))
    xs = slice(max(0, -dx), min(w, w - dx))
    yd = slice(max(0, dy), min(h, h + dy))
    xd = slice(max(0, dx), min(w, w + dx))
    out[ys, xs] = m[yd, xd]
    return out


class Canvas:
    def __init__(self, w, h, bg=None):
        self.w, self.h = w, h
        self.a = np.zeros((h, w, 4), np.uint8)
        if bg:
            self.a[:, :] = hexc(bg)
        self.figure = np.zeros((h, w), bool)

    # --- masks -------------------------------------------------------------
    def mask(self, fn):
        m = Image.new('L', (self.w, self.h), 0)
        fn(ImageDraw.Draw(m))
        return np.array(m) > 127

    # --- painting ------------------------------------------------------------
    def put(self, m, col):
        self.a[m] = hexc(col) if isinstance(col, str) else col

    def part(self, m, fill, line=None, shade=None, sh=(2, 2), light=None, lt=(-2, -2), fig=True):
        """Fill a mask; shade the side away from the light; draw its own 1 px edge."""
        self.put(m, fill)
        if shade:
            self.put(m & ~shift(m, sh[0], sh[1]), shade)
        if light:
            self.put(m & ~shift(m, lt[0], lt[1]), light)
        if line:
            self.put(edge(m), line)
        if fig:
            self.figure |= m

    def px(self, x, y, col):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.a[y, x] = hexc(col)

    def stamp(self, x0, y0, rows, pal):
        for j, row in enumerate(rows):
            for i, ch in enumerate(row):
                if ch in pal:
                    self.px(x0 + i, y0 + j, pal[ch])

    def outline_figure(self, col='#0a0a0a'):
        self.put(outer(self.figure), col)

    def image(self):
        return Image.fromarray(self.a, 'RGBA')


# --- shape helpers that draw onto an ImageDraw with fill=255 ---------------------
def disc(d, c, r, ry=None):
    ry = r if ry is None else ry
    d.ellipse([c[0] - r, c[1] - ry, c[0] + r, c[1] + ry], fill=255)


def taper(d, p, q, r1, r2):
    dx, dy = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dy) or 1
    nx, ny = -dy / L, dx / L
    d.polygon([(p[0] + nx * r1, p[1] + ny * r1), (q[0] + nx * r2, q[1] + ny * r2),
               (q[0] - nx * r2, q[1] - ny * r2), (p[0] - nx * r1, p[1] - ny * r1)], fill=255)
    disc(d, p, r1)
    disc(d, q, r2)


def ribbon(d, pts, w0, w1, w2, n=48, peak=0.45):
    """Spindle along a bezier: width w0 at the root, w1 at `peak`, w2 at the tip."""
    c = bez(pts, n)
    left, right = [], []
    for i, (x, y) in enumerate(c):
        t = i / n
        if t < peak:
            s = t / peak
            w = w0 + (w1 - w0) * (3 * s * s - 2 * s * s * s)
        else:
            s = (t - peak) / (1 - peak)
            w = w1 + (w2 - w1) * (3 * s * s - 2 * s * s * s)
        a = c[max(0, i - 1)]
        b = c[min(n, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L, dx / L
        left.append((x + nx * w / 2, y + ny * w / 2))
        right.append((x - nx * w / 2, y - ny * w / 2))
    d.polygon(left + right[::-1], fill=255)


def poly(d, pts):
    d.polygon(pts, fill=255)


# --- background helpers ------------------------------------------------------------
BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0


def dither_mix(cv, region, col_a, col_b, t):
    """Ordered dither between two colours; t is an array (0..1) the size of the canvas."""
    h, w = region.shape
    th = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
    use_b = (t > th) & region
    cv.put(region & ~use_b, col_a)
    cv.put(use_b, col_b)


def text(cv, xy, s, col, size=12, bold=True, scale=1, font_dir=None):
    path = f"{font_dir}/PixelMplus12/PixelMplus12-{'Bold' if bold else 'Regular'}.ttf"
    f = ImageFont.truetype(path, size)
    m = Image.new('L', (cv.w // scale + 8, size + 6), 0)
    d = ImageDraw.Draw(m)
    d.fontmode = '1'
    d.text((0, 0), s, font=f, fill=255)
    bbox = m.getbbox()
    if not bbox:
        return 0
    m = m.crop((0, 0, bbox[2], size + 4))
    if scale > 1:
        m = m.resize((m.width * scale, m.height * scale), Image.NEAREST)
    arr = np.array(m) > 127
    x0, y0 = xy
    hh, ww = arr.shape
    region = np.zeros((cv.h, cv.w), bool)
    ys, xs = np.nonzero(arr)
    ys, xs = ys + y0, xs + x0
    ok = (ys >= 0) & (ys < cv.h) & (xs >= 0) & (xs < cv.w)
    region[ys[ok], xs[ok]] = True
    cv.put(region, col)
    return ww


def save_scaled(img, path, k):
    img.resize((img.width * k, img.height * k), Image.NEAREST).save(path)
