# SPDX-License-Identifier: Apache-2.0
"""髪の部品（平面）: 束をリボン（中心の曲線＋幅）で描き、後ろ髪・横髪・前髪を組む。

  つむじから流し、頭の線より一回り外にふくらませる
  前髪は 3 束で中央を最大に。束の大中小と隙間の形を変え、毛先を細く割る
  束の重なりと輪郭に濃い影。天使の輪は頭の丸みに沿い、流れで途切れる
座標は顔の部品（face2d）と同じ: 頭の高さ = S、頭の中心 x = S/2、目の高さの顔の半幅 rx。
"""
import math
import random
import numpy as np
from PIL import Image, ImageDraw

from .colors import ramp


def _catmull(pts, n=10):
    P = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = map(np.array, (P[i - 1], P[i], P[i + 1], P[i + 2]))
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(np.array(pts[-1], float))
    return np.array(out)


def ribbon(pts, w_root, w_mid, w_tip=0.0, belly=0.35):
    """中心の曲線 pts と幅（根元・最大・毛先）から、帯の左右の縁を返す。最大の幅は belly の位置。"""
    c = _catmull(pts)
    n = len(c)
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    t = np.linspace(0, 1, n)
    w = np.where(t < belly, w_root + (w_mid - w_root) * np.sin(t / belly * math.pi / 2),
                 w_tip + (w_mid - w_tip) * np.clip(np.cos((t - belly) / (1 - belly) * math.pi / 2), 0, 1) ** 0.8)
    return c + nor * w[:, None] / 2, c - nor * w[:, None] / 2, c, w


def _lane(c, nor, w, off, frac, t0, t1, taper_tip=True):
    """帯の中の細い束: 中心からの横のずれ off（−0.5〜0.5）、幅の割合 frac、t0〜t1 の区間。"""
    n = len(c)
    i0 = int(t0 * (n - 1))
    i1 = max(i0 + 2, int(min(t1, 1.0) * (n - 1)))
    cc = c[i0:i1 + 1] + nor[i0:i1 + 1] * (w[i0:i1 + 1, None] * off)
    ww = w[i0:i1 + 1] * frac
    if taper_tip:
        ww = ww * np.clip(np.linspace(1.6, 0.0, len(ww)), 0, 1) ** 0.7     # 先へ細く尖る
    return cc + nor[i0:i1 + 1] * ww[:, None] / 2, cc - nor[i0:i1 + 1] * ww[:, None] / 2, cc


def _poly(Lp, Rp):
    return [tuple(p) for p in Lp] + [tuple(p) for p in Rp[::-1]]


def _rgba(hexc, alpha):
    return tuple(int(hexc[i:i + 2], 16) for i in (1, 3, 5)) + (alpha,)


def draw_strand(img, pts, widths, cols, light_side=-1, ring_y=None, line=None, s=1.0, belly=0.35, detail=1.0,
                rnd=None, root_shade=True):
    """束を 1 本描く。cols は [つや, 地, 1 影, 2 影]。ring_y は天使の輪の帯の高さ（画素の y）か None。
    detail が 0 なら 1 本の帯。上げるほど、毛先を割った細い束・毛の線・細かいつやが増える。"""
    rnd = rnd or random.Random(0)
    L, R, c, w = ribbon(pts, *widths, belly=belly)
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    d = ImageDraw.Draw(img)
    n = len(c)
    lanes = 1 + int(round(detail * 2.4)) if detail > 0 else 1
    body_end = 0.8 if lanes > 1 else 1.0
    k = int(body_end * (n - 1))
    d.polygon(_poly(L[:k + 1], R[:k + 1]), fill=cols[1])
    tips = []
    blunt = widths[2] > widths[1] * 0.35                     # 切りそろえた毛先（姫カット・ぱっつん）は尖らせない
    if lanes > 1:                                            # 毛先を割る: 長さの違う細い束
        for j in range(lanes):
            off = (j + 0.5) / lanes - 0.5
            t1 = 1.0 + (rnd.uniform(-0.015, 0.015) if blunt else rnd.uniform(-0.12, 0.08) - 0.08 * abs(off))
            Lt, Rt, _ = _lane(c, nor, w, off, 1.12 / lanes, body_end - 0.06, t1, taper_tip=not blunt)
            d.polygon(_poly(Lt, Rt), fill=cols[1])
            tips.append((Lt, Rt))
    dark = 1 if light_side < 0 else -1                       # 光と反対の側（nor の向きで +）
    Lb, Rb, _ = _lane(c, nor, w, dark * 0.36, 0.3, 0.0, 0.97)
    d.polygon(_poly(Lb, Rb), fill=cols[2])                   # 1 影: 光と反対の縁の帯
    Le, Re, _ = _lane(c, nor, w, dark * 0.47, 0.08, 0.05, 0.9)
    d.polygon(_poly(Le, Re), fill=cols[3])                   # 輪郭の濃い影
    if root_shade:                                           # 根元は他の束の下に入るので暗い（重なりの影）
        kr = max(2, int(0.14 * n))
        d.polygon(_poly(L[:kr], R[:kr]), fill=cols[2])
    if detail > 0:                                           # 毛の線: 流れに沿って、中間調に多く
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for _ in range(int(2 + detail * 5)):
            off = rnd.uniform(-0.38, 0.38)
            t0, t1 = rnd.uniform(0.08, 0.35), rnd.uniform(0.55, 0.97)
            i0, i1 = int(t0 * (n - 1)), int(t1 * (n - 1))
            seg = c[i0:i1] + nor[i0:i1] * (w[i0:i1, None] * off)
            shade_side = off * dark > 0.1
            rgb = _rgba(cols[3], 110) if shade_side else _rgba(cols[2], 170)
            m = len(seg)
            for q in range(m - 1):
                wd = max(1, int(round(s * (1.3 - 1.0 * q / max(m - 1, 1)))))
                ld.line([tuple(seg[q]), tuple(seg[q + 1])], fill=rgb, width=wd)
        img.alpha_composite(layer)
    if ring_y is not None and c[:, 1].min() < ring_y < c[:, 1].max():   # 天使の輪: 帯の高さで、流れに沿った三角
        i0 = int(np.argmin(np.abs(c[:, 1] - ring_y)))
        span = max(3, n // 8)
        i1 = min(n - 1, i0 + span)
        ib = max(0, i0 - span // 2)
        for j in range(max(1, lanes - 1)):
            off = -dark * (0.05 + 0.3 * j / max(lanes - 1, 1))
            a_ = c[i0] + nor[i0] * w[i0] * (off + 0.12)
            b_ = c[i0] + nor[i0] * w[i0] * (off - 0.12)
            tip = c[i1] + nor[i1] * w[i1] * off
            back = c[ib] + nor[ib] * w[ib] * off
            d.polygon([tuple(back), tuple(a_), tuple(tip), tuple(b_)], fill=cols[0])
        if detail > 0.5:                                     # 細かいつや（白の丸ペンの点）
            for _ in range(int(detail * 3)):
                ii = min(n - 1, max(0, i0 + rnd.randint(-span, span)))
                p = c[ii] + nor[ii] * w[ii] * rnd.uniform(-0.3, 0.3) * -dark
                r = s * rnd.uniform(0.6, 1.2)
                d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill="#ffffff")
    if line:
        lw = max(1, int(1.1 * s))
        d.line([tuple(p) for p in L[:k + 1]], fill=line, width=lw)
        d.line([tuple(p) for p in R[:k + 1]], fill=line, width=lw)
        for Lt, Rt in tips:
            d.line(_poly(Lt, Rt), fill=line, width=max(1, int(0.8 * s)))


def wisps(img, starts, line, s=1.0, rnd=None, length=0.5, rx=100.0):
    """遊び毛・おくれ毛: 輪郭から外へ逃げる細い毛。starts は (点, 向き) の列。"""
    rnd = rnd or random.Random(1)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    rgb = _rgba(line, 200)
    for (x, y), (dx, dy) in starts:
        ln = rx * length * rnd.uniform(0.6, 1.2)
        bend = rnd.uniform(-0.5, 0.5)
        pts = [(x + dx * ln * t - bend * ln * t * t * dy, y + dy * ln * t + bend * ln * t * t * dx + 0.15 * ln * t * t)
               for t in np.linspace(0, 1, 18)]
        for q in range(len(pts) - 1):
            ld.line([pts[q], pts[q + 1]], fill=rgb, width=max(1, int(round(s * (1.1 - 0.9 * q / 17)))))
    img.alpha_composite(layer)


def _bend(p0, p1, sway):
    return ((p0[0] + p1[0]) / 2 + sway, (p0[1] + p1[1]) / 2)


def layout(style="bob", bangs="split3", length=1.0, part=0.15, seed=7, volume=0.12, detail=1.0):
    """束の並び（頭の座標: 中心 (0,0)、頭頂 y = −1.05、あご y = 1.3、顔の半幅 = 1）を返す。
    返り値: {"back": [...], "side": [...], "front": [...]}、各要素は (点の列, (根元, 最大, 毛先の幅), 天使の輪の t)。"""
    rnd = random.Random(seed)
    out = {"back": [], "side": [], "front": []}
    crown = (part, -1.08)
    end_y = {"short": 0.7, "bob": 1.45, "long": 3.2, "hime": 2.6}[style] * length
    vol = 1.0 + volume                                       # 頭の線より一回り外（一回り＝ 1 割強）
    # 後ろ髪: つむじから左右へ回り込み、外へふくらんでから下へ。大中小を混ぜる
    nb = 9 + int(round(5 * detail))
    for i in range(nb):
        a = math.pi * (0.08 + 0.84 * i / (nb - 1))           # 左上から右上へ
        side = -math.cos(a)
        top = (side * 0.95 * vol, -0.55 - 0.45 * math.sin(a))
        mid = (side * 1.12 * vol + rnd.uniform(-0.05, 0.05), 0.35)
        bot = (side * (1.0 + 0.15 * abs(side)) * vol + rnd.uniform(-0.12, 0.12), end_y + rnd.uniform(-0.15, 0.12))
        w = rnd.choice((0.55, 0.75, 0.95))
        out["back"].append(([crown, top, mid, bot], (0.15, w, 0.02), 0.18))
    # 横髪: 耳の前を通って、あごの下まで（姫カットはあごで切りそろえる）
    for sx in (-1, 1):
        sides = ((0.42, 0.0), (0.28, 0.25), (0.2, 0.12))[:2 + (detail > 0.5)]
        for k, (w, dl) in enumerate(sides):
            x0 = sx * (0.72 + 0.12 * k)
            yend = 1.25 if style == "hime" else min(end_y, 1.3 + dl + 0.4 * (style != "short"))
            pts = [(crown[0] + sx * 0.3, -1.0), (sx * 0.98 * vol, -0.45), (x0 * vol + sx * 0.05, 0.5), (x0 + sx * 0.02 * k, yend)]
            out["side"].append((pts, (0.1, w, 0.0 if style != "hime" else w * 0.9), 0.22 if k == 0 else None))
    # 前髪: 3 束で中央を最大に、間に小さい束、長さと向きを不ぞろいに
    if bangs == "straight":                                  # ぱっつん: 1 枚の紙から束に分け、ギザギザはランダム
        xs = [-0.78, -0.45, -0.12, 0.2, 0.5, 0.8]
        for x in xs:
            yb = 0.02 + rnd.uniform(-0.04, 0.04)
            out["front"].append(([crown, (x * 0.7, -0.6), (x, yb)], (0.2, 0.42, 0.18), 0.35))
    else:
        main = [(-0.62, 0.05, 0.7), (0.0, 0.18, 0.95), (0.6, 0.0, 0.75)]
        if bangs == "side_swept":
            main = [(-0.75, -0.05, 0.6), (-0.2, 0.12, 0.85), (0.45, 0.22, 1.0)]
        for x, y, w in main:
            sway = (x - crown[0]) * 0.25
            out["front"].append(([crown, (crown[0] + (x - crown[0]) * 0.45, -0.55), _bend((x * 0.9, -0.3), (x, y), sway), (x, y)],
                                 (0.45, w * 0.95, 0.0), 0.32))
        for x in (-0.3, 0.32):                               # 小さい束（隙間の形を変える）
            out["front"].append(([crown, (x * 0.6, -0.5), (x, -0.08 + rnd.uniform(-0.06, 0.08))], (0.2, 0.4, 0.0), None))
        if detail > 0.5:                                     # さらに細い束を不ぞろいに（大中小）
            for x in (-0.85, -0.45, 0.15, 0.45, 0.82)[:int(2 + detail * 3)]:
                out["front"].append(([crown, (x * 0.55, -0.55), (x + rnd.uniform(-0.05, 0.05), 0.05 + rnd.uniform(-0.12, 0.1))],
                                     (0.12, rnd.uniform(0.22, 0.32), 0.0), None))
        if bangs == "over_eye":                              # 片目にかかる束
            out["front"].append(([crown, (0.25, -0.5), (0.5, 0.05), (0.42, 0.42)], (0.2, 0.6, 0.0), 0.3))
    return out


def draw_hair(size, part_layer, hair="#dcdbe8", light_side=-1, style="bob", bangs="split3", length=1.0,
              seed=7, ss=3, canvas=None, origin=None, detail=1.0, wisp=True):
    """髪の層を描く。part_layer は "back"（顔の後ろ）、"front"（横髪と前髪）、"side"（横髪だけ）、"bangs"（前髪だけ）。
    canvas と origin（頭の左上の位置）を渡すと、その上に描く。返り値は RGBA の画像。"""
    S = size * ss
    W, H = canvas if canvas else (int(S * 1.7), int(S * 3.6))
    ox, oy = origin if origin else (W / 2 - S / 2, S * 0.25)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cols = ramp(hair, shadows=2, lights=1)                   # [つや, 地, 1 影, 2 影]
    line = ramp(hair, shadows=3, lights=0)[-1]               # 線は髪の最暗（色トレス）
    rx = S * 0.37
    cx, cy = ox + S / 2, oy + S * 0.42

    def tr(p):
        return (cx + p[0] * rx, cy + p[1] * rx)

    lay = layout(style, bangs, length, seed=seed, detail=detail)
    rnd = random.Random(seed * 31 + {"back": 1, "front": 2, "side": 3, "bangs": 4}[part_layer])
    ring_y = cy - 0.62 * rx                                  # 天使の輪の帯: 頭の上の方の 1 本の高さにそろえる
    groups = {"back": ["back"], "front": ["side", "front"], "side": ["side"], "bangs": ["front"]}[part_layer]
    d = ImageDraw.Draw(img)
    if part_layer == "back":                                 # 束の間の奥の暗い色: 隣り合う束の中心線の間だけ
        cs = [_catmull([tr(p) for p in pts]) for pts, _, _ in lay["back"]]
        m = min(len(c) for c in cs)
        cs = [c[np.linspace(0, len(c) - 1, m).astype(int)][: int(m * 0.88)] for c in cs]
        for c0, c1 in zip(cs, cs[1:]):
            d.polygon([tuple(p) for p in c0] + [tuple(p) for p in c1[::-1]], fill=cols[3])
    for g in groups:
        for pts, (w0, w1, w2), ring in lay[g]:
            draw_strand(img, [tr(p) for p in pts], (w0 * rx, w1 * rx, w2 * rx), cols, light_side,
                        ring_y if ring is not None else None, line, s=ss,
                        belly=0.62 if g == "front" else 0.35,   # 前髪は毛先寄りが太く、根元は他の束に隠れる
                        detail=detail, rnd=rnd, root_shade=g != "back")
    if wisp and detail > 0.3:                                # 遊び毛: 頭の横・毛先の外・つむじ
        st = []
        if part_layer in ("back", "front"):
            st += [((cx + sx * rx * 1.05, cy - rx * 0.6), (sx * 0.8, -0.2)) for sx in (-1, 1)]
            st += [((cx + sx * rx * 1.15, cy + rx * 0.4), (sx * 0.6, 0.8)) for sx in (-1, 1)]
        if part_layer in ("bangs", "front"):
            st += [((cx + rx * 0.2, cy - rx * 1.02), (0.3, -0.9))]   # アホ毛に近い 1 本
        wisps(img, st[:int(1 + detail * 4)], line, s=ss, rnd=rnd, rx=rx, length=0.45)
    return img
