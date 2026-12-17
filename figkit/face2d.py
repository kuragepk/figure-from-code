# SPDX-License-Identifier: Apache-2.0
"""顔の部品（平面）: パラメータで描くアニメ調の顔と表情。

上まぶたが一番太く暗い。つやは光の側に大 1・反対に小 1。表情は FACS の動きを参考にした。
4 倍の大きさで描いてから縮める（線をなめらかにする）。
"""
import math
import numpy as np
from PIL import Image, ImageDraw

from .colors import ramp, hex2rgb

# 頭の高さ（頭頂→あご）に対する割合。real は Loomis 系、ほかは目視で測った目安。
FACE = {
    "real": {"hairline": 0.17, "brow": 0.44, "eye": 0.50, "nose": 0.72, "mouth": 0.82, "eye_w": 0.14, "eye_h": 0.05},
    "anime": {"hairline": 0.25, "brow": 0.47, "eye": 0.56, "nose": 0.72, "mouth": 0.82, "eye_w": 0.18, "eye_h": 0.12},
    "round": {"hairline": 0.28, "brow": 0.47, "eye": 0.58, "nose": 0.74, "mouth": 0.84, "eye_w": 0.21, "eye_h": 0.24},
    "cool": {"hairline": 0.22, "brow": 0.44, "eye": 0.50, "nose": 0.70, "mouth": 0.81, "eye_w": 0.19, "eye_h": 0.11},
    "chibi": {"hairline": 0.35, "brow": 0.55, "eye": 0.63, "nose": 0.76, "mouth": 0.84, "eye_w": 0.24, "eye_h": 0.22},
}

# 顔の幅（頭の高さに対して、目の高さでの幅）とあごの細さ。実測では顔の幅 / 頭の高さは 0.71〜0.96
# （男の子 0.71、標準 0.74〜0.85、幼い丸い目 0.96）。
SHAPE = {"real": (0.70, 0.55), "anime": (0.76, 0.6), "cool": (0.74, 0.62), "round": (0.86, 0.45), "chibi": (0.94, 0.35)}

# 表情の型。brow: 眉の高さ（目の高さに対する持ち上げ）、tilt: 眉の傾き（+ で眉頭が上がる＝八の字）、
# lid: 上まぶたが虹彩を隠す割合、smile: 下まぶたの持ち上げ（目が弧になる）、mouth: 口の型、
# corner: 口角（+ で上）、open: 口の開き、blush: 頬の赤み、look: 視線（−1〜1）
EXPRESSIONS = {
    "neutral":   dict(brow=0.0, tilt=0.0, lid=0.18, smile=0.0, mouth="line", corner=0.0, open=0.0, blush=0.0),
    "calm_cool": dict(brow=-0.02, tilt=-0.05, lid=0.38, smile=0.0, mouth="line", corner=0.01, open=0.0, blush=0.0),
    "faint_smile": dict(brow=0.01, tilt=0.08, lid=0.25, smile=0.25, mouth="smile", corner=0.25, open=0.0, blush=0.15),
    "happy":     dict(brow=0.04, tilt=0.05, lid=0.1, smile=0.7, mouth="open_smile", corner=0.6, open=0.5, blush=0.4),  # AU6+12
    "sad":       dict(brow=0.02, tilt=0.45, lid=0.3, smile=0.0, mouth="frown", corner=-0.4, open=0.0, blush=0.0),  # AU1+4+15
    "angry":     dict(brow=-0.05, tilt=-0.5, lid=0.15, smile=0.15, mouth="tight", corner=-0.2, open=0.0, blush=0.0),  # AU4+5+7+23
    "surprised": dict(brow=0.12, tilt=0.1, lid=-0.05, smile=0.0, mouth="o", corner=0.0, open=0.8, blush=0.0),  # AU1+2+5+26
    "shy":       dict(brow=0.02, tilt=0.35, lid=0.3, smile=0.1, mouth="wavy", corner=-0.1, open=0.0, blush=0.9, look=-0.6),
    "jito":      dict(brow=-0.03, tilt=-0.1, lid=0.55, smile=0.05, mouth="line", corner=-0.1, open=0.0, blush=0.0),  # ジト目
    "troubled":  dict(brow=0.03, tilt=0.4, lid=0.2, smile=0.2, mouth="small_open", corner=-0.15, open=0.25, blush=0.1),
}


def _bez(p0, p1, p2, n=24):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]) for t in (i / n for i in range(n + 1))]


def _taper(d, pts, w0, w1, fill):
    """太さが w0 から w1 へ変わる線（入り抜き）。"""
    n = len(pts)
    for i in range(n - 1):
        w = w0 + (w1 - w0) * i / max(n - 2, 1)
        d.line([pts[i], pts[i + 1]], fill=fill, width=max(1, int(round(w))))
        d.ellipse([pts[i][0] - w / 2, pts[i][1] - w / 2, pts[i][0] + w / 2, pts[i][1] + w / 2], fill=fill)


def _mask(size, poly=None, ellipse=None, rect=None):
    m = Image.new("L", size, 0)
    md = ImageDraw.Draw(m)
    if poly:
        md.polygon(poly, fill=255)
    if ellipse:
        md.ellipse(ellipse, fill=255)
    if rect:
        md.rectangle(rect, fill=255)
    return np.asarray(m)


def eye(img, cx, cy, w, h, side, iris_hex, ex, line="#1c1826", sclera="#fbfaf8", light_side=-1, s=1.0, lid_color=None):
    """片目を img（RGBA）に描く。side は −1（画面の左）か 1。light_side は光の来る向き（−1 = 画面の左上）。"""
    d = ImageDraw.Draw(img)
    lid = float(ex.get("lid", 0.18))
    smile = float(ex.get("smile", 0.0))
    look = float(ex.get("look", 0.0))
    top = cy - h / 2
    bot = cy + h / 2 - smile * h * 0.45
    inner, outer = cx - side * w / 2, cx + side * w / 2
    lift = h * 0.10                                    # 目尻を少し上げる
    up = _bez((inner, cy + h * 0.05), (cx, top - h * 0.25), (outer, cy - lift))
    lo = _bez((inner, cy + h * 0.05), (cx, bot + h * 0.12), (outer, cy - lift + h * 0.1))
    if smile > 0.55:                                   # 笑って目が弧になる（AU6）
        _taper(d, _bez((inner, cy + h * 0.15), (cx, cy - h * 0.55), (outer, cy + h * 0.1)), 2.6 * s, 1.6 * s, line)
        return
    shape = up + lo[::-1]
    d.polygon(shape, fill=sclera)
    # 虹彩: 高さは目の 92%、幅は目の 52%。上が暗く下が明るい 4 段
    ri = ramp(iris_hex, shadows=2, lights=1)
    iw, ih = w * 0.52, h * 0.92
    ix = cx + look * w * 0.18
    box = [ix - iw / 2, cy - ih / 2, ix + iw / 2, cy + ih / 2]
    eye_m = _mask(img.size, poly=shape)
    for k, col in enumerate([ri[3], ri[2], ri[1], ri[0]]):
        m = np.minimum(np.minimum(eye_m, _mask(img.size, ellipse=box)),
                       _mask(img.size, rect=[0, cy - ih / 2 + ih * k / 4 * 0.95, img.size[0], img.size[1]]))
        img.paste(hex2rgb(col) + (255,), (0, 0), Image.fromarray(m))
    pr = iw * 0.4 / 2                                  # 瞳孔は虹彩の幅の約 40%
    m = np.minimum(eye_m, _mask(img.size, ellipse=[ix - pr, cy - pr * 1.15, ix + pr, cy + pr * 1.15]))
    img.paste(hex2rgb(ri[3]) + (255,), (0, 0), Image.fromarray(m))
    r1, r2 = iw * 0.17, iw * 0.08                      # つや: 光の側に大 1、反対の下に小 1
    hx, hy = ix + light_side * iw * 0.18, cy - ih * 0.22
    hx2, hy2 = ix - light_side * iw * 0.2, cy + ih * 0.22
    for e in ([hx - r1, hy - r1 * 1.2, hx + r1, hy + r1 * 1.2], [hx2 - r2, hy2 - r2, hx2 + r2, hy2 + r2]):
        img.paste((255, 255, 255, 255), (0, 0), Image.fromarray(np.minimum(eye_m, _mask(img.size, ellipse=e))))
    if lid > 0:                                        # 上まぶたが虹彩を隠す（半目・ジト目）
        ly = top + (bot - top) * lid
        cover = _bez((inner, max(cy + h * 0.05, ly)), (cx, ly - h * 0.05), (outer, max(cy - lift, ly - h * 0.05)))
        img.paste(lid_color or (246, 231, 223, 255), (0, 0), Image.fromarray(_mask(img.size, poly=up + cover[::-1])))
        up = cover
    _taper(d, up, 1.6 * s, 3.6 * s, line)              # 上まぶた: 目尻へ太く
    tip = up[-1]
    d.line([tip, (tip[0] + side * w * 0.12, tip[1] - h * 0.12)], fill=line, width=max(1, int(2.2 * s)))
    _taper(d, lo[len(lo) // 2:], 0.8 * s, 1.4 * s, line)   # 下まぶたは細く短く


def brow(d, cx, y, w, side, ex, color, s=1.0):
    tilt = ex.get("tilt", 0.0)
    inner, outer = cx - side * w / 2, cx + side * w / 2
    yi = y - tilt * w * 0.35
    yo = y + tilt * w * 0.25
    pts = _bez((inner, yi), (cx, min(yi, yo) - w * 0.12), (outer, yo))
    _taper(d, pts, 2.6 * s, 1.0 * s, color)


def mouth(d, cx, y, w, ex, line="#6b3a44", inside="#a8545e", s=1.0):
    kind, c, op = ex.get("mouth", "line"), ex.get("corner", 0.0), ex.get("open", 0.0)
    hw = w / 2
    if kind == "o":
        r = w * 0.22 * (0.6 + op)
        d.ellipse([cx - r * 0.8, y - r, cx + r * 0.8, y + r], fill=inside, outline=line, width=max(1, int(1.6 * s)))
    elif kind in ("open_smile", "small_open"):
        k = 1.0 if kind == "open_smile" else 0.55
        top = _bez((cx - hw * k, y - c * hw * 0.3), (cx, y - hw * 0.05), (cx + hw * k, y - c * hw * 0.3))
        bot = _bez((cx - hw * k, y - c * hw * 0.3), (cx, y + hw * op * 0.9), (cx + hw * k, y - c * hw * 0.3))
        d.polygon(top + bot[::-1], fill=inside, outline=line)
    elif kind == "wavy":
        pts = [(cx - hw * 0.6 + i * hw * 0.3, y + (1 if i % 2 else -1) * hw * 0.06) for i in range(5)]
        d.line(pts, fill=line, width=max(1, int(1.6 * s)))
    else:
        bend = {"line": 0.0, "smile": 0.35, "frown": -0.35, "tight": -0.1}.get(kind, 0.0) + c * 0.3
        pts = _bez((cx - hw * 0.55, y - bend * hw * 0.4), (cx, y + bend * hw * 0.25), (cx + hw * 0.55, y - bend * hw * 0.4))
        _taper(d, pts, 1.2 * s, 1.8 * s, line)


def draw_face(size=256, style="cool", expression="neutral", iris="#3fc1b0", skin="#f6e7df", hair_line="#5b5676",
              turn=0.0, light_side=-1, bg=None, extra=None, ss=4):
    """顔だけの画像（RGBA）を返す。頭の高さ = size。輪郭は卵形。
    turn は 0 = 正面、+ で画面の右を向く（3/4 は 0.5 くらい。奥の目を細くする HEAD-07）。"""
    S = size * ss
    f = FACE[style]
    ex = dict(EXPRESSIONS[expression]); ex.update(extra or {})
    img = Image.new("RGBA", (S, S), bg or (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = S / 2 + turn * S * 0.08
    rs = ramp(skin, shadows=2, lights=1, shadow_target=20, hue_step=8)   # 肌の影は赤・橙へ
    fw, chin = SHAPE.get(style, (0.76, 0.6))
    rx, top, bot = fw * S / 2, S * 0.01, S * 0.995
    outline = []                                       # 卵形: 下へ行くほど細くなり、あごで chin の細さに
    for i in range(121):
        t = 2 * math.pi * i / 120
        u = -math.cos(t)                               # −1 = 頭頂、1 = あご
        y = top + (u + 1) / 2 * (bot - top)
        half = rx * math.sqrt(max(0.0, 1 - u * u)) ** (0.85 if u > 0 else 1.0)
        if u > 0:
            half *= 1 - chin * u ** 2.2
        outline.append((cx + (half if math.sin(t) > 0 else -half), y))
    d.polygon(outline, fill=rs[1])
    face_m = _mask(img.size, poly=outline)
    sx = cx - light_side * rx * 0.55                   # 光と反対の頬の影（顔の形で切り抜く）
    shade = np.minimum(face_m, _mask(img.size, ellipse=[sx - rx * 0.6, S * 0.45, sx + rx * 0.9 * 1, S * 1.05]))
    shade = np.minimum(shade, 255 - _mask(img.size, ellipse=[cx - rx * 1.0 + light_side * rx * 0.12, S * 0.0,
                                                               cx + rx * 0.92 + light_side * rx * 0.12, S * 0.965]))
    img.paste(hex2rgb(rs[2]) + (255,), (0, 0), Image.fromarray(shade))
    ew, eh = f["eye_w"] * S, f["eye_h"] * S
    ey = f["eye"] * S
    ex_off = ew                                        # 目と目の間は目 1 つ分
    for side in (-1, 1):
        far = (side > 0) == (turn < 0)
        k = 1 - 0.35 * min(abs(turn) / 0.5, 1) if far and turn else 1.0
        ecx = cx + side * ex_off * (1 - abs(turn) * 0.25)
        eye(img, ecx, ey, ew * k, eh, side, iris, ex, light_side=light_side, s=ss, lid_color=hex2rgb(rs[1]) + (255,))
        brow(d, ecx, ey - eh / 2 - S * (f["eye"] - f["brow"]) * 0.55 - float(ex.get("brow", 0)) * S,
             ew * 1.05 * k, side, ex, hair_line, s=ss)
    nx = cx + turn * S * 0.05
    d.line([(nx, f["nose"] * S - S * 0.01), (nx - light_side * S * 0.008, f["nose"] * S + S * 0.01)], fill=rs[2], width=int(2 * ss))
    mouth(d, cx, f["mouth"] * S, S * 0.16, ex, s=ss)
    blush = float(ex.get("blush", 0))
    if blush > 0:                          # 頬の赤み: 目の下の楕円
        a = int(150 * blush)
        bl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bl)
        for side in (-1, 1):
            bx = cx + side * ex_off * 1.1
            bd.ellipse([bx - ew * 0.55, ey + eh * 0.75, bx + ew * 0.55, ey + eh * 1.25], fill=(232, 120, 140, a))
            if blush > 0.6:
                for i in range(3):
                    x0 = bx - ew * 0.3 + i * ew * 0.25
                    bd.line([(x0, ey + eh * 1.15), (x0 + ew * 0.12, ey + eh * 0.85)], fill=(210, 90, 110, 200), width=int(1.5 * ss))
        bl.putalpha(Image.fromarray(np.minimum(np.asarray(bl.split()[3]), face_m)))
        img = Image.alpha_composite(img, bl)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def bangs_over(face_img, strands, through=0.5):
    """前髪を顔の上に重ねる。目にかかる部分は不透明度 through で透かす。
    strands は hair2d.ribbon で描いた RGBA の前髪。through=1 で透かさない（目の上に髪をかぶせる）。"""
    out = face_img.copy()
    out.alpha_composite(strands)
    if through < 1:
        ghost = face_img.copy()
        ghost.putalpha(Image.fromarray((np.asarray(face_img.split()[3]) * (1 - through)).astype("uint8")))
        out.alpha_composite(ghost)
    return out
