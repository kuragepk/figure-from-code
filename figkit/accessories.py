# SPDX-License-Identifier: Apache-2.0
"""アクセサリーの部品（平面）。どれも img（RGBA）に、位置と大きさ（px）を指定して描く。

  リボン: 影は結び目から放射状、厚みは形を少しずらして作る
  眼鏡: レンズと顔の間に空間、横から見てレンズが目を覆うとゴーグルに見える
  カチューシャ: 耳の後ろから耳の後ろへ、頭の中心よりやや前を通る
  数は絞り、強い差し色は 1 色
ヘッドホン・光輪・チョーカー・耳飾りは、頭の球に沿わせる推測で作った。
"""
import math
from PIL import ImageDraw

from .colors import ramp


def _rot(pts, cx, cy, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c) for x, y in pts]


def bow(img, x, y, size, color="#3fc1b0", angle=0.0, tails=True):
    """リボン: 左右の輪・結び目・垂れ。影は結び目から放射状の涙形。"""
    d = ImageDraw.Draw(img)
    c = ramp(color, shadows=2, lights=1)
    line = ramp(color, shadows=3, lights=0)[-1]
    w, h = size, size * 0.62
    for sx in (-1, 1):
        loop = [(x, y), (x + sx * w * 0.55, y - h * 0.55), (x + sx * w * 0.62, y + h * 0.05), (x + sx * w * 0.5, y + h * 0.5)]
        d.polygon(_rot(loop, x, y, angle), fill=c[1], outline=line)
        tear = [(x + sx * w * 0.08, y), (x + sx * w * 0.42, y - h * 0.2), (x + sx * w * 0.4, y + h * 0.18)]
        d.polygon(_rot(tear, x, y, angle), fill=c[2])        # 結び目から放射状の影
        if tails:
            tail = [(x + sx * w * 0.05, y + h * 0.1), (x + sx * w * 0.3, y + h * 1.1), (x + sx * w * 0.18, y + h * 1.0),
                    (x + sx * w * 0.08, y + h * 1.15), (x - sx * w * 0.02, y + h * 0.15)]
            d.polygon(_rot(tail, x, y, angle), fill=c[2] if sx < 0 else c[1], outline=line)
    k = size * 0.13
    d.rounded_rectangle([x - k, y - k * 1.2, x + k, y + k * 1.2], radius=k * 0.5, fill=c[1], outline=line)
    d.line([(x - k * 0.4, y - k * 0.6), (x - k * 0.4, y + k * 0.6)], fill=c[0], width=max(1, int(size * 0.03)))


def window_clip(img, x, y, size, frame="#2a2933", glass="#8ee6d8", angle=-12.0):
    """四角い窓の髪飾り。枠・十字の桟・ガラスのつや。"""
    d = ImageDraw.Draw(img)
    g = ramp(glass, shadows=1, lights=1)
    h = size / 2
    box = [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
    d.polygon(_rot(box, x, y, angle), fill=g[1], outline=frame, width=max(1, int(size * 0.12)))
    d.line(_rot([(x, y - h), (x, y + h)], x, y, angle), fill=frame, width=max(1, int(size * 0.07)))
    d.line(_rot([(x - h, y), (x + h, y)], x, y, angle), fill=frame, width=max(1, int(size * 0.07)))
    d.polygon(_rot([(x - h * 0.8, y - h * 0.8), (x - h * 0.25, y - h * 0.8), (x - h * 0.8, y - h * 0.25)], x, y, angle), fill=g[0])


def glasses(img, eyes, eye_w, color="#2a2933", lens="#dfe9ff"):
    """眼鏡: 両目の中心 eyes=[(x,y),(x,y)] に、目の幅より一回り大きいレンズ。レンズの光は白に近い色。"""
    d = ImageDraw.Draw(img)
    rw, rh = eye_w * 0.75, eye_w * 0.5
    for ex, ey in eyes:
        d.rounded_rectangle([ex - rw, ey - rh, ex + rw, ey + rh * 1.05], radius=rh * 0.5, outline=color, width=max(1, int(eye_w * 0.08)))
        d.line([(ex - rw * 0.6, ey - rh * 0.4), (ex - rw * 0.2, ey - rh * 0.75)], fill=lens, width=max(1, int(eye_w * 0.07)))
    (ax, ay), (bx, by) = sorted(eyes)
    d.line([(ax + rw, ay - rh * 0.2), (bx - rw, by - rh * 0.2)], fill=color, width=max(1, int(eye_w * 0.07)))


def headband(img, cx, top_y, rx, color="#2a2933", flowers=None):
    """カチューシャ: 頭頂の少し前の弧。flowers に色を渡すと弧に沿って花（向きを少しずつ変える）。"""
    d = ImageDraw.Draw(img)
    c = ramp(color, shadows=1, lights=1)
    box = [cx - rx * 1.06, top_y + rx * 0.08, cx + rx * 1.06, top_y + rx * 1.3]
    d.arc(box, 190, 350, fill=c[1], width=max(2, int(rx * 0.1)))
    d.arc(box, 220, 300, fill=c[0], width=max(1, int(rx * 0.03)))
    if flowers:
        for i, a in enumerate((215, 245, 275, 305, 335)):
            t = math.radians(a)
            fx = cx + rx * 1.06 * math.cos(t)
            fy = top_y + rx * 0.69 + rx * 0.61 * math.sin(t)
            r = rx * 0.11
            for k in range(5):
                u = math.radians(k * 72 + i * 17)
                d.ellipse([fx + r * 0.7 * math.cos(u) - r * 0.6, fy + r * 0.7 * math.sin(u) - r * 0.6,
                           fx + r * 0.7 * math.cos(u) + r * 0.6, fy + r * 0.7 * math.sin(u) + r * 0.6], fill=flowers)
            d.ellipse([fx - r * 0.35, fy - r * 0.35, fx + r * 0.35, fy + r * 0.35], fill="#ffd27a")


def headphones(img, cx, cy, rx, color="#2a2933", accent="#3fc1b0"):
    """ヘッドホン（推測）: 頭の球の上を通るバンドと、耳の位置のカップ。カップは頭の輪郭から少し外へ出す。"""
    d = ImageDraw.Draw(img)
    c = ramp(color, shadows=1, lights=1)
    d.arc([cx - rx * 1.12, cy - rx * 1.25, cx + rx * 1.12, cy + rx * 0.95], 185, 355, fill=c[1], width=max(2, int(rx * 0.12)))
    for sx in (-1, 1):
        ex = cx + sx * rx * 1.08
        d.rounded_rectangle([ex - rx * 0.16, cy - rx * 0.05, ex + rx * 0.16, cy + rx * 0.45], radius=rx * 0.1, fill=c[1], outline=c[2])
        d.line([(ex, cy + rx * 0.05), (ex, cy + rx * 0.35)], fill=accent, width=max(1, int(rx * 0.05)))


def halo(img, cx, y, rx, color="#ffe9a8"):
    """光輪（推測）: 頭頂の上に浮く楕円の輪。下に頭が透けて見える細い輪にする。"""
    d = ImageDraw.Draw(img)
    c = ramp(color, shadows=1, lights=1)
    d.ellipse([cx - rx * 0.62, y - rx * 0.16, cx + rx * 0.62, y + rx * 0.16], outline=c[1], width=max(2, int(rx * 0.07)))
    d.arc([cx - rx * 0.62, y - rx * 0.16, cx + rx * 0.62, y + rx * 0.16], 200, 300, fill=c[0], width=max(1, int(rx * 0.03)))


def choker(img, cx, y, w, color="#1c1b24", charm=None):
    """チョーカー（推測）: 首の円柱に沿う細い帯（下に凸の弧）と、正面の小さな飾り。"""
    d = ImageDraw.Draw(img)
    d.arc([cx - w / 2, y - w * 0.12, cx + w / 2, y + w * 0.12], 0, 180, fill=color, width=max(2, int(w * 0.09)))
    if charm:
        r = w * 0.07
        d.polygon([(cx, y + w * 0.1), (cx + r, y + w * 0.1 + r * 1.4), (cx, y + w * 0.1 + r * 2.6), (cx - r, y + w * 0.1 + r * 1.4)], fill=charm)


def earring(img, x, y, size, color="#3fc1b0"):
    """耳飾り（推測）: 耳たぶから下がる雫。"""
    d = ImageDraw.Draw(img)
    c = ramp(color, shadows=1, lights=1)
    d.line([(x, y), (x, y + size * 0.4)], fill="#c9c7d6", width=max(1, int(size * 0.08)))
    d.ellipse([x - size * 0.22, y + size * 0.4, x + size * 0.22, y + size * 0.95], fill=c[1])
    d.ellipse([x - size * 0.1, y + size * 0.5, x, y + size * 0.62], fill=c[0])
