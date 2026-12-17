# SPDX-License-Identifier: Apache-2.0
"""色の部品: OKLab / OKLCH の変換、影色とつやの段（ランプ）、環境光ごとの影色。

  影は暗くしただけにしない（明度を下げ、彩度を少し上げ、色相を隣へずらす）
  1 段の色相のずらしは 5〜20°、暗い側の段ほど大きくする。暗部は青・紫へ、明部は黄へ寄せる
  環境光で影色が変わる（昼は青、夕方は赤紫、室内の電球色は寒色寄り）
OKLab の式は Björn Ottosson（https://bottosson.github.io/posts/oklab/）。
"""
import math

# ------------------------------------------------------------------ 変換
def hex2rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb2hex(c):
    return '#%02x%02x%02x' % tuple(max(0, min(255, round(v))) for v in c)


def _lin(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    c = 12.92 * c if c <= 0.0031308 else 1.055 * max(c, 0) ** (1 / 2.4) - 0.055
    return 255 * c


def rgb2oklab(rgb):
    r, g, b = (_lin(v) for v in rgb)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (math.copysign(abs(v) ** (1 / 3), v) for v in (l, m, s))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def oklab2rgb(lab):
    L, a, b = lab
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return tuple(_gam(v) for v in (r, g, bb))


def to_lch(hexc):
    L, a, b = rgb2oklab(hex2rgb(hexc))
    return L, math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360


def from_lch(L, C, h):
    """色域の外なら彩度を少しずつ下げて収める。"""
    for _ in range(40):
        a, b = C * math.cos(math.radians(h)), C * math.sin(math.radians(h))
        rgb = oklab2rgb((L, a, b))
        if all(-0.5 <= v <= 255.5 for v in rgb):
            return rgb2hex(rgb)
        C *= 0.92
    return rgb2hex(oklab2rgb((L, 0, 0)))


# ------------------------------------------------------------------ 段（ランプ）
COOL, WARM = 265.0, 85.0       # OKLCH の色相で、影が向かう青紫と、光が向かう黄


def _toward(h, target, deg):
    d = (target - h + 540) % 360 - 180
    return (h + max(-abs(deg), min(abs(deg), d))) % 360


def ramp(base, shadows=2, lights=1, hue_step=14.0, light_step=0.13, chroma_up=0.012,
         shadow_target=COOL, light_target=WARM, dark_boost=1.35):
    """base から明るい順の段を返す: [つや…, 地, 1 影, 2 影…]。
    hue_step は 1 段の色相のずらし（度）。暗い側は dark_boost 倍ずつ大きくする。
    彩度は影で少し上げ、つやで下げる。白や灰（彩度 0.02 未満）は色相を shadow_target から取る。"""
    L, C, h = to_lch(base)
    if C < 0.02:
        h = shadow_target
    if L > 0.96:                 # ほぼ白の地には、それより明るいつやを作れない
        lights = 0
    dstep = light_step * min(1.0, max(0.35, L / 0.6))   # 暗い地は下げ幅を小さく（黒がつぶれない）
    out = []
    for i in range(lights, 0, -1):
        out.append(from_lch(min(0.99, L + light_step * i), max(0.0, C - 0.02 * i),
                            _toward(h, light_target, hue_step * i * 0.7)))
    out.append(base)
    step = hue_step
    hh, LL, CC = h, L, C
    for i in range(shadows):
        hh = _toward(hh, shadow_target, step)
        LL = max(0.08, LL - dstep * (1.0 + 0.15 * i))
        CC = CC + chroma_up if C >= 0.02 else CC + chroma_up * 1.5
        out.append(from_lch(LL, CC, hh))
        step *= dark_boost
    return out


# 環境光の型。影の色相の向き先・影への色の混ぜ（OKLab の a, b）・強さ
AMBIENT = {
    'day':      dict(target=262, tint=(-0.010, -0.030), note='晴れの昼: 空の青が影に入る'),
    'overcast': dict(target=None, tint=(0.0, 0.0), note='曇り: 影に色が付きにくい'),
    'sunset':   dict(target=330, tint=(0.030, -0.012), note='夕方: 影は赤紫、空の色に近づく'),
    'indoor':   dict(target=255, tint=(-0.008, -0.020), note='電球色の室内: 影は寒色寄り'),
    'night':    dict(target=200, tint=(-0.020, -0.018), note='夜: 影を黒にせず青緑か暗い茶緑'),
    'neon':     dict(target=300, tint=(0.025, -0.035), note='ネオン: 色の付いた光。影は光の補色寄り'),
}


def shade(base, ambient='day', depth=1, step=0.13):
    """1 色の影を環境光の型で作る。depth=1 で 1 影、2 で 2 影。"""
    L, C, h = to_lch(base)
    amb = AMBIENT[ambient]
    tgt = amb['target'] if amb['target'] is not None else h
    if C < 0.02 and amb['target'] is not None:
        h = tgt
    h2 = _toward(h, tgt, 14 * depth * (1.3 if depth > 1 else 1))
    a = (C + 0.01 * depth) * math.cos(math.radians(h2)) + amb['tint'][0] * depth
    b = (C + 0.01 * depth) * math.sin(math.radians(h2)) + amb['tint'][1] * depth
    return rgb2hex(oklab2rgb((max(0.05, L - step * depth), a, b)))


# 光の色（Tanner Helland の近似式で計算した値）
LIGHT = {'candle': '#ff8100', 'bulb': '#ff9b3d', 'warm_room': '#ffb87b', 'day': '#ffeede',
         'overcast': '#fffefa', 'shade': '#e6ebff', 'sky': '#cadaff'}


def hue_steps(hexes):
    """段の色相差（OKLCH の度）を返す。パレットの検算用。"""
    hs = [to_lch(x)[2] for x in hexes]
    return [round((b - a + 540) % 360 - 180, 1) for a, b in zip(hs, hs[1:])]
