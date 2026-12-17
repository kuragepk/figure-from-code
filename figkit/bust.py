# SPDX-License-Identifier: Apache-2.0
"""胸像を組む: 後ろ髪 → 首と肩 → 顔 → 横髪と前髪 → アクセサリー の順に重ねる。

前髪は目にかかる所を透かせる（through）。through=1 で透かさない（目の上に髪をかぶせる）。
前髪を自然に目にかけるなら bangs="over_eye" と through=0.5〜1。
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .colors import ramp
from .face2d import draw_face, FACE
from .hair2d import draw_hair
from . import accessories as acc


def bust(size=240, style="cool", expression="calm_cool", hair="#dcdbe8", iris="#3fc1b0", skin="#f6e7df",
         cloth="#2a2933", hair_style="bob", bangs="split3", length=1.0, through=0.6, light_side=-1,
         accessories=(), bg="#14161c", seed=7, turn=0.0, detail=1.0):
    """胸像の画像（RGB）を返す。重ねる順: 後ろ髪 → 首と肩 → 顔 → 横髪 → 前髪（目の所だけ透かす） → 小物。size は頭の高さ（px）。accessories は ("bow", 色) などの組の列。"""
    ss = 3
    S = size * ss
    W, H = int(S * 1.7), int(S * 2.1)
    ox, oy = W / 2 - S / 2, S * 0.25
    canvas = Image.new("RGBA", (W, H), bg)
    canvas.alpha_composite(draw_hair(size, "back", hair, light_side, hair_style, bangs, length, seed, ss, (W, H), (ox, oy), detail))
    d = ImageDraw.Draw(canvas)                               # 首と肩（中性的: 肩幅と首を中間に）
    sk = ramp(skin, shadows=2, lights=1, shadow_target=20, hue_step=8)
    cl = ramp(cloth, shadows=2, lights=1)
    cx = W / 2
    d.polygon([(cx - S * 0.13, oy + S * 0.8), (cx + S * 0.13, oy + S * 0.8), (cx + S * 0.15, oy + S * 1.18), (cx - S * 0.15, oy + S * 1.18)], fill=sk[1])
    d.polygon([(cx - S * 0.13, oy + S * 0.9), (cx + S * 0.13, oy + S * 0.86), (cx + S * 0.14, oy + S * 1.0), (cx - S * 0.14, oy + S * 1.02)], fill=sk[2])
    sh = [(cx - S * 0.75, H), (cx - S * 0.62, oy + S * 1.25), (cx - S * 0.18, oy + S * 1.1), (cx, oy + S * 1.3),
          (cx + S * 0.18, oy + S * 1.1), (cx + S * 0.62, oy + S * 1.25), (cx + S * 0.75, H)]
    d.polygon(sh, fill=cl[1])
    d.polygon([(cx - S * 0.18, oy + S * 1.1), (cx, oy + S * 1.3), (cx - S * 0.02, H)], fill=cl[2])   # 襟の影
    face = draw_face(size * ss, style, expression, iris, skin, turn=turn, light_side=light_side, ss=1)
    canvas.alpha_composite(face, (int(ox), int(oy)))
    canvas.alpha_composite(draw_hair(size, "side", hair, light_side, hair_style, bangs, length, seed, ss, (W, H), (ox, oy), detail))
    front = draw_hair(size, "bangs", hair, light_side, hair_style, bangs, length, seed, ss, (W, H), (ox, oy), detail)
    if through < 1:                                          # 目にかかる所の髪を透かす
        f = FACE[style]
        a = np.asarray(front).copy()
        y0, y1 = int(oy + S * (f["eye"] - f["eye_h"] * 0.7)), int(oy + S * (f["eye"] + f["eye_h"] * 0.6))
        fm = np.zeros(a.shape[:2], bool)                     # 顔の形の中だけ透かす
        fa = np.asarray(face.split()[3]) > 0
        fm[int(oy):int(oy) + fa.shape[0], int(ox):int(ox) + fa.shape[1]] = fa
        feather = max(2, int((y1 - y0) * 0.45))             # 帯の上下と顔の縁をぼかす（硬い線を出さない）
        band = np.zeros(fm.shape[0], float)                  # 行ごとの重み
        band[y0:y1] = 1.0
        ramp_ = np.linspace(0, 1, feather)
        band[max(0, y0 - feather):y0] = ramp_[-(y0 - max(0, y0 - feather)):] if y0 > 0 else 0
        band[y1:y1 + feather] = ramp_[::-1][: band[y1:y1 + feather].shape[0]]
        soft = np.asarray(Image.fromarray((fm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(feather / 2))) / 255.0
        k = 1 - (1 - through) * band[:, None] * soft
        a[..., 3] = (a[..., 3] * k).astype(np.uint8)
        front = Image.fromarray(a)
    canvas.alpha_composite(front)
    rx = S * 0.37
    hc = (cx, oy + S * 0.42)
    for name, *args in accessories:
        col = args[0] if args else None
        if name == "bow":
            acc.bow(canvas, cx + rx * 0.75, oy + S * 0.05, S * 0.32, col or "#3fc1b0", angle=18)
        elif name == "window_clip":
            acc.window_clip(canvas, cx - rx * 0.78, oy + S * 0.22, S * 0.13, glass=col or "#8ee6d8")
        elif name == "glasses":
            f = FACE[style]
            ew = f["eye_w"] * S
            acc.glasses(canvas, [(cx - ew, oy + S * f["eye"]), (cx + ew, oy + S * f["eye"])], ew, color=col or "#2a2933")
        elif name == "headband":
            acc.headband(canvas, cx, oy - S * 0.04, rx * 1.05, color=col or "#2a2933", flowers=args[1] if len(args) > 1 else None)
        elif name == "headphones":
            acc.headphones(canvas, hc[0], hc[1], rx * 1.12, accent=col or "#3fc1b0")
        elif name == "halo":
            acc.halo(canvas, cx, oy - S * 0.12, rx, color=col or "#ffe9a8")
        elif name == "choker":
            acc.choker(canvas, cx, oy + S * 0.95, S * 0.3, charm=col)
        elif name == "earring":
            acc.earring(canvas, cx - rx * 1.0, oy + S * 0.62, S * 0.12, color=col or "#3fc1b0")
    return canvas.convert("RGB").resize((W // ss, H // ss), Image.Resampling.LANCZOS)
