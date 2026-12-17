# SPDX-License-Identifier: Apache-2.0
"""簡易のマネキン: 骨格とカメラから、立体の確かめ用の絵を数秒で描く。

骨ごとに両端の半径が違うカプセルを、奥行き（z バッファ）つきで塗り、3 段の陰影（光・中間・影）をつける。
手足には断面線（ラップライン）、頭には中心線と目の線（Loomis の十字）を引いて、向きと立体を見えるようにする。
床の格子と接地の影も描く。仕上げの絵ではなく、ポーズとカメラを決めるための下絵。
"""
import math
import numpy as np
from PIL import Image, ImageDraw

from .camera import Camera

LIGHT = np.array([-0.5, 0.8, 0.55])      # 左上の前から
TONES = {"body": ("#e9e4dc", "#b9b2a8", "#7d766e"), "torso": ("#dfe6ee", "#a9b4c2", "#6c788a"),
         "head": ("#f1e3d6", "#c9b1a0", "#8e7564")}
GROUP = lambda a: "torso" if a in ("hip_c", "chest", "sh_c") else "body"


def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)


class Canvas:
    def __init__(self, W, H, bg="#20232a"):
        self.W, self.H = W, H
        self.rgb = np.zeros((H, W, 3), np.uint8); self.rgb[:] = _hex(bg)
        self.z = np.full((H, W), np.inf)

    def capsule(self, cam, A, B, ra, rb, tones, Lc):
        W, H = self.W, self.H
        pa, pb = cam.project([A, B], W, H)
        sa, sb = cam.scale_at(pa[2], H), cam.scale_at(pb[2], H)
        Ra, Rb = ra * sa, rb * sb
        x0 = int(max(0, min(pa[0] - Ra, pb[0] - Rb) - 1)); x1 = int(min(W, max(pa[0] + Ra, pb[0] + Rb) + 2))
        y0 = int(max(0, min(pa[1] - Ra, pb[1] - Rb) - 1)); y1 = int(min(H, max(pa[1] + Ra, pb[1] + Rb) + 2))
        if x1 <= x0 or y1 <= y0:
            return
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(float) + 0.5
        d = pb[:2] - pa[:2]
        l2 = float(d @ d) + 1e-9
        t = np.clip(((xs - pa[0]) * d[0] + (ys - pa[1]) * d[1]) / l2, 0, 1)
        cx, cy = pa[0] + t * d[0], pa[1] + t * d[1]
        R = Ra + (Rb - Ra) * t
        dx, dy = xs - cx, ys - cy
        dist = np.hypot(dx, dy)
        inside = dist < R
        if not inside.any():
            return
        nx, ny = dx / np.maximum(R, 1e-6), dy / np.maximum(R, 1e-6)
        nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
        sc = sa + (sb - sa) * t
        z = (pa[2] + t * (pb[2] - pa[2])) - nz * R / np.maximum(sc, 1e-6)
        ndl = nx * Lc[0] - ny * Lc[1] + nz * Lc[2]
        zb = self.z[y0:y1, x0:x1]
        win = inside & (z < zb)
        col = np.where(ndl[..., None] > 0.45, _hex(tones[0]), np.where(ndl[..., None] > 0.05, _hex(tones[1]), _hex(tones[2])))
        sub = self.rgb[y0:y1, x0:x1]
        sub[win] = col[win]
        zb[win] = z[win]

    def visible(self, cam, P, eps=0.02):
        """3D 点が z バッファで隠れていないか（線を前面だけに引くため）。"""
        p = cam.project(P, self.W, self.H)
        out = []
        for x, y, z in p:
            xi, yi = int(x), int(y)
            ok = 0 <= xi < self.W and 0 <= yi < self.H and z <= self.z[yi, xi] + eps * 6
            out.append((x, y, ok))
        return out


def _ring(center, axis, radius, n=28):
    a = axis / (np.linalg.norm(axis) + 1e-9)
    u = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0, 0])
    u /= np.linalg.norm(u); v = np.cross(a, u)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return center + radius * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))


def _polyline(draw, pts, fill, width=1):
    seg = []
    for x, y, ok in pts + pts[:1]:
        if ok:
            seg.append((x, y))
        else:
            if len(seg) > 1:
                draw.line(seg, fill=fill, width=width)
            seg = []
    if len(seg) > 1:
        draw.line(seg, fill=fill, width=width)


def fit(cam, P, W, H, margin=0.06, tries=14, pitch=None):
    """投影した点が全部カメラの前にあり枠に収まるまで、距離だけを広げる（狙う点と向きの型は変えない）。"""
    pitch = cam.pitch if pitch is None else pitch
    for _ in range(tries):
        q = cam.project(P, W, H)
        ok = (q[:, 2] > 0.2).all()
        if ok:
            x0, y0 = q[:, :2].min(0)
            x1, y1 = q[:, :2].max(0)
            if x0 >= W * margin and x1 <= W * (1 - margin) and y0 >= H * margin and y1 <= H * (1 - margin):
                return cam
        cam = Camera(cam.target, cam.focal, cam.yaw, pitch, cam.roll, dist=cam.dist * 1.15)
    return cam


def render(fig, cam=None, W=480, H=640, angle="three_quarter", wrap=True, floor=True, bg="#20232a"):
    """骨格 fig（rig.Figure）をマネキンで描く。返り値は PIL の画像。"""
    if cam is None:                             # 関節の外接の箱から枠を決める（座り・しゃがみで切れない）
        P = np.array(list(fig.J.values()))
        lo, hi = P.min(0) - 0.5, P.max(0) + 0.5
        lo[1] = min(lo[1], 0.0)
        cen = (lo + hi) / 2
        span = max(hi[1] - lo[1], (hi[0] - lo[0]) * H / W, (hi[2] - lo[2]) * H / W * 0.7)
        f, yaw, pitch, roll, aim = __import__("figkit.camera", fromlist=["ANGLES"]).ANGLES[angle]
        start = Camera((cen[0], cen[1], cen[2]), f, yaw, pitch, roll, frame_h=span * 0.9)
        cam = fit(start, np.vstack([P, fig.J["top"] + [0, 0.1, 0]]), W, H, pitch=pitch)
    cv = Canvas(W, H, bg)
    Lc = cam.R.T @ (LIGHT / np.linalg.norm(LIGHT))
    img = Image.fromarray(cv.rgb)
    if floor:                                   # 床の格子と接地の影
        d = ImageDraw.Draw(img)
        for i in range(-4, 5):
            for a, b in (((i, 0, -4), (i, 0, 4)), ((-4, 0, i), (4, 0, i))):
                p = cam.project([a, b], W, H)
                if (p[:, 2] > 0.1).all():
                    d.line([tuple(p[0, :2]), tuple(p[1, :2])], fill=(52, 56, 66))
        for k in ("r_ankle", "l_ankle", "hip_c"):
            c = fig.J[k].copy(); c[1] = 0.0
            if fig.J[k][1] < 0.6 or k != "hip_c":
                ring = cam.project(_ring(c, np.array([0, 1.0, 0]), 0.35 if k != "hip_c" else 0.6), W, H)
                d.polygon([tuple(q[:2]) for q in ring], fill=(14, 15, 19))
        cv.rgb = np.asarray(img).copy()
    for a, b, ra, rb in fig.bones():
        cv.capsule(cam, fig.J[a], fig.J[b], ra, rb, TONES[GROUP(a)], Lc)
    for a, b, ra, rb in fig.bones():         # 関節の球で継ぎ目を埋める
        cv.capsule(cam, fig.J[b], fig.J[b], rb * 1.02, rb * 1.02, TONES[GROUP(a)], Lc)
    cv.capsule(cam, fig.J["head"], fig.J["head"], 0.5, 0.5, TONES["head"], Lc)
    img = Image.fromarray(cv.rgb)
    d = ImageDraw.Draw(img)
    if wrap:                                    # 断面線: 手足の 1/2 の所に、前の半分だけ
        for a, b, ra, rb in fig.bones():
            A, B = fig.J[a], fig.J[b]
            if np.linalg.norm(B - A) < 0.2:
                continue
            for t in (0.5,):
                ring = list(_ring(A + (B - A) * t, B - A, (ra + (rb - ra) * t) * 1.01))
                _polyline(d, cv.visible(cam, ring), (40, 120, 200))
    Rh, hc = fig.R["head"], fig.J["head"]       # 頭の十字: 中心線（縦）と目の線（横）
    th = np.linspace(-math.pi * 0.5, math.pi * 0.5, 25)
    mid = [hc + Rh @ (0.505 * np.array([0, math.sin(a), math.cos(a)])) for a in th]
    eye = [hc + Rh @ (0.505 * np.array([math.sin(a), -0.05, math.cos(a)])) for a in th]
    for line, col in ((mid, (220, 70, 60)), (eye, (220, 70, 60))):
        vis = cv.visible(cam, line)
        pts = [(x, y) for x, y, ok in vis if ok]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
    return img


def sheet(images, cols=4, labels=None, pad=6, bg=(30, 32, 38)):
    """複数の絵を 1 枚に並べる（見出しは日本語の字形があれば日本語）。"""
    from PIL import ImageFont
    import pathlib
    font = None
    for cand in ("C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/YuGothM.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if pathlib.Path(cand).exists():
            font = ImageFont.truetype(cand, 13); break
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad + 16) + pad), bg)
    d = ImageDraw.Draw(out)
    for i, im in enumerate(images):
        x, y = pad + (i % cols) * (w + pad), pad + (i // cols) * (h + pad + 16)
        out.paste(im, (x, y + 16))
        if labels:
            d.text((x, y), labels[i], fill=(230, 230, 230), font=font)
    return out
