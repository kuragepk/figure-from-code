# SPDX-License-Identifier: Apache-2.0
"""立体から陰影を作るドット絵の描画。
体・服・髪を距離関数（SDF）の立体で組み、画素ごとに光線を飛ばし（レイマーチ）、当たった面を光で塗る。
陰影は色の段（つや・地・1 影・2 影・線）に量子化する。落ち影（影の光線）・接地の暗さ（AO）・縁の光（リム）・
床からの照り返しを計算する。目と口は顔の表面の模様（頭の座標系で決める）なので、前髪の立体が自然に手前に重なる。
アンチエイリアスはしない（画素の中心だけを見る）。線は色トレス（各素材の最暗色）。"""
import math
import numpy as np

# ------------------------------------------------------------------ 回転と骨格
def rot(yaw=0.0, pitch=0.0, roll=0.0):
    y, p, r = map(math.radians, (yaw, pitch, roll))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-9)


def sph(az, el):
    """方向ベクトル: az=左右（度、+ が体の左＝画面右）、el=上下（度、-90 が真下）。体の正面は +z。"""
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])


# ------------------------------------------------------------------ 立体（距離関数）
class Prim:
    def __init__(self, kind, mat, **k):
        self.kind, self.mat, self.k = kind, mat, k


def sd(prim, p):
    k = prim.k
    if prim.kind == 'sphere':
        return np.linalg.norm(p - k['c'], axis=1) - k['r']
    if prim.kind == 'ellipsoid':
        q = (p - k['c']) @ k.get('R', np.eye(3))
        r = np.asarray(k['r'], float)
        k0 = np.linalg.norm(q / r, axis=1)
        k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1.0) / (k1 + 1e-9)
    if prim.kind == 'cone':          # 丸い円錐（両端の半径が違うカプセル）
        # 半径が直線的に変わる球を軸に並べた包絡。いちばん近い球の位置 u（0〜1）は、軸から傾き tan だけ戻した所
        a, r1, rr = k['a'], k['r1'], k['r1'] - k['r2']
        axis = k['b'] - a
        L = float(np.linalg.norm(axis)) + 1e-9
        pa = p - a
        along = pa @ axis / L
        away = np.linalg.norm(pa - np.outer(along, axis / L), axis=1)
        if abs(rr) >= L:             # 片方の球がもう片方を含む
            u = np.full(len(p), 0.0 if rr > 0 else 1.0)
        else:
            u = np.clip((along - away * rr / math.sqrt(L * L - rr * rr)) / L, 0.0, 1.0)
        return np.hypot(away, along - u * L) - (r1 - rr * u)
    if prim.kind == 'box':
        q = np.abs((p - k['c']) @ k.get('R', np.eye(3))) - np.asarray(k['h'], float)
        out = np.linalg.norm(np.maximum(q, 0), axis=1)
        inn = np.minimum(np.max(q, axis=1), 0)
        return out + inn - k.get('round', 0.0)
    raise ValueError(prim.kind)


def scene_sd(prims, p):
    D = np.stack([sd(pr, p) for pr in prims])
    i = np.argmin(D, axis=0)
    return D[i, np.arange(p.shape[0])], i


# ------------------------------------------------------------------ 描画
class Cam:
    def __init__(self, target, dist=14.0, yaw=0.0, pitch=0.0, roll=0.0, fov=26.0):
        self.R = rot(yaw, pitch, roll)
        self.target = np.asarray(target, float)
        self.pos = self.target + self.R @ np.array([0, 0, dist])
        self.fov = fov


def render(prims, mats, cam, W, H, light=(-0.55, 0.75, 0.45), rim=(0.7, 0.3, -0.6), floor_y=None, decals=None, max_steps=110):
    L = unit(light)
    LR = unit(rim)
    f = 1.0 / math.tan(math.radians(cam.fov) / 2)
    xs = (np.arange(W) + .5 - W / 2) / (H / 2)
    ys = -(np.arange(H) + .5 - H / 2) / (H / 2)
    X, Y = np.meshgrid(xs, ys)
    dirs = np.stack([X.ravel(), Y.ravel(), -np.full(X.size, f)], axis=1)
    dirs = dirs @ cam.R.T
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    N = dirs.shape[0]
    t = np.full(N, 1.0)
    hit = np.zeros(N, bool)
    alive = np.ones(N, bool)
    matid = np.full(N, -1)
    for _ in range(max_steps):
        idx = np.nonzero(alive)[0]
        if idx.size == 0:
            break
        p = cam.pos + dirs[idx] * t[idx, None]
        d, mi = scene_sd(prims, p)
        done = d < 0.002 * t[idx]
        hit[idx[done]] = True
        matid[idx[done]] = mi[done]
        t[idx] += np.where(done, 0, d * 0.9)
        far = t[idx] > 60
        alive[idx[done | far]] = False
    out = np.zeros((N, 4), np.uint8)
    depth = np.full(N, np.inf)
    mname = np.array([''] * N, dtype=object)
    hidx = np.nonzero(hit)[0]
    if hidx.size:
        p = cam.pos + dirs[hidx] * t[hidx, None]
        e = 0.004
        n = np.zeros_like(p)
        for ax in range(3):
            dv = np.zeros(3)
            dv[ax] = e
            n[:, ax] = scene_sd(prims, p + dv)[0] - scene_sd(prims, p - dv)[0]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        V = -dirs[hidx]
        lam = n @ L
        # 落ち影（影の光線）
        sh = np.zeros(hidx.size, bool)
        ps = p + n * 0.02
        ts = np.full(hidx.size, 0.03)
        live = lam > -0.05
        for _ in range(60):
            ii = np.nonzero(live)[0]
            if ii.size == 0:
                break
            q = ps[ii] + L * ts[ii, None]
            dd, _ = scene_sd(prims, q)
            blk = dd < 0.003
            sh[ii[blk]] = True
            ts[ii] += np.maximum(dd, 0.02)
            live[ii[blk | (ts[ii] > 12)]] = False
        # 接地の暗さ（AO）
        ao = np.zeros(hidx.size)
        for h in (0.06, 0.14, 0.26):
            dd, _ = scene_sd(prims, p + n * h)
            ao += np.maximum(h - dd, 0) / h
        ao /= 3
        mats_list = [mats[pr.mat] for pr in prims]
        mnames = [pr.mat for pr in prims]
        for j, gi in enumerate(hidx):
            pass
        mi = matid[hidx]
        for k in np.unique(mi):
            sel = mi == k
            m = mats_list[k]
            ramp = m['ramp']
            lit = lam[sel].copy()
            if m.get('jitter'):      # 等高線が輪郭と平行に並ぶのを、物の上に固定した揺れで崩す
                q = p[sel] * m.get('jfreq', 7.0)
                lit = lit + m['jitter'] * (np.sin(q[:, 0] * 1.3 + q[:, 1] * 0.7) * np.sin(q[:, 1] * 1.1 - q[:, 2] * 0.9 + 1.7))
            lit[sh[sel]] = np.minimum(lit[sh[sel]], -0.2)
            band = np.full(sel.sum(), 1)                       # 1=地
            band[lit < m.get('t1', 0.18)] = 2                 # 1 影
            band[(lit < m.get('t2', -0.3)) | (ao[sel] > m.get('ao', 0.4)) | (sh[sel] & (lam[sel] > 0.25))] = 3   # 2 影・接地・はっきりした落ち影
            # 床からの照り返し: 影で下向きの面は 1 段明るく
            bounce = (band == 3) & (n[sel][:, 1] < -0.35) & (ao[sel] < 0.6)
            band[bounce] = 2
            if m.get('spec'):
                H_ = unit(L + V[sel].mean(axis=0))
                sp = n[sel] @ H_
                band[(sp > m['spec']) & (band == 1)] = 0     # つや（髪の天使の輪）
                if m.get('broad_top'):
                    band[(lam[sel] > 0.82) & (band == 1) & ~sh[sel]] = 0
            elif m.get('top'):
                band[(lit > m['top']) & (band == 1)] = 0
            cols = np.array([hexrgb(c) for c in ramp[:4]])
            half = ((cols[1] + cols[2]) // 2)
            cols = np.vstack([cols, half])                     # 4 = ハーフトーン（地と 1 影の間）
            ht = (band == 1) & (lit < m.get('t1', 0.18) + m.get('ht', 0.3))
            band[ht] = 4
            rgb = cols[band]
            # 縁の光（リム）
            if m.get('rim'):
                rimv = (1 - np.maximum(np.einsum('ij,ij->i', n[sel], V[sel]), 0))
                rr = (rimv > 0.72) & (n[sel] @ LR > 0.15)
                rgb[rr] = hexrgb(m['rim'])
            out[gi_of(hidx, sel), :3] = rgb
            out[gi_of(hidx, sel), 3] = 255
        depth[hidx] = t[hidx]
        for k in range(len(prims)):
            pass
        mname[hidx] = [mnames[k] for k in mi]
        # 顔の模様（目・口・頬）
        if decals:
            for dfn in decals:
                dfn(out, hidx, p, n, mname[hidx])
    return out.reshape(H, W, 4), depth.reshape(H, W), mname.reshape(H, W)


def gi_of(hidx, sel):
    return hidx[sel]


def hexrgb(h):
    h = h.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def outline(img, depth, mname, mats, thresh=0.25):
    """線: 物の外周（奥が空・深さが大きく跳ぶ所）と素材の境目に、手前の素材の線の色（色トレス）。"""
    Hh, Ww = depth.shape
    out = img.copy()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nd = np.roll(np.roll(depth, dy, 0), dx, 1)
        nm = np.roll(np.roll(mname, dy, 0), dx, 1)
        me = np.isfinite(depth)
        edge = me & ((~np.isfinite(nd)) | (nd - depth > thresh) | ((nm != mname) & (nd > depth - 0.02)))
        ys, xs = np.nonzero(edge)
        for y, x in zip(ys, xs):
            m = mats.get(mname[y, x])
            if m is None:
                continue
            if mats[mname[y, x]].get('noline'):
                continue
            out[y, x, :3] = hexrgb(m['ramp'][4])
            out[y, x, 3] = 255
    return out
