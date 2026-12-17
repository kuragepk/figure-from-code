# SPDX-License-Identifier: Apache-2.0
"""骨格: 関節の角度（度）から 3D の関節の位置を出す（順運動学）。

座標: y が上、床が y = 0、キャラの正面が +z、単位は頭の高さ = 1。キャラの右手は画面の左（x < 0）。
長さは proportion.body_lengths（頭身・体型）から。ポーズは角度の dict（POSES に型がある）。
可動域（ROM）を超えた角度は丸めて、何を丸めたかを warnings に残す（無理な関節を描かないため）。

角度の向き（すべて度）:
  pelvis_yaw/pitch/roll  骨盤の向き（yaw + で画面の右を向く、pitch + で前へ倒す）
  spine_twist/bend/side  胸郭の、骨盤に対するねじれ・前屈・横の傾き
  neck_yaw/pitch/roll    頭の、胸郭に対する向き
  {r,l}_shoulder_flex/abd/rot  腕を前へ上げる・横へ上げる・ひねる
  {r,l}_elbow            肘の曲げ（0 = 伸ばす）
  {r,l}_wrist            手首の曲げ（+ で手のひら側）
  {r,l}_hip_flex/abd/rot 脚を前へ上げる・横へ開く・ひねる
  {r,l}_knee             膝の曲げ（0 = 伸ばす）
  {r,l}_ankle            足首（+ でつま先を上げる）
"""
import math
import numpy as np

from .proportion import body_lengths

# 可動域（度）。WikEM の表（Luttgens & Hamilton 1997）を元にした。
# 股関節の曲げは出典で 100〜128 と差があり、日本の参考可動域の 125を上限にした。
# 足首は WikEM（底屈 20・背屈 30）と AAOS 系（底屈 50・背屈 20）で食い違うので、両方を含む範囲にした。
# ねじれの上限: 胸腰椎の回旋 30、頸椎の回旋 80。振り返りは胸を回しすぎず骨盤と首で分ける。
ROM = {
    "spine_twist": (-30, 30), "spine_bend": (-25, 50), "spine_side": (-25, 25),
    "neck_yaw": (-80, 80), "neck_pitch": (-75, 60), "neck_roll": (-45, 45),
    "shoulder_flex": (-50, 180), "shoulder_abd": (-50, 180), "shoulder_rot": (-90, 90),
    "elbow": (0, 145), "wrist": (-60, 60),
    "hip_flex": (-30, 125), "hip_abd": (-20, 40), "hip_rot": (-40, 50),
    "knee": (0, 150), "ankle": (-50, 30),
}


def Rx(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


DOWN = np.array([0.0, -1.0, 0.0])


class Figure:
    """骨格 1 体。joints は名前 → 3D 座標、bones は (始点, 終点, 半径の比) の列。"""

    def __init__(self, heads=6.5, build="neutral", pose=None, ground="feet", seat=None):
        self.L = body_lengths(heads, build)
        self.pose = dict(pose or {})
        self.warnings = []
        self._solve()
        self._ground(ground, seat)

    def a(self, key, side=None):
        """角度を取り出し、可動域で丸める。"""
        name = f"{side}_{key}" if side else key
        v = float(self.pose.get(name, 0.0))
        lo, hi = ROM.get(key, (-360, 360))
        if v < lo or v > hi:
            self.warnings.append(f"{name}={v:g} は可動域 {lo}〜{hi} の外。丸めた")
            v = min(max(v, lo), hi)
        return v

    def _solve(self):
        L, p = self.L, self.pose
        J = {}
        Rp = Ry(p.get("pelvis_yaw", 0)) @ Rx(p.get("pelvis_pitch", 0)) @ Rz(p.get("pelvis_roll", 0))
        hip_c = np.array([0.0, L["heads"] - (L["marks"]["crotch"] - 0.12 * min(1.0, L["heads"] / 6.0)), 0.0])
        Rc = Rp @ Ry(self.a("spine_twist")) @ Rx(self.a("spine_bend")) @ Rz(self.a("spine_side"))
        sh_c = hip_c + Rc @ np.array([0, L["spine"], 0])
        chin = sh_c + Rc @ np.array([0, L["marks"]["shoulder"] - 1.0, 0.04])
        Rh = Rc @ Ry(self.a("neck_yaw")) @ Rx(self.a("neck_pitch")) @ Rz(self.a("neck_roll"))
        J.update(hip_c=hip_c, chest=hip_c + Rc @ np.array([0, L["spine"] * 0.62, 0.02]), sh_c=sh_c,
                 chin=chin, head=chin + Rh @ np.array([0, 0.5, 0.03]), top=chin + Rh @ np.array([0, 1.0, 0]),
                 nose=chin + Rh @ np.array([0, 0.28, 0.42]))
        self.R = {"pelvis": Rp, "chest": Rc, "head": Rh}
        for side, sx in (("r", -1), ("l", 1)):
            sh = sh_c + Rc @ np.array([sx * L["shoulder_w"] / 2 * 0.82, -0.06, 0])
            Rs = Rc @ Rz(sx * self.a("shoulder_abd", side)) @ Rx(-self.a("shoulder_flex", side)) @ Ry(sx * self.a("shoulder_rot", side))
            el = sh + Rs @ DOWN * L["upper_arm"]
            Re = Rs @ Rx(-self.a("elbow", side))
            wr = el + Re @ DOWN * L["forearm"]
            Rw = Re @ Rx(-self.a("wrist", side))
            hd = wr + Rw @ DOWN * L["hand"]
            hp = hip_c + Rp @ np.array([sx * L["hip_w"] / 2 * 0.55, 0, 0])
            Rt = Rp @ Rz(sx * self.a("hip_abd", side)) @ Rx(-self.a("hip_flex", side)) @ Ry(sx * self.a("hip_rot", side))
            kn = hp + Rt @ DOWN * L["thigh"]
            Rk = Rt @ Rx(self.a("knee", side))
            an = kn + Rk @ DOWN * L["shin"]
            Rf = Rk @ Rx(-90 + self.a("ankle", side))
            toe = an + Rf @ DOWN * L["foot"] * 0.75 + Rk @ DOWN * 0.08
            J.update({f"{side}_shoulder": sh, f"{side}_elbow": el, f"{side}_wrist": wr, f"{side}_hand": hd,
                      f"{side}_hip": hp, f"{side}_knee": kn, f"{side}_ankle": an, f"{side}_toe": toe})
            self.R[f"{side}_hand"] = Rw
        self.J = J

    def _ground(self, ground, seat):
        """足（または座面に骨盤）が接するように全体を上下に動かす。"""
        if ground == "feet":
            low = min(self.J[k][1] for k in ("r_ankle", "l_ankle", "r_toe", "l_toe")) - 0.06
            dy = -low
        elif ground == "pelvis":
            dy = (seat if seat is not None else 0.0) + 0.12 - self.J["hip_c"][1]
        else:
            dy = 0.0
        for k in self.J:
            self.J[k] = self.J[k] + np.array([0, dy, 0])

    def bones(self):
        """描く順の骨: (始点, 終点, 始点の半径, 終点の半径)。半径は頭の高さが単位。"""
        L = self.L
        r = L["limb_r"]
        out = [("hip_c", "chest", L["hip_w"] * 0.36, L["shoulder_w"] * 0.30),
               ("chest", "sh_c", L["shoulder_w"] * 0.30, L["shoulder_w"] * 0.22),
               ("sh_c", "chin", r * 0.55, r * 0.5)]
        for s in ("r", "l"):
            out += [(f"{s}_hip", f"{s}_knee", r * 1.35, r * 0.95), (f"{s}_knee", f"{s}_ankle", r * 0.95, r * 0.55),
                    (f"{s}_ankle", f"{s}_toe", r * 0.55, r * 0.45),
                    (f"{s}_shoulder", f"{s}_elbow", r * 0.85, r * 0.65), (f"{s}_elbow", f"{s}_wrist", r * 0.65, r * 0.45),
                    (f"{s}_wrist", f"{s}_hand", r * 0.5, r * 0.4)]
        return out

    def coco17(self):
        """COCO 形式の 17 点（鼻・目・耳・肩・肘・手首・腰・膝・足首）。姿勢推定と比べる・ControlNet に渡す用。"""
        J, Rh = self.J, self.R["head"]
        h = J["head"]
        pts = [J["nose"], h + Rh @ np.array([0.17, 0.04, 0.4]), h + Rh @ np.array([-0.17, 0.04, 0.4]),
               h + Rh @ np.array([0.42, -0.05, 0.0]), h + Rh @ np.array([-0.42, -0.05, 0.0])]
        for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            pts += [J[f"l_{k}"], J[f"r_{k}"]]
        return np.array(pts)


# ポーズの型（角度の dict）。値は初期値。絵を見て直す。
POSES = {
    # 片足重心: 支える脚（右）の側の腰が上がり肩が下がる
    "contrapposto": dict(pelvis_roll=6, spine_side=-9, neck_roll=4, neck_yaw=-8,
                         r_shoulder_abd=8, l_shoulder_abd=12, r_elbow=12, l_elbow=25, l_shoulder_flex=8,
                         l_hip_abd=6, l_knee=14, l_hip_flex=6, r_hip_abd=2),
    "walk": dict(spine_twist=-8, pelvis_yaw=6, r_hip_flex=24, l_hip_flex=-14, l_knee=18, r_knee=4,
                 l_shoulder_flex=20, r_shoulder_flex=-18, r_elbow=20, l_elbow=25, spine_bend=4),
    "run": dict(spine_bend=18, spine_twist=-14, pelvis_yaw=10, r_hip_flex=62, r_knee=85, l_hip_flex=-22, l_knee=55,
                l_shoulder_flex=55, l_elbow=95, r_shoulder_flex=-40, r_elbow=85, neck_pitch=-10),
    "jump": dict(spine_bend=-8, r_hip_flex=70, r_knee=95, l_hip_flex=20, l_knee=60, r_shoulder_flex=150,
                 l_shoulder_flex=120, l_shoulder_abd=30, r_elbow=20, l_elbow=30, neck_pitch=-12),
    "sit_chair": dict(r_hip_flex=88, l_hip_flex=84, r_knee=86, l_knee=92, l_hip_abd=4, spine_bend=6,
                      r_shoulder_flex=28, l_shoulder_flex=24, r_elbow=55, l_elbow=60, neck_pitch=4),
    "sit_cross_legs": dict(r_hip_flex=95, l_hip_flex=80, r_hip_abd=-14, r_knee=75, l_knee=88, pelvis_roll=-5,
                           spine_side=6, r_shoulder_flex=30, l_shoulder_flex=20, r_elbow=70, l_elbow=50),
    "crouch": dict(r_hip_flex=118, l_hip_flex=112, r_knee=135, l_knee=130, r_hip_abd=12, l_hip_abd=12,
                   spine_bend=30, neck_pitch=-25, r_shoulder_flex=50, l_shoulder_flex=45, r_elbow=40, l_elbow=50,
                   r_ankle=18, l_ankle=18),
    "look_back": dict(pelvis_yaw=165, spine_twist=-30, neck_yaw=-70, neck_pitch=-4, r_shoulder_abd=10,
                      l_shoulder_abd=6, l_elbow=15, r_knee=8, l_knee=16),
    "wave": dict(pelvis_roll=4, spine_side=-5, r_shoulder_abd=95, r_elbow=110, r_shoulder_flex=20,
                 l_shoulder_abd=8, l_elbow=20, neck_roll=6, l_knee=10),
    "hand_to_hair": dict(neck_roll=8, neck_yaw=10, l_shoulder_abd=100, l_shoulder_flex=40, l_elbow=135,
                         l_shoulder_rot=20, r_shoulder_abd=6, r_elbow=20, pelvis_roll=5, spine_side=-6, r_knee=12),
    "arms_crossed": dict(r_shoulder_flex=40, l_shoulder_flex=42, r_shoulder_abd=-20, l_shoulder_abd=-22,
                         r_elbow=118, l_elbow=112, r_shoulder_rot=-40, l_shoulder_rot=-38, pelvis_roll=4, l_knee=10),
    "reach": dict(spine_twist=20, spine_bend=10, r_shoulder_flex=95, r_elbow=8, l_shoulder_flex=-10,
                  l_shoulder_abd=20, r_hip_flex=10, l_hip_flex=-12, l_knee=20, neck_pitch=-5),
}


# 手を届かせる目標（頭の座標系で）。髪に触れる・頬・口元・胸・腰・反対の肘
HAND_TARGETS = {
    "hair": ("head", (0.47, 0.18, 0.05)), "cheek": ("head", (0.33, -0.25, 0.38)),
    "mouth": ("head", (0.05, -0.32, 0.55)), "chest": ("chest", (0.0, 0.1, 0.42)),
    "waist": ("hip_c", (0.62, 0.25, 0.1)), "other_elbow": ("chest", (-0.75, -0.2, 0.45)),
}


def reach(heads, build, pose, side, target, iters=6, ground="feet"):
    """手（side の手首）を target に届かせる角度を探す（可動域の中の座標降下）。
    target は 3D の座標か HAND_TARGETS の名前。名前のときは手の側に合わせて左右を反転する。
    返り値は (新しいポーズ, 残った距離)。"""
    keys = [f"{side}_shoulder_flex", f"{side}_shoulder_abd", f"{side}_shoulder_rot", f"{side}_elbow"]
    pose = dict(pose)
    sx = -1 if side == "r" else 1

    def goal(f):
        if isinstance(target, str):
            frame, off = HAND_TARGETS[target]
            o = np.array(off) * np.array([sx, 1, 1])
            R = f.R["head"] if frame == "head" else f.R["chest"] if frame == "chest" else f.R["pelvis"]
            return f.J[frame] + R @ o
        return np.asarray(target, float)

    def cost(p):
        f = Figure(heads, build, p, ground=None)
        return float(np.linalg.norm(f.J[f"{side}_wrist"] - goal(f)))

    best = cost(pose)
    for step in (40, 20, 10, 5, 2, 1)[:iters]:
        improved = True
        while improved:
            improved = False
            for k in keys:
                lo, hi = ROM[k.split("_", 1)[1]]
                for d in (step, -step):
                    q = dict(pose); q[k] = min(max(q.get(k, 0.0) + d, lo), hi)
                    c = cost(q)
                    if c < best - 1e-4:
                        pose, best, improved = q, c, True
    return pose, best


def blend(a, b, t):
    """2 つのポーズの間（予備動作から頂点までの途中など）。"""
    keys = set(a) | set(b)
    return {k: (1 - t) * a.get(k, 0.0) + t * b.get(k, 0.0) for k in keys}
