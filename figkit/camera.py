# SPDX-License-Identifier: Apache-2.0
"""カメラ: 焦点距離（35mm 判換算の mm）とアングルの型、3D → 画面の投影。

俯瞰は小さく弱く、あおりは強く、目の高さは中立、傾きは不安定、という見え方を型にした。
縦の画角は 35mm 判の縦 24mm から: fov = 2·atan(12 / f)。
sdf3d.Cam へは to_sdf_cam() で渡せる（同じ yaw・pitch・roll・fov の考え方）。
"""
import math
import numpy as np

from .rig import Rx, Ry, Rz

# 型: (焦点距離 mm, yaw, pitch, roll, 目の高さ = 体の何割の高さを狙うか)
#   pitch は + で上から見下ろす（俯瞰）、− で下から見上げる（あおり）
ANGLES = {
    "eye_level": (50, 0, 0, 0, 0.55),
    "portrait": (85, -20, 3, 0, 0.82),         # 胸像向け。望遠で歪みが少ない
    "three_quarter": (50, -35, 5, 0, 0.6),
    "high": (40, -20, 28, 0, 0.5),             # 俯瞰: 小さく弱く、頭が大きく見える
    "low": (35, 15, -20, 0, 0.35),             # あおり: 強く、脚が長く見える
    "extreme_low": (24, 10, -42, 0, 0.12),     # 極端なあおり: 手前の足が大きい
    "top_down": (35, 0, 75, 0, 0.5),           # 真上に近い
    "dutch": (35, -15, 4, 14, 0.55),           # 傾けた画面: 不安定・緊張
    "wide_action": (24, -25, -8, 6, 0.45),     # 広角: 手前の手足を誇張
    "telephoto": (135, -10, 2, 0, 0.6),        # 望遠: 平らで落ち着く
}


class Camera:
    def __init__(self, target=(0, 3, 0), focal=50.0, yaw=0.0, pitch=0.0, roll=0.0, dist=None, frame_h=7.0, min_y=0.15):
        """frame_h: 画面の縦に収めたい高さ（頭の数）。dist を省くと、その高さが収まる距離を焦点距離から出す。"""
        self.focal = focal
        self.fov = 2 * math.degrees(math.atan(12.0 / focal))
        self.R = Ry(yaw) @ Rx(-pitch) @ Rz(roll)
        self.target = np.asarray(target, float)
        if dist is None:
            dist = frame_h / 2 / math.tan(math.radians(self.fov) / 2) * 1.08
        self.dist = dist
        self.pos = self.target + self.R @ np.array([0, 0, dist])
        if self.pos[1] < min_y:                  # 床の下に潜らない: カメラだけ床すれすれへ上げ、狙う点へ向け直す
            self.pos[1] = min_y
            w = self.pos - self.target
            self.dist = float(np.linalg.norm(w))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, w[1] / self.dist))))   # w_y = dist·sin(pitch)
            yaw = math.degrees(math.atan2(w[0], w[2]))
            self.R = Ry(yaw) @ Rx(-pitch) @ Rz(roll)
        self.yaw, self.pitch, self.roll = yaw, pitch, roll

    @classmethod
    def preset(cls, name, fig_height, frame_h=None, center=None):
        f, yaw, pitch, roll, aim = ANGLES[name]
        tgt = center if center is not None else (0, fig_height * aim, 0)
        return cls(tgt, f, yaw, pitch, roll, frame_h=frame_h or fig_height * 1.12)

    def project(self, P, W, H):
        """3D 点（N×3）→ 画面の (x, y, 奥行き)。y は下向き。"""
        P = np.atleast_2d(np.asarray(P, float))
        q = (P - self.pos) @ self.R          # カメラの座標（カメラは −z を見る）
        z = -q[:, 2]
        f = 1.0 / math.tan(math.radians(self.fov) / 2)
        s = H / 2
        x = W / 2 + q[:, 0] / np.maximum(z, 1e-6) * f * s
        y = H / 2 - q[:, 1] / np.maximum(z, 1e-6) * f * s
        return np.stack([x, y, z], axis=1)

    def scale_at(self, z, H):
        """奥行き z での 1 単位の画素数（半径の投影に使う）。"""
        return 1.0 / math.tan(math.radians(self.fov) / 2) * H / 2 / max(z, 1e-6)

    def view_dir(self):
        return self.R @ np.array([0, 0, -1.0])

    def to_sdf_cam(self):
        """sdf3d.Cam を作る（そちらは pitch の符号が逆で、dist と fov をそのまま使う）。"""
        import sys
        import pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from sdf3d import Cam  # type: ignore[import-not-found]
        return Cam(self.target, dist=self.dist, yaw=self.yaw, pitch=-self.pitch, roll=self.roll, fov=self.fov)
