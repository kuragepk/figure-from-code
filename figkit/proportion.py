# SPDX-License-Identifier: Apache-2.0
"""頭身と体型の表。単位は「頭の高さ = 1」。

CANON は頭頂から各目印までの位置を「頭の数」で持つ。8 頭身は Loomis 系の一般的な目印、9 頭身はファッション画の目印、
2・3 頭身は 頭:胴:脚 = 1:0.5:0.5、1:1:1。4・6 頭身とその間は線形の補間（推測）。
BUILD は体の幅（頭の高さの倍数）。ウエストは推測。
"""

CANON = {
    2.0: {"chin": 1.0, "shoulder": 1.05, "chest": 1.2, "navel": 1.4, "crotch": 1.5, "knee": 1.75, "sole": 2.0},
    3.0: {"chin": 1.0, "shoulder": 1.15, "chest": 1.5, "navel": 1.8, "crotch": 2.0, "knee": 2.5, "sole": 3.0},
    4.0: {"chin": 1.0, "shoulder": 1.25, "chest": 1.75, "navel": 2.2, "crotch": 2.45, "knee": 3.2, "sole": 4.0},
    6.0: {"chin": 1.0, "shoulder": 1.3, "chest": 1.95, "navel": 2.55, "crotch": 3.0, "knee": 4.5, "sole": 6.0},
    8.0: {"chin": 1.0, "shoulder": 1.33, "chest": 2.0, "navel": 3.0, "crotch": 4.0, "knee": 6.0, "sole": 8.0},
    9.0: {"chin": 1.0, "shoulder": 1.5, "chest": 2.0, "navel": 3.1, "crotch": 4.5, "knee": 6.0, "sole": 9.0},
}

BUILD = {
    "male": {"shoulder": 2.0, "waist": 1.2, "hip": 1.5, "limb": 1.15},
    "female": {"shoulder": 1.5, "waist": 1.0, "hip": 1.5, "limb": 0.95},
    "neutral": {"shoulder": 1.6, "waist": 1.05, "hip": 1.45, "limb": 1.0},
    "child": {"shoulder": 1.3, "waist": 1.1, "hip": 1.2, "limb": 1.0},
}

LABEL = {"top": "頭頂", "chin": "あご", "shoulder": "肩", "chest": "乳頭・胸", "navel": "へそ",
         "crotch": "股", "knee": "膝", "sole": "足の裏"}


def marks(heads):
    """頭身 heads の目印を「全身に対する割合」（頭頂 0、足の裏 1）で返す。表の間は割合で線形に補間する。"""
    keys = sorted(CANON)
    heads = min(max(heads, keys[0]), keys[-1])
    lo = max(k for k in keys if k <= heads)
    hi = min(k for k in keys if k >= heads)
    t = 0 if hi == lo else (heads - lo) / (hi - lo)
    return {n: (1 - t) * CANON[lo][n] / lo + t * CANON[hi][n] / hi for n in CANON[lo]}


def body_lengths(heads, build="neutral"):
    """骨格の長さ（頭の高さ = 1）。腕は「下ろした指先の高さ」から決める:
    大人（8 頭身）は股と膝の間の 4 割（太ももの中ほど）、2 頭身のちびは股の高さ。
    腕は上腕:前腕:手 = 5:4:3。足の長さは大人で約 1.1 頭、ちびは短く。"""
    m = {k: v * heads for k, v in marks(heads).items()}
    b = BUILD[build]
    t = min(1.0, max(0.0, (heads - 2.0) / 6.0))
    neck_base = m["chin"] + 0.55 * (m["shoulder"] - m["chin"])
    hip_y = m["crotch"] - 0.12 * min(1.0, heads / 6.0)
    ankle_y = heads - 0.22 * (0.5 + 0.5 * t)
    finger = m["crotch"] + t * 0.4 * (m["knee"] - m["crotch"])
    arm = (finger - m["shoulder"]) * b["limb"] ** 0.25
    return {
        "heads": heads, "build": build, "marks": m,
        "head": 1.0, "neck": m["shoulder"] - neck_base, "neck_base": neck_base,
        "spine": hip_y - m["shoulder"],            # 肩の高さから股関節の高さまで
        "chest_y": m["chest"], "navel_y": m["navel"],
        "upper_arm": arm * 5 / 12, "forearm": arm * 4 / 12, "hand": arm * 3 / 12,
        "thigh": m["knee"] - hip_y, "shin": ankle_y - m["knee"], "foot": 0.55 + 0.55 * t,
        "shoulder_w": b["shoulder"] * (0.62 + 0.38 * t), "waist_w": b["waist"] * (0.7 + 0.3 * t),
        "hip_w": b["hip"] * (0.7 + 0.3 * t),
        "limb_r": 0.16 * b["limb"] * (1.25 - 0.25 * t),   # 腕・脚の太さの基準（推測）
    }
