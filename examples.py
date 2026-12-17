# SPDX-License-Identifier: Apache-2.0
"""部品集の見本を作る（動作の確かめを兼ねる）。

  python examples.py [出力フォルダ]      既定は out/

出力: heads.png（頭身 2〜9）、poses.png（ポーズの型）、cameras.png（カメラの型）、faces.png（表情と顔の型）、
      busts.png（胸像の組み合わせ）、colors.png（環境光ごとの色の段）
"""
import pathlib
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figkit.rig import Figure, POSES, reach  # noqa: E402
from figkit import mannequin as M  # noqa: E402
from figkit.face2d import draw_face, EXPRESSIONS, FACE  # noqa: E402
from figkit.bust import bust  # noqa: E402
from figkit.colors import ramp, shade, AMBIENT  # noqa: E402
from figkit.camera import ANGLES  # noqa: E402


def on_bg(im, bg=(40, 42, 50)):
    b = Image.new("RGB", im.size, bg)
    b.paste(im, (0, 0), im)
    return b


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    heads = [2, 2.5, 3, 4, 5, 6.5, 8, 9]
    M.sheet([M.render(Figure(h, "child" if h < 4 else "neutral", POSES["contrapposto"]), W=200, H=300, angle="eye_level")
             for h in heads], 8, [f"{h} 頭身" for h in heads]).save(out / "heads.png")
    names = list(POSES)
    ims = [M.render(Figure(6.5, "neutral", POSES[n]), W=200, H=280) for n in names]
    p, _ = reach(6.5, "neutral", POSES["contrapposto"], "l", "hair")
    ims.append(M.render(Figure(6.5, "neutral", p), W=200, H=280)); names.append("reach→hair")
    M.sheet(ims, 7, names).save(out / "poses.png")
    cams = list(ANGLES)
    M.sheet([M.render(Figure(6.5, "neutral", POSES["contrapposto"]), W=200, H=280, angle=a) for a in cams], 5,
            [f"{a} {ANGLES[a][0]}mm" for a in cams]).save(out / "cameras.png")
    faces = [on_bg(draw_face(180, "cool", e)) for e in EXPRESSIONS] + [on_bg(draw_face(180, s, "faint_smile")) for s in FACE]
    M.sheet(faces, 5, list(EXPRESSIONS) + [f"型 {s}" for s in FACE]).save(out / "faces.png")
    cases = [
        ("cool・片目に前髪・窓の髪飾り", dict(bangs="over_eye", through=0.55, accessories=[("window_clip",)])),
        ("ほのかな笑み・ロング・リボン", dict(expression="faint_smile", hair_style="long", accessories=[("bow", "#3fc1b0")])),
        ("round・照れ・姫カット・花", dict(style="round", expression="shy", hair_style="hime", bangs="straight",
                                     hair="#2a2933", iris="#b06cd8", accessories=[("headband", "#f2f1fa", "#e8a4b0")])),
        ("chibi・笑顔・ヘッドホン", dict(style="chibi", expression="happy", hair_style="short", hair="#ffd27a",
                                   iris="#4a7bd0", accessories=[("headphones", "#ff6b4a")])),
        ("anime・ジト目・眼鏡", dict(style="anime", expression="jito", hair="#5b4a6e", accessories=[("glasses",), ("choker", "#3fc1b0")])),
        ("cool・流した前髪・光輪", dict(bangs="side_swept", accessories=[("halo",), ("earring", "#ff6b4a")])),
    ]
    M.sheet([bust(180, **kw) for _, kw in cases], 3, [n for n, _ in cases]).save(out / "busts.png")
    bases = ["#ffffff", "#dcdbe8", "#f6e7df", "#2a2933", "#3fc1b0", "#ff6b4a"]
    sw = 34
    img = Image.new("RGB", (sw * 9 + 140, sw * (len(bases) + len(AMBIENT) + 2) + 20), (30, 32, 38))
    d = ImageDraw.Draw(img)
    y = 10
    d.text((10, y), "ramp: つや・地・1 影・2 影（OKLCH で影は青紫へ）", fill=(220, 220, 220)); y += 18
    for b in bases:
        for i, c in enumerate(ramp(b, shadows=2, lights=1)):
            d.rectangle([140 + i * sw, y, 140 + (i + 1) * sw - 2, y + sw - 4], fill=c)
        d.text((10, y + 8), b, fill=(220, 220, 220)); y += sw
    d.text((10, y), "shade: 白い地の 1 影・2 影を環境光で", fill=(220, 220, 220)); y += 18
    for a in AMBIENT:
        for i, c in enumerate(["#ffffff", shade("#ffffff", a, 1), shade("#ffffff", a, 2), shade("#dcdbe8", a, 1)]):
            d.rectangle([140 + i * sw, y, 140 + (i + 1) * sw - 2, y + sw - 4], fill=c)
        d.text((10, y + 8), a, fill=(220, 220, 220)); y += sw
    img.save(out / "colors.png")
    print("見本:", ", ".join(sorted(x.name for x in out.glob("*.png"))))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
