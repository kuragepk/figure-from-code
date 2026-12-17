# SPDX-License-Identifier: Apache-2.0
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import metrics  # noqa: E402
import pixkit  # noqa: E402
import sdf3d  # noqa: E402
from figkit import colors  # noqa: E402
from figkit.camera import Camera  # noqa: E402
from figkit.rig import Figure, POSES, reach  # noqa: E402


def test_examples_are_written(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "examples.py"), str(tmp_path)], check=True, capture_output=True)
    assert {p.stem for p in tmp_path.glob("*.png")} == {"heads", "poses", "cameras", "faces", "busts", "colors"}


def test_colour_round_trip_and_shadow_is_darker():
    assert colors.from_lch(*colors.to_lch("#3fc1b0")) == "#3fc1b0"
    light = [colors.to_lch(c)[0] for c in colors.ramp("#3fc1b0")]
    assert light == sorted(light, reverse=True)


def test_joint_limits_and_reach():
    f = Figure(6.5, "neutral", {"r_elbow": 200})
    assert f.warnings and f.coco17().shape == (17, 3)
    _, left = reach(6.5, "neutral", POSES["contrapposto"], "l", "hair")
    assert left < 0.3


def test_pixel_kit_and_metrics(tmp_path):
    cv = pixkit.Canvas(32, 32, "#0c0e14")
    cv.part(cv.mask(lambda d: pixkit.disc(d, (16, 16), 8)), "#3fc1b0", line="#103030", shade="#208070")
    pixkit.save_scaled(cv.image(), tmp_path / "a.png", 1)
    r = metrics.measure(str(tmp_path / "a.png"))
    assert r["colors"] == 3


def test_sdf_render_with_figkit_camera():
    prims = [sdf3d.Prim("sphere", "m", c=np.array([0, 1.0, 0]), r=0.8),
             sdf3d.Prim("cone", "m", a=np.array([0, 1.0, 0]), b=np.array([0, 2.5, 0]), r1=0.5, r2=0.2)]
    mats = {"m": {"ramp": ["#ffffff", "#cccccc", "#888888", "#444444", "#111111"]}}
    cam = Camera((0, 1, 0), frame_h=4).to_sdf_cam()
    img, depth, name = sdf3d.render(prims, mats, cam, 40, 40)
    assert 100 < np.isfinite(depth).sum() < 1500
    assert sdf3d.outline(img, depth, name, mats).shape == (40, 40, 4)
    # a round cone with equal radii is a capsule
    c = sdf3d.Prim("cone", "m", a=np.zeros(3), b=np.array([0, 1.0, 0]), r1=0.2, r2=0.2)
    assert np.allclose(sdf3d.sd(c, np.array([[1, 0.5, 0], [0, 2.0, 0]])), [0.8, 0.8])
