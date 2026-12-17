# SPDX-License-Identifier: Apache-2.0
"""ループの絵を数値で測る: 色数・孤立ピクセル・明度の段の割合・人物の面積・輪郭の凹凸（シルエットの読みやすさの目安）。"""
import sys, json, numpy as np
from PIL import Image


def measure(path, bg=(12, 14, 20)):
    a = np.array(Image.open(path).convert('RGB')).astype(int)
    fig = ~np.all(a == bg, axis=2)
    key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    p = np.pad(key, 1, constant_values=-1)
    same = np.zeros_like(fig)
    for n in (p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]):
        same |= (n == key)
    orphan = fig & ~same
    v = a.max(axis=2)[fig] / 255
    hist = np.histogram(v, bins=[0, .2, .4, .6, .8, 1.01])[0] / max(fig.sum(), 1)
    edge = fig ^ np.pad(fig, 1)[1:-1, :-2]
    return dict(colors=int(len(np.unique(key[fig]))), orphans=int(orphan.sum()), orphan_pct=round(100 * orphan.sum() / max(fig.sum(), 1), 2),
                value_bands=[round(x, 2) for x in hist], area=int(fig.sum()), contour=int(edge.sum()))


if __name__ == '__main__':
    print(json.dumps({p.split('/')[-1]: measure(p) for p in sys.argv[1:]}, ensure_ascii=False))
