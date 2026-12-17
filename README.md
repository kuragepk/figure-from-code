# figure-from-code

人物の絵やドット絵を、Pythonのコードで描くための部品です。

| ファイル | すること |
|---|---|
| `figkit/` | 頭身と骨格、可動域、カメラ、マネキン、顔と表情、髪、小物、影の色 |
| `pixkit.py` | ドット絵の下地、縁取り、影、リボン、ディザ、拡大保存 |
| `sdf3d.py` | 立体(距離関数)から、段のある陰影のドット絵を描く |
| `metrics.py` | 色数や孤立したピクセルなどを数える |
| `sheet.py` | 画像を横に並べる |

## 使い方

```
pip install numpy pillow
python examples.py out
```

`out` に、頭身、ポーズ、カメラ、表情、胸像、色の見本ができます。`pixkit.py`、`sdf3d.py`、`metrics.py`、`sheet.py` は単独でも使えます。

## 注意

- 体の比率や顔の寸法は目安です。推測で決めた値もあります。
- `pixkit.py` の `text` を使うには、PixelMplusのフォントを別に用意します。
- OKLabの変換の式と係数は [Björn Ottossonの記事](https://bottosson.github.io/posts/oklab/) によります。

## ライセンス

Apache License 2.0
