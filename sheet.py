# SPDX-License-Identifier: Apache-2.0
"""Paste images side by side: python sheet.py OUT.png scale IN1.png IN2.png ..."""
import sys
from PIL import Image

out, k, files = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
ims = [Image.open(f).convert('RGB') for f in files]
h = max(i.height for i in ims)
sheet = Image.new('RGB', (sum(i.width for i in ims) + 8 * (len(ims) - 1), h), (40, 40, 40))
x = 0
for i in ims:
    sheet.paste(i, (x, 0))
    x += i.width + 8
sheet.resize((int(sheet.width * k), int(sheet.height * k)), Image.NEAREST).save(out)
