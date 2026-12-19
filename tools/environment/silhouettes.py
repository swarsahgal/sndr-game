# Flat cut-outs of the side-crowd kid and punk, seen from behind, for the furthest crowd (thousands of them cost
# almost nothing). The posed crowd meshes are projected flat and filled; a soft top-to-bottom shade gives some form.
import json, numpy as np
from PIL import Image, ImageDraw
E = 'models/env/'; pj = json.load(open(E + 'props.json')); W, H = 128, 256
for k in ['crowd_kid', 'crowd_punk']:
    M = pj[k]; buf = open(E + M['file'], 'rb').read(); o = M['offsets']; n = M['verts']
    v = np.frombuffer(buf, np.float32, n * 3, o[0]).reshape(-1, 3); f = np.frombuffer(buf, np.uint16, M['tris'] * 3, o[4]).reshape(-1, 3)
    hgt = v[:, 1].max(); sc = (H - 4) / hgt; cx = W / 2
    im = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(im)
    for tri in f:
        pts = [(cx - v[i, 0] * sc, H - 2 - v[i, 1] * sc) for i in tri]   # seen from behind: mirror x
        dr.polygon(pts, fill=255)
    a = np.asarray(im).astype(np.float32) / 255
    shade = np.linspace(1.0, 0.7, H)[:, None] * np.ones((1, W))   # a little lighter at the head
    rgba = np.dstack([np.clip(shade * 255, 0, 255)] * 3 + [a * 255]).astype(np.uint8)
    Image.fromarray(rgba, 'RGBA').save(E + k + '_sprite.png')
    pj[k + '_sprite'] = {'texture': k + '_sprite.png', 'aspect': round(W / H * (H - 4) / H, 4), 'height': round(float(hgt), 4)}
    print(k, 'sprite', round(float(a.mean()), 3))
json.dump(pj, open(E + 'props.json', 'w'), indent=1)
