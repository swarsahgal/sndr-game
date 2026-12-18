# The stone floor and the plinth that lines the track.
#  floor: Flora's stone texture turned so its seamless direction runs along the track, plus a glow mask of the amber
#         grout (the game lights it on the beat).
#  plinth: Flora's model slimmed; it came with no colours, so it is painted the stone lavender of the render and its
#          alcoves are found from the shape (a depth map from the front) and given a glow mask.
import json, numpy as np, trimesh, fast_simplification
from PIL import Image
from scipy import ndimage as ndi
U = '/mnt/user-data/uploads/'; OUT = 'models/env/'
# ---- floor
im = np.asarray(Image.open(U + '09f4ae84-image.png').convert('RGB')).astype(np.float32) / 255
im = np.rot90(im, 1)   # image x (which wraps cleanly) now runs along the track
r, g, b = im[..., 0], im[..., 1], im[..., 2]
glow = np.clip((r - 0.62) / 0.3, 0, 1) * np.clip((r - b - 0.35) / 0.3, 0, 1)
glow = np.clip(ndi.gaussian_filter(glow, 1.0) * 1.3, 0, 1)
Image.fromarray((im * 255).astype(np.uint8)).save(OUT + 'floor.jpg', quality=88)
Image.fromarray((glow * 255).astype(np.uint8)).resize((im.shape[1] // 2, im.shape[0] // 2), Image.BILINEAR).save(OUT + 'floor_glow.jpg', quality=88)
print('floor', im.shape, 'glow cover', round(float((glow > 0.3).mean()), 3))
# ---- plinth
s = trimesh.load(U + '054d6586-Gothic_Plinth_Design.glb'); m = list(s.geometry.values())[0]
v = m.vertices - [m.bounds[:, 0].mean(), m.bounds[0, 1], m.bounds[:, 2].mean()]
rv, rf = fast_simplification.simplify(v.astype(np.float32), m.faces.astype(np.int32), target_reduction=1 - 6000 / len(m.faces))
probe = trimesh.Trimesh(rv, rf); lo, hi = probe.bounds; W, H = 256, 120
X, Y = np.meshgrid(np.linspace(lo[0], hi[0], W), np.linspace(hi[1], lo[1], H))
org = np.c_[X.ravel(), Y.ravel(), np.full(X.size, hi[2] + 1)]
loc, ri, _ = probe.ray.intersects_location(org, np.tile([0, 0, -1], (X.size, 1)), multiple_hits=False)
depth = np.zeros(X.size); depth[ri] = hi[2] - loc[:, 2]; depth = depth.reshape(H, W)
alc = ndi.binary_opening(depth > 0.065, iterations=2); alc = ndi.gaussian_filter(alc.astype(float), 1.5)
base = np.array([0.60, 0.53, 0.68])   # the render's lavender stone
shade = 1 - 0.35 * np.clip(depth / 0.1, 0, 1)   # a little darker in the recesses
tex = np.clip(base[None, None] * shade[..., None], 0, 1)
Image.fromarray((tex * 255).astype(np.uint8)).resize((512, 240), Image.BILINEAR).save(OUT + 'plinth.jpg', quality=88)
Image.fromarray((np.clip(alc * 1.2, 0, 1) * 255).astype(np.uint8)).resize((256, 120), Image.BILINEAR).save(OUT + 'plinth_glow.jpg', quality=88)
f2 = fast_simplification.simplify(v.astype(np.float32), m.faces.astype(np.int32), target_reduction=1 - 1800 / len(m.faces))
mm = trimesh.Trimesh(*f2, process=True); vv = mm.vertices.astype(np.float32); ff = mm.faces; n = mm.vertex_normals.astype(np.float32)
uv = np.c_[(vv[:, 0] - lo[0]) / (hi[0] - lo[0]), (vv[:, 1] - lo[1]) / (hi[1] - lo[1])].clip(0, 1)
paint = np.c_[np.tile(base ** 2.2, (len(vv), 1)), np.clip((0.4 - np.abs(n[:, 2])) / 0.3, 0, 1)]
parts, offs, pos = [], [], 0
for a in [vv, np.clip(np.round(n * 127), -127, 127).astype(np.int8), np.round(uv * 65535).astype(np.uint16), np.clip(np.round(paint * 255), 0, 255).astype(np.uint8), ff.astype(np.uint16).ravel()]:
    bt = a.tobytes(); offs.append(pos); parts.append(bt); pad = (-len(bt)) % 4; parts.append(b'\0' * pad); pos += len(bt) + pad
open(OUT + 'plinth.bin', 'wb').write(b''.join(parts))
pj = json.load(open(OUT + 'props.json'))
pj['plinth'] = {'file': 'plinth.bin', 'verts': len(vv), 'tris': len(ff), 'index32': False, 'offsets': offs, 'texture': 'plinth.jpg', 'glow': 'plinth_glow.jpg',
                'size': [round(float(x), 4) for x in vv.max(0) - vv.min(0)], 'min': [round(float(x), 4) for x in vv.min(0)]}
pj['floor'] = {'texture': 'floor.jpg', 'glow': 'floor_glow.jpg'}
json.dump(pj, open(OUT + 'props.json', 'w'), indent=1); print('plinth', len(ff), pj['plinth']['size'], 'alcove cover', round(float((alc > 0.5).mean()), 3))
