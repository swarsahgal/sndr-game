# Turn the plinth into a module that repeats seamlessly: cut it at the middle of its two outer arcade columns, so
# copies laid end to end make one unbroken arcade. The game bends each copy along the track.
import json, numpy as np, trimesh, fast_simplification
from scipy import ndimage as ndi
U = '/mnt/user-data/uploads/'; OUT = 'models/env/'
s = trimesh.load(U + '054d6586-Gothic_Plinth_Design.glb'); m = list(s.geometry.values())[0]
v = m.vertices - [m.bounds[:, 0].mean(), m.bounds[0, 1], m.bounds[:, 2].mean()]
lo0, hi0 = v.min(0), v.max(0)
# where are the alcoves along x? (depth map from the front: deep = alcove)
rv, rf = fast_simplification.simplify(v.astype(np.float32), m.faces.astype(np.int32), target_reduction=1 - 6000 / len(m.faces))
probe = trimesh.Trimesh(rv, rf); W, H = 600, 200
X, Y = np.meshgrid(np.linspace(lo0[0], hi0[0], W), np.linspace(hi0[1], lo0[1], H))
loc, ri, _ = probe.ray.intersects_location(np.c_[X.ravel(), Y.ravel(), np.full(X.size, hi0[2] + 1)], np.tile([0, 0, -1], (X.size, 1)), multiple_hits=False)
depth = np.zeros(X.size); depth[ri] = hi0[2] - loc[:, 2]; depth = depth.reshape(H, W)
colocc = (depth > 0.065).sum(0) > 8; lab, n = ndi.label(colocc)
runs = sorted([(int((lab == i + 1).sum()), X[0][lab == i + 1].mean()) for i in range(n)], reverse=True)[:3]   # the three wide alcoves, not the small end carvings
cent = sorted(c for _, c in runs); print('alcove centres', np.round(cent, 4), 'widths', [w for w, _ in runs])
P = float(np.mean(np.diff(cent))); xl, xr = cent[0] - P / 2, cent[-1] + P / 2; print('pitch', round(P, 4), 'cut', round(xl, 4), round(xr, 4))
# keep the faces between the cuts; faces crossing a cut get their outside corners pulled onto it (closes the seam)
f = m.faces; cx = v[f][:, :, 0]
keep = ~((cx < xl).all(1) | (cx > xr).all(1)); f = f[keep]
v = v.copy(); v[:, 0] = np.clip(v[:, 0], xl, xr)
f2v, f2f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - 1400 / len(f))
mm = trimesh.Trimesh(f2v, f2f, process=True); vv = mm.vertices.astype(np.float32); ff = mm.faces; nn = mm.vertex_normals.astype(np.float32)
uv = np.c_[(vv[:, 0] - lo0[0]) / (hi0[0] - lo0[0]), (vv[:, 1] - lo0[1]) / (hi0[1] - lo0[1])].clip(0, 1)   # same mapping as plinth.jpg
base = np.array([0.60, 0.53, 0.68]); paint = np.c_[np.tile(base ** 2.2, (len(vv), 1)), np.clip((0.4 - np.abs(nn[:, 2])) / 0.3, 0, 1)]
# store x as 0..1 along the module; the game stretches it to the module length
vv[:, 0] = (vv[:, 0] - xl) / (xr - xl)
parts, offs, pos = [], [], 0
for a in [vv, np.clip(np.round(nn * 127), -127, 127).astype(np.int8), np.round(uv * 65535).astype(np.uint16), np.clip(np.round(paint * 255), 0, 255).astype(np.uint8), ff.astype(np.uint16).ravel()]:
    bt = a.tobytes(); offs.append(pos); parts.append(bt); pad = (-len(bt)) % 4; parts.append(b'\0' * pad); pos += len(bt) + pad
open(OUT + 'plinth_strip.bin', 'wb').write(b''.join(parts))
pj = json.load(open(OUT + 'props.json'))
pj['plinth_strip'] = {'file': 'plinth_strip.bin', 'verts': len(vv), 'tris': len(ff), 'index32': False, 'offsets': offs, 'texture': 'plinth.jpg', 'glow': 'plinth_glow.jpg',
                      'length': round(float(xr - xl), 5), 'size': [1, round(float(vv[:, 1].max()), 4), round(float(vv[:, 2].max() - vv[:, 2].min()), 4)]}
json.dump(pj, open(OUT + 'props.json', 'w'), indent=1); print('module', len(ff), 'tris, length', pj['plinth_strip']['length'], 'of', round(float(hi0[0] - lo0[0]), 4))
