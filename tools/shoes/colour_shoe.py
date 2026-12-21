# Colour the Flora shoe model from the real product photos. The model came untextured: each vertex takes its colour
# from the photos that face it (sides from the left/right shots, top from the top shot, heel from the back shot),
# fitted by each photo's shoe outline. Output: a slim mesh with per-vertex colour for the game.
import json, sys, numpy as np, trimesh, fast_simplification
from PIL import Image
from scipy import ndimage as ndi
U = '/mnt/user-data/uploads/'; boxes = json.load(open(sys.argv[1])); OUT = sys.argv[2]; TRIS = int(sys.argv[3]) if len(sys.argv) > 3 else 14000
s = trimesh.load(U + '880f2a63-Shoe_Toy_Design.glb'); m = list(s.geometry.values())[0]
v = m.vertices - [m.bounds[:, 0].mean(), m.bounds[0, 1], m.bounds[:, 2].mean()]   # centred, standing on y = 0; toe toward +x
v2, f2 = fast_simplification.simplify(v.astype(np.float32), m.faces.astype(np.int32), target_reduction=1 - TRIS / len(m.faces))
mm = trimesh.Trimesh(v2, f2, process=True); trimesh.repair.fix_normals(mm)
V = mm.vertices; N = mm.vertex_normals; lo, hi = V.min(0), V.max(0); sz = hi - lo
img = {k: np.asarray(Image.open(b[4] if '/' in b[4] else U + b[4] + '-image.jpg').convert('RGB')).astype(np.float32) / 255 for k, b in boxes.items()}
TOE_UP = len(sys.argv) > 4 and sys.argv[4] == 'toe-up'   # the toy renders' top view has the toe pointing up; the photo's has it down
def sample(k, px, py):
    a = img[k]; b = boxes[k]
    # soften so a vertex takes the average colour of its patch, not one noisy pixel
    return a[np.clip(py.astype(int), 0, a.shape[0] - 1), np.clip(px.astype(int), 0, a.shape[1] - 1)]
for k in img: img[k] = ndi.uniform_filter(img[k], size=(3, 3, 1) if TOE_UP else (7, 7, 1))
ux = (V[:, 0] - lo[0]) / sz[0]; uy = (V[:, 1] - lo[1]) / sz[1]; uz = (V[:, 2] - lo[2]) / sz[2]
def box(k): b = boxes[k]; return b[0], b[1], b[2], b[3]
x0, x1, y0, y1 = box('right'); c_pz = sample('right', x0 + ux * (x1 - x0), y1 - uy * (y1 - y0))   # +z side, toe to the right
x0, x1, y0, y1 = box('left');  c_nz = sample('left', x1 - ux * (x1 - x0), y1 - uy * (y1 - y0))    # -z side, toe to the left
x0, x1, y0, y1 = box('top')
if TOE_UP: c_top = sample('top', x0 + uz * (x1 - x0), y1 - ux * (y1 - y0))   # from above, toe up: image right = +z
else: c_top = sample('top', x0 + (1 - uz) * (x1 - x0), y0 + ux * (y1 - y0))   # from above, heel up: image right = -z
x0, x1, y0, y1 = box('back');  c_bk = sample('back', x0 + uz * (x1 - x0), y1 - uy * (y1 - y0))   # from behind: image right = +z
nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
P = 4 if TOE_UP else 2   # sharper choice of view for the clean renders: less smearing where views meet
w = np.c_[np.clip(nz, 0, 1) ** P + 0.6 * np.clip(nx, 0, 1) + 0.6 * np.clip(-ny, 0, 1) * (nz >= 0),   # the toe end takes the side views (the toe cap is clear there)
          np.clip(-nz, 0, 1) ** P + 0.6 * np.clip(nx, 0, 1) + 0.6 * np.clip(-ny, 0, 1) * (nz < 0),
          np.clip(ny, 0, 1) ** P * 1.2,
          np.clip(-nx, 0, 1) ** P * 1.3] + 1e-4
col = (c_pz * w[:, :1] + c_nz * w[:, 1:2] + c_top * w[:, 2:3] + c_bk * w[:, 3:4]) / w.sum(1, keepdims=True)
# photos are lit; even them out a little toward their own colours (the game adds its own light)
if not TOE_UP: lum = col.mean(1, keepdims=True); col = np.clip(col / np.maximum(lum, 0.05) * (0.15 + 0.85 * lum ** 0.9), 0, 1)   # (real photos only)
np.save(OUT + '.col.npy', col); trimesh.Trimesh(V, mm.faces, vertex_colors=(col * 255).astype(np.uint8), process=False).export(OUT + '.ply')
parts, offs, pos = [], [], 0
for a in [V.astype(np.float32), np.clip(np.round(N * 127), -127, 127).astype(np.int8), np.clip(np.round((col ** 2.2) * 255), 0, 255).astype(np.uint8), mm.faces.astype(np.uint32 if len(V) > 65535 else np.uint16).ravel()]:
    bt = a.tobytes(); offs.append(pos); parts.append(bt); pad = (-len(bt)) % 4; parts.append(b'\0' * pad); pos += len(bt) + pad
open(OUT + '.bin', 'wb').write(b''.join(parts))
json.dump({'file': OUT.split('/')[-1] + '.bin', 'verts': len(V), 'tris': len(mm.faces), 'offsets': offs, 'size': [round(float(x), 4) for x in sz]}, open(OUT + '.json', 'w'))
print('shoe', len(mm.faces), 'tris', sz.round(3))
