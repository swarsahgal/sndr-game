# Crisp shoe colouring: unwrap the shoe into a texture and paint it texel by texel (not per vertex), so colour edges
# are as sharp as the toy renders. Each texel finds its spot on the shoe, takes the colour from the renders that face it,
# is snapped to the shoe's materials, and the sole/toe follow the design. Writes models/sndr_shoe.{bin,json,png}.
import json, sys, numpy as np, trimesh, fast_simplification, xatlas
from PIL import Image
from scipy import ndimage as ndi
U = '/mnt/user-data/uploads/'; boxes = json.load(open(sys.argv[1])); OUT = sys.argv[2]; TRIS = int(sys.argv[3]); S = int(sys.argv[4])
import os; s = trimesh.load(os.environ.get('SHOE_GLB', U + '880f2a63-Shoe_Toy_Design.glb')); m = list(s.geometry.values())[0]
v = m.vertices - [m.bounds[:, 0].mean(), m.bounds[0, 1], m.bounds[:, 2].mean()]
v2, f2 = fast_simplification.simplify(v.astype(np.float32), m.faces.astype(np.int32), target_reduction=1 - TRIS / len(m.faces))
mm = trimesh.Trimesh(v2, f2, process=True); trimesh.repair.fix_normals(mm)
V0, F0, N0 = mm.vertices, mm.faces, mm.vertex_normals
vmap, F, UV = xatlas.parametrize(V0.astype(np.float32), F0.astype(np.uint32))
V, N = V0[vmap], N0[vmap]; print('unwrapped', len(V), 'verts', len(F), 'tris')
# ---- rasterise every triangle into the texture: each texel gets its point and normal on the shoe
P = np.zeros((S, S, 3), np.float32); NN = np.zeros((S, S, 3), np.float32); MK = np.zeros((S, S), bool)
uvp = UV * S - 0.5
for t in F:
    a, b, c = uvp[t]; x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, S - 1), min(y1, S - 1)
    if x1 < x0 or y1 < y0: continue
    X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(d) < 1e-12: continue
    l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d; l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d; l3 = 1 - l1 - l2
    ins = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
    if not ins.any(): continue
    xs, ys = X[ins], Y[ins]; w = np.c_[l1[ins], l2[ins], l3[ins]]
    P[ys, xs] = w @ V[t]; NN[ys, xs] = w @ N[t]; MK[ys, xs] = True
print('texels covered', round(MK.mean(), 3))
pt = P[MK]; nt = NN[MK]; nt /= np.linalg.norm(nt, axis=1, keepdims=True) + 1e-9
lo, hi = V.min(0), V.max(0); sz = hi - lo
ux = (pt[:, 0] - lo[0]) / sz[0]; uy = (pt[:, 1] - lo[1]) / sz[1]; uz = (pt[:, 2] - lo[2]) / sz[2]
img = {k: ndi.uniform_filter(np.asarray(Image.open(b[4]).convert('RGB')).astype(np.float32) / 255, size=(2, 2, 1)) for k, b in boxes.items()}
def sample(k, px, py): a = img[k]; return a[np.clip(np.round(py).astype(int), 0, a.shape[0] - 1), np.clip(np.round(px).astype(int), 0, a.shape[1] - 1)]
def box(k): b = boxes[k]; return b[0], b[1], b[2], b[3]
x0, x1, y0, y1 = box('right'); c_pz = sample('right', x0 + ux * (x1 - x0), y1 - uy * (y1 - y0))   # +z side, toe to the right
x0, x1, y0, y1 = box('left');  c_nz = sample('left', x1 - ux * (x1 - x0), y1 - uy * (y1 - y0))    # -z side, toe to the left
x0, x1, y0, y1 = box('top');   c_top = sample('top', x0 + uz * (x1 - x0), y1 - ux * (y1 - y0))   # from above, toe up
x0, x1, y0, y1 = box('back');  c_bk = sample('back', x0 + uz * (x1 - x0), y1 - uy * (y1 - y0))   # from behind
nx, ny, nz = nt[:, 0], nt[:, 1], nt[:, 2]; Pw = 6   # pick the facing view decisively: no blending smear where views meet
w = np.c_[np.clip(nz, 0, 1) ** Pw + 0.6 * np.clip(nx, 0, 1) ** 2 + 0.6 * np.clip(-ny, 0, 1) * (nz >= 0),
          np.clip(-nz, 0, 1) ** Pw + 0.6 * np.clip(nx, 0, 1) ** 2 + 0.6 * np.clip(-ny, 0, 1) * (nz < 0),
          np.clip(ny, 0, 1) ** Pw * 1.2, np.clip(-nx, 0, 1) ** Pw * 1.3] + 1e-6
best = w.argmax(1); stack = np.stack([c_pz, c_nz, c_top, c_bk], 1); col = stack[np.arange(len(best)), best]
# ---- snap to the shoe's materials, then the design rules for the sole and toe
pal = np.array([[50, 48, 50], [240, 104, 36], [188, 172, 160], [232, 222, 212], [242, 235, 229]], np.float32) / 255   # measured from the toy renders
lum = col.mean(1); warm = col[:, 0] - col[:, 2]
L = np.where(lum < 0.34, 0, np.where(warm > 0.33, 1, np.where(lum < 0.78, 2, np.where(warm > 0.06, 3, 4))))
L[uy < 0.065] = 0; L[(uy >= 0.065) & (uy < 0.235)] = 3; L[ny < -0.5] = 0   # the underside of the sole is all black
toe = ux > 0.8; up = ny > 0.6; L[toe & (uy >= 0.235) & ~up] = 0; L[toe & (uy >= 0.235) & up] = 1
# just behind the toe the views disagree: that zone only takes the toe's own materials (orange top, black cap, grey piping)
near = (ux > 0.68) & (ux <= 0.8) & (uy >= 0.235) & ((L == 3) | (L == 4)) & (np.abs(uz - 0.5) > 0.12)   # (not the laces in the middle)
L[near & up] = 1; L[near & ~up] = 0
mid = np.abs(uz - 0.5)
L[up & (ux > 0.6) & (ux <= 0.86) & (mid > 0.15) & (uy >= 0.235)] = 1          # top of the toe box: clean orange
L[(ny > 0.45) & (mid <= 0.17) & (ux > 0.38) & (ux < 0.72) & (uy > 0.6)] = 3    # the lace area: cream laces
L[(ux < 0.5) & (uy > 0.8)] = 0                                                  # collar padding, heel tab and tongue top: black
cx, cz = lo[0] + 0.3 * sz[0], lo[2] + 0.5 * sz[2]; tw = np.c_[cx - pt[:, 0], cz - pt[:, 2]]; tw /= np.linalg.norm(tw, axis=1, keepdims=True) + 1e-9
inward = (nt[:, 0] * tw[:, 0] + nt[:, 2] * tw[:, 1]) > 0.3                        # faces toward the middle of the collar opening
L[(ux < 0.48) & (uy > 0.5) & (mid < 0.3) & inward & (L != 3)] = 0   # the lining inside the collar (faces the opening's middle): black
LM = np.full((S, S), -1, np.int32); LM[MK] = L
# ---- tidy: majority over a small neighbourhood inside the texture's islands (removes speckle, keeps edges sharp)
for it in range(3):
    votes = np.stack([ndi.uniform_filter((LM == k).astype(np.float32), 7) for k in range(len(pal))], -1)
    LM = np.where(MK, votes.argmax(-1), -1)
# ---- remove specks: any patch of a colour smaller than a real panel is filled from the colours around it
small = np.zeros((S, S), bool)
for k in range(len(pal)):
    lab, n = ndi.label((LM == k) & MK)
    if n == 0: continue
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1)); bad = np.where(sizes < 900)[0] + 1
    small |= np.isin(lab, bad)
keep = MK & ~small; _, (iy, ix) = ndi.distance_transform_edt(~keep, return_indices=True); LM = np.where(small, LM[iy, ix], LM)
# ---- suede piping round the toe box: orange texels in the front of the shoe within a few texels of black or white become suede
FX = np.full((S, S), -1.0, np.float32); FX[MK] = ux
other = (LM == 0) | (LM == 4); near_other = ndi.binary_dilation(other, iterations=7)
LM = np.where((LM == 1) & near_other & (FX > 0.6), 2, LM)
# ---- fill the gaps between islands with the nearest colour, so texture filtering never bleeds in background
_, (iy, ix) = ndi.distance_transform_edt(LM < 0, return_indices=True); LM = LM[iy, ix]
tex = (pal[LM] * 255).astype(np.uint8)
Image.fromarray(tex[::-1]).save(OUT + '.png')   # flip: texture row 0 is v = 1
parts, offs, pos = [], [], 0
for a in [V.astype(np.float32), np.clip(np.round(N * 127), -127, 127).astype(np.int8), np.round(UV * 65535).astype(np.uint16), F.astype(np.uint32 if len(V) > 65535 else np.uint16).ravel()]:
    bt = a.tobytes(); offs.append(pos); parts.append(bt); pad = (-len(bt)) % 4; parts.append(b'\0' * pad); pos += len(bt) + pad
open(OUT + '.bin', 'wb').write(b''.join(parts))
json.dump({'file': OUT.split('/')[-1] + '.bin', 'texture': OUT.split('/')[-1] + '.png', 'verts': int(len(V)), 'tris': int(len(F)), 'index32': bool(len(V) > 65535), 'offsets': offs,
           'size': [round(float(x), 4) for x in sz]}, open(OUT + '.json', 'w'), indent=1)
print('baked', S, 'texture,', len(F), 'tris')
