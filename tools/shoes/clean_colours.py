# Snap the projected colours to the shoe's own palette and tidy stray points, so each panel is one clean colour
# (a vinyl toy has flat colour zones). Palette from the toy renders' shoe pixels; tidying is a majority vote among
# each point's neighbours on the mesh, repeated a few times.
import json, sys, numpy as np, trimesh
from PIL import Image
from scipy import ndimage as ndi
from scipy.cluster.vq import kmeans2
base = sys.argv[1]; boxes = json.load(open(sys.argv[2])); K = int(sys.argv[3]) if len(sys.argv) > 3 else 6
# the shoe's materials, read off the toy renders: black leather, orange leather, grey suede, cream sole/laces, white leather
pal = np.array([[34, 32, 33], [234, 92, 22], [186, 175, 167], [229, 216, 200], [240, 237, 233]], np.float32) / 255
def classify(c):
    lum = c.mean(1); warm = c[:, 0] - c[:, 2]
    L = np.where(lum < 0.32, 0, np.where(warm > 0.33, 1, np.where(lum < 0.78, 2, np.where(warm > 0.06, 3, 4))))
    return L
K = len(pal)
m = trimesh.load(base + '.ply', process=False); col = np.load(base + '.col.npy')
L = classify(col)
# the sole follows the design by height: black outsole strip at the bottom, cream cupsole above it
V = m.vertices; uy = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
L[uy < 0.065] = 0; L[(uy >= 0.065) & (uy < 0.235)] = 3
# the toe: a black toe cap wraps the front up to a little under half height, orange leather on top of it
ux = (V[:, 0] - V[:, 0].min()) / np.ptp(V[:, 0]); toe = ux > 0.8
up = m.vertex_normals[:, 1] > 0.6; L[toe & (uy >= 0.235) & ~up] = 0; L[toe & (uy >= 0.235) & up] = 1   # upward-facing top of the toe is orange; its front and sides are the black cap
fixed = uy < 0.235
# neighbour majority vote
nb = m.vertex_neighbors
for it in range(6):
    L2 = L.copy()
    for i, ns in enumerate(nb):
        if not ns: continue
        if fixed[i]: continue
        votes = np.bincount(np.r_[L[ns], L[i], L[i]], minlength=K); L2[i] = votes.argmax()
    ch = (L2 != L).sum(); L = L2; print('pass', it, 'changed', ch)
out = pal[L]
np.save(base + '.clean.npy', out)
# rewrite the colour block in the game file
meta = json.load(open(base + '.json')); buf = bytearray(open(base + '.bin', 'rb').read()); o = meta['offsets']; n = meta['verts']
buf[o[2]:o[2] + n * 3] = np.clip(np.round((out ** 2.2) * 255), 0, 255).astype(np.uint8).tobytes()
open(base + '.bin', 'wb').write(bytes(buf)); json.dump(dict(meta, palette=(pal * 255).round().astype(int).tolist()), open(base + '.json', 'w'))
