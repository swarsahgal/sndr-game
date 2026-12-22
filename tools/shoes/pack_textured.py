# Pack a textured shoe GLB for the game as-is: its own mesh, UVs and texture, untouched, so the colours are exactly the
# model's. Only centres it (standing on y=0), scales it to the game's shoe length, and writes the layout the game reads.
# Usage: python3 pack_textured.py IN.glb OUT     -> OUT.{bin,json,png}
import json, sys, numpy as np, trimesh
IN, OUT = sys.argv[1], sys.argv[2]
LENGTH = 1.0436                      # same toe-to-heel length as before, so the game's fit constants still apply
g = list(trimesh.load(IN, process=False).geometry.values())[0]   # process=False keeps texture seams split
V = g.vertices.astype(np.float64).copy()
# toe must point to +x: the heel end is the taller one
x = V[:, 0]; span = np.ptp(x)
if V[x < x.min() + span * 0.25, 1].max() < V[x > x.max() - span * 0.25, 1].max(): V[:, [0, 2]] *= -1
V -= [(V[:, 0].min() + V[:, 0].max()) / 2, V[:, 1].min(), (V[:, 2].min() + V[:, 2].max()) / 2]
V *= LENGTH / np.ptp(V[:, 0])
F = g.faces
# smooth normals across texture seams: average over vertices that share a position
key = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].reshape(-1)
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])          # area-weighted face normals
acc = np.zeros((key.max() + 1, 3)); np.add.at(acc, key[F].ravel(), np.repeat(fn, 3, axis=0))
N = acc[key]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
UV = np.clip(g.visual.uv, 0, 1)
g.visual.material.baseColorTexture.convert('RGB').save(OUT + '.png')
i32 = len(V) > 65535
parts, offs, buf = [V.astype(np.float32), np.clip(np.round(N * 127), -127, 127).astype(np.int8), np.round(UV * 65535).astype(np.uint16),
                    F.astype(np.uint32 if i32 else np.uint16).ravel()], [], b''
for a in parts:
    bt = a.tobytes(); offs.append(len(buf)); buf += bt + b'\0' * ((-len(bt)) % 4)
open(OUT + '.bin', 'wb').write(buf)
sz = V.max(0) - V.min(0)
json.dump({'file': OUT.split('/')[-1] + '.bin', 'texture': OUT.split('/')[-1] + '.png', 'verts': int(len(V)), 'tris': int(len(F)), 'index32': bool(i32),
           'offsets': offs, 'size': [round(float(s), 4) for s in sz]}, open(OUT + '.json', 'w'))
print('packed', len(V), 'verts', len(F), 'tris, size', [round(float(s), 3) for s in sz])
