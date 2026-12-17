# Paint, skin and pack each character for the game.
# Output per character: <name>.bin (positions, normals, colours, bone indices/weights, triangles) + entry in characters.json
import numpy as np, json, sys, trimesh
sys.path.insert(0, '/tmp/rig'); from prep import load
# joints measured from the front render, in metres (x = distance out from the centre line)
J = {
 'kid':    dict(crotch=0.37, knee=0.26, ankle=0.17, waist=0.62, shoulderY=0.88, shoulderX=0.27, elbowY=0.73, elbowX=0.37, handY=0.57, handX=0.42, neck=0.97, legX=0.14),
 'runner': dict(crotch=0.53, knee=0.30, ankle=0.19, waist=0.75, shoulderY=0.97, shoulderX=0.30, elbowY=0.79, elbowX=0.39, handY=0.57, handX=0.41, neck=1.12, legX=0.135),
 'punk':   dict(crotch=0.44, knee=0.26, ankle=0.17, waist=0.72, shoulderY=1.0, shoulderX=0.38, elbowY=0.77, elbowX=0.47, handY=0.54, handX=0.55, neck=1.12, legX=0.2),
}
BONES = ['hips', 'chest', 'head', 'upperArm.L', 'foreArm.L', 'upperArm.R', 'foreArm.R', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R']
PARENT = [-1, 0, 1, 1, 3, 1, 5, 0, 7, 0, 9]
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def seg_dist(p, a, b):
    ab = b - a; t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(p - (a + t[:, None] * ab), axis=1), t
def build(name):
    m, H = load(name); j = J[name]; v = m.vertices; n = m.vertex_normals; N = len(v)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]; ax = np.abs(x); side = np.where(x > 0, 0, 1)   # +x = .L, -x = .R (local, facing -z)
    jp = {   # joint positions (rest), z = 0
      'hips': [0, j['crotch'] + 0.04, 0], 'chest': [0, j['waist'], 0], 'head': [0, j['neck'], 0],
      'upperArm.L': [j['shoulderX'], j['shoulderY'], 0], 'foreArm.L': [j['elbowX'], j['elbowY'], 0],
      'upperArm.R': [-j['shoulderX'], j['shoulderY'], 0], 'foreArm.R': [-j['elbowX'], j['elbowY'], 0],
      'thigh.L': [j['legX'], j['crotch'], 0], 'shin.L': [j['legX'], j['knee'], 0], 'thigh.R': [-j['legX'], j['crotch'], 0], 'shin.R': [-j['legX'], j['knee'], 0] }
    W = np.zeros((N, len(BONES)))
    # arms: outside the arm's inner edge. Where the hand hangs free of the body, cross-sections give that edge exactly;
    # higher up, where the sleeve touches the body, it runs straight from there to the shoulder
    from prep import slices, merge
    lo = j['handY'] - 0.14; ys = np.arange(lo, j['shoulderY'], 0.01); inner = []
    for yy, bl in zip(ys, [merge(b) for b in slices(trimesh.load(f'/tmp/viewer/{name}_n.glb', force='mesh'), j['shoulderY'], ys)]):
        if len(bl) >= 3:   # the blob around x = 0 is the body; the nearest edge of anything outside it is the arm's inner edge
            body = [b for b in bl if b[0] <= 0 <= b[1]]
            if body:
                L = [abs(b[1]) for b in bl if b[1] < body[0][0]]; R = [b[0] for b in bl if b[0] > body[0][1]]
                if L and R: inner.append((yy, ((min(L) + min(R)) / 2 + (abs(body[0][0]) + body[0][1]) / 2) / 2))   # halfway between body edge and arm
    if inner:
        yTop, xTop = max(inner); handBottom = min(inner)[0]
    else:
        yTop, xTop, handBottom = j['handY'], j['handX'] - 0.06, j['handY'] - 0.1
    def edge(yv):
        e = np.interp(yv, [yy for yy, _ in inner] or [yTop], [xx for _, xx in inner] or [xTop])
        up = (yv - yTop) / max(1e-6, j['shoulderY'] - yTop)
        return np.where(yv > yTop, xTop + (j['shoulderX'] - xTop) * np.clip(up, 0, 1), e)
    armness = ss(-0.012, 0.012, ax - edge(y)) * (y > handBottom - 0.06)
    armness *= ss(j['shoulderY'] + 0.07, j['shoulderY'] - 0.01, y) + ss(j['shoulderY'] - 0.01, j['shoulderY'] + 0.07, y) * ss(j['shoulderX'] + 0.02, j['shoulderX'] + 0.06, ax)
    armness = np.clip(armness, 0, 1)
    armness *= ss(j['neck'] + 0.02, j['neck'] - 0.04, y)   # hair or hood hanging by the shoulders stays with the head
    lower = ss(j['elbowY'] + 0.05, j['elbowY'] - 0.05, y)        # forearm below the elbow
    for s, (ua, fa) in enumerate([(3, 4), (5, 6)]):
        k = side == s; W[k, ua] += armness[k] * (1 - lower[k]); W[k, fa] += armness[k] * lower[k]
    body = 1 - armness
    # legs below the crotch, by side; knee splits thigh and shin
    legness = ss(j['crotch'] + 0.05, j['crotch'] - 0.04, y) * body
    shin = ss(j['knee'] + 0.05, j['knee'] - 0.05, y)
    for s, (th, sh) in enumerate([(7, 8), (9, 10)]):
        k = side == s; W[k, th] += legness[k] * (1 - shin[k]); W[k, sh] += legness[k] * shin[k]
    trunk = body - legness
    headness = ss(j['neck'] - 0.03, j['neck'] + 0.04, y)
    chest = ss(j['waist'] - 0.06, j['waist'] + 0.06, y) * (1 - headness)
    W[:, 2] += trunk * headness; W[:, 1] += trunk * chest; W[:, 0] += trunk * (1 - headness - chest).clip(0)
    W = np.clip(W, 0, None); W /= W.sum(1, keepdims=True)
    # keep the 4 strongest bones per vertex (what the GPU skinning takes)
    idx = np.argsort(-W, 1)[:, :4]; wt = np.take_along_axis(W, idx, 1); wt /= wt.sum(1, keepdims=True)
    col = paint(name, v, n, j, armness, legness, headness)
    # soft cavity shading: darken creases (stitching, folds), as a toy render would
    ed = m.edges_unique; dv = v[ed[:, 1]] - v[ed[:, 0]]
    lap = np.zeros((N, 3)); cnt = np.zeros(N)
    np.add.at(lap, ed[:, 0], dv); np.add.at(lap, ed[:, 1], -dv); np.add.at(cnt, ed[:, 0], 1); np.add.at(cnt, ed[:, 1], 1)
    conc = (lap / np.maximum(cnt, 1)[:, None] * n).sum(1)   # > 0: the neighbours sit above the surface = a crease
    conc = conc / (np.percentile(np.abs(conc), 95) + 1e-9)
    col = col * (1 - 0.15 * np.clip(conc, 0, 1))[:, None]
    col = np.clip(col, 0, 1)
    return m, jp, idx, wt, col
def hexc(h): return np.array([(h >> 16) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255])
from concept import load as concept
def bilinear(img, u, v):
    h, w, _ = img.shape; u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001); x0 = u.astype(int); y0 = v.astype(int); fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    return (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy
def paint(name, v, n, j, arm, leg, head):
    # colours come straight from the concept image, projected from the front. Clothes look the same front and back, so
    # that works all round; only the back of the head (and the kid's backpack, the runner's goggle strap) is painted by hand
    img, (l, r, t, b), _ = concept(name)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]; ax = np.abs(x); H = y.max()
    u = l + (x.max() - x) / (x.max() - x.min()) * (r - l)      # image left = the character's right = +x here
    vv = b - (y / H) * (b - t)
    C = bilinear(img, u, vv)
    at = lambda fx, fy: bilinear(img, np.array([l + fx * (r - l)]), np.array([t + fy * (b - t)]))[0]   # sample a colour by position in the outline
    back = np.clip((n[:, 2] + 0.15) / 0.4, 0, 1)                 # 0 facing the front, 1 facing the back
    if name == 'kid':
        hood = at(0.5, 0.03); pack = np.array([0.55, 0.56, 0.6])
        k = y > j['neck'] + 0.02; C[k] = C[k] * (1 - back[k, None]) + hood * back[k, None]
        k = (z > 0.1) & (y > j['waist'] - 0.14) & (y < j['shoulderY'] + 0.02) & (ax < 0.24) & (arm < 0.5); C[k] = C[k] * (1 - back[k, None]) + pack * back[k, None]
    elif name == 'runner':
        hair = at(0.5, 0.04); strap = np.array([0.08, 0.08, 0.09])
        k = y > j['neck'] + 0.02; C[k] = C[k] * (1 - back[k, None]) + hair * back[k, None]
        jacket = at(0.22, 0.47)   # the open front shows a black top and zip; the back is all puffer
        k = (arm < 0.5) & (y > j['waist'] - 0.16) & (y <= j['neck'] + 0.02); C[k] = C[k] * (1 - back[k, None]) + jacket * back[k, None]
    else:
        skin = at(0.5, 0.3); mohawk = at(0.5, 0.06)
        k = y > j['neck'] + 0.02; tgt = np.where(((y > j['neck'] + 0.32) | ((y > j['neck'] + 0.24) & (ax < 0.07)))[k, None], mohawk, skin)
        C[k] = C[k] * (1 - back[k, None]) + tgt * back[k, None]
        vest = at(0.3, 0.47)      # the open vest shows his chest at the front; the back is all vest
        k = (arm < 0.5) & (y > j['crotch'] + 0.16) & (y <= j['neck'] - 0.02); C[k] = C[k] * (1 - back[k, None]) + vest * back[k, None]
    return np.clip(C, 0, 1)
def pack(name):
    m, jp, idx, wt, col = build(name); v = m.vertices.astype(np.float32); nrm = (m.vertex_normals * 127).round().astype(np.int8)
    c8 = (np.power(col, 2.2) * 255).round().astype(np.uint8)   # three.js reads vertex colours as linear
    si = idx.astype(np.uint8); sw = (wt * 255).round().astype(np.uint8); si = idx.astype(np.uint8); sw = (wt * 255).round().astype(np.uint8)
    fi = m.faces.astype(np.uint16 if len(v) < 65535 else np.uint32)
    parts = [v.tobytes(), nrm.tobytes(), c8.tobytes(), si.tobytes(), sw.tobytes(), fi.tobytes()]
    off, o = [], 0
    for p in parts: off.append(o); o += len(p); pad = (-o) % 4; parts[parts.index(p)] = p + b'\0' * pad; o += pad
    open(f'/tmp/rig/out/{name}.bin', 'wb').write(b''.join(parts))
    return { 'file': f'{name}.bin', 'verts': len(v), 'tris': len(fi), 'index32': fi.dtype == np.uint32, 'offsets': off,
             'bones': [{ 'name': b, 'parent': PARENT[i], 'pos': jp[b] } for i, b in enumerate(BONES)], 'height': float(v[:, 1].max()) }
if __name__ == '__main__':
    import os; os.makedirs('/tmp/rig/out', exist_ok=True)
    meta = { k: pack(k) for k in ['kid', 'runner', 'punk'] }
    json.dump(meta, open('/tmp/rig/out/characters.json', 'w'), indent=1)
    for k, mm in meta.items(): print(k, mm['verts'], 'verts', mm['tris'], 'tris', os.path.getsize(f'/tmp/rig/out/{k}.bin') // 1024, 'KB')
