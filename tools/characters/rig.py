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
def build(name, budget=None):
    m, H = load(name, budget); j = J[name]; v = m.vertices; n = m.vertex_normals; N = len(v)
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
    uv, back, mix = paint(name, v, n, j, armness, legness, headness)
    return m, jp, idx, wt, uv, back, mix
def hexc(h): return np.array([(h >> 16) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255])
from concept import load as concept
def bilinear(img, u, v):
    h, w, _ = img.shape; u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001); x0 = u.astype(int); y0 = v.astype(int); fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    return (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy
def paint(name, v, n, j, arm, leg, head):
    # the concept image becomes the texture, projected from the front: every vertex gets the image position in front of it.
    # Clothes look the same front and back, so that works all round; the back of the head (and the kid's backpack, the
    # jacket and vest backs) get a painted colour instead, blended in by how much the surface faces away
    img, (l, r, t, b), _ = concept(name); hpx, wpx, _ = img.shape
    x, y, z = v[:, 0], v[:, 1], v[:, 2]; ax = np.abs(x); H = y.max()
    u = l + (x.max() - x) / (x.max() - x.min()) * (r - l)      # image left = the character's right = +x here
    vv = b - (y / H) * (b - t)
    uv = np.c_[u / (wpx - 1), 1 - vv / (hpx - 1)]
    at = lambda fx, fy: bilinear(img, np.array([l + fx * (r - l)]), np.array([t + fy * (b - t)]))[0]
    backness = np.clip((n[:, 2] + 0.15) / 0.4, 0, 1)
    back = np.zeros((len(v), 3)); mix = np.zeros(len(v))
    def put(k, col): back[k] = col if np.ndim(col) == 1 else col[k]; mix[k] = np.maximum(mix[k], backness[k])
    if name == 'kid':
        put(y > j['neck'] + 0.02, at(0.5, 0.03))
        put((z > 0.1) & (y > j['waist'] - 0.14) & (y < j['shoulderY'] + 0.02) & (ax < 0.24) & (arm < 0.5), np.array([0.55, 0.56, 0.6]))
    elif name == 'runner':
        put(y > j['neck'] + 0.02, at(0.5, 0.04))
        put((arm < 0.5) & (y > j['waist'] - 0.16) & (y <= j['neck'] + 0.02), at(0.22, 0.47))
    else:
        tgt = np.where(((y > j['neck'] + 0.32) | ((y > j['neck'] + 0.24) & (ax < 0.07)))[:, None], at(0.5, 0.06), at(0.5, 0.3))
        put(y > j['neck'] + 0.02, tgt)
        put((arm < 0.5) & (y > j['crotch'] + 0.16) & (y <= j['neck'] - 0.02), at(0.3, 0.47))
    return uv, back, mix
def pack(name, tag, budget):
    m, jp, idx, wt, uv, back, mix = build(name, budget); v = m.vertices.astype(np.float32); nrm = (m.vertex_normals * 127).round().astype(np.int8)
    uv16 = (np.clip(uv, 0, 1) * 65535).round().astype(np.uint16)
    p8 = np.c_[(np.power(np.clip(back, 0, 1), 2.2) * 255).round(), (mix * 255).round()].astype(np.uint8)   # linear colour + blend
    si = idx.astype(np.uint8); sw = (wt * 255).round().astype(np.uint8)
    fi = m.faces.astype(np.uint16 if len(v) < 65535 else np.uint32)
    parts = [v.tobytes(), nrm.tobytes(), uv16.tobytes(), p8.tobytes(), si.tobytes(), sw.tobytes(), fi.tobytes()]
    out, off, o = b'', [], 0
    for p in parts:
        p = p + b'\0' * ((-len(p)) % 4); off.append(o); out += p; o += len(p)
    open(f'/tmp/rig/out/{name}_{tag}.bin', 'wb').write(out)
    return { 'file': f'{name}_{tag}.bin', 'verts': len(v), 'tris': len(fi), 'index32': fi.dtype == np.uint32, 'offsets': off }, jp
def texture(name):
    from PIL import Image
    img, _, _ = concept(name)   # background filled with the nearest character colour, so edges never pick up grey
    Image.fromarray((img * 255).astype(np.uint8)).save(f'/tmp/rig/out/{name}.jpg', quality=90)
if __name__ == '__main__':
    import os; os.makedirs('/tmp/rig/out', exist_ok=True)
    for f in os.listdir('/tmp/rig/out'): os.remove('/tmp/rig/out/' + f)
    meta = {}
    for k, lo in [('kid', 12000), ('punk', 12000), ('runner', None)]:
        hi, jp = pack(k, 'hi', None); e = { 'hi': hi, 'texture': f'{k}.jpg', 'bones': [{ 'name': b, 'parent': PARENT[i], 'pos': jp[b] } for i, b in enumerate(BONES)] }
        if lo: e['lo'] = pack(k, 'lo', lo)[0]
        texture(k); meta[k] = e
    json.dump(meta, open('/tmp/rig/out/characters.json', 'w'), indent=1)
    for f in sorted(os.listdir('/tmp/rig/out')): print(f, os.path.getsize('/tmp/rig/out/' + f) // 1024, 'KB')
    for k in meta: print(k, meta[k]['hi']['tris'], 'tris', meta[k].get('lo', {}).get('tris'))
