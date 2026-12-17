# Normalise each model (feet on the ground, facing -z like the game's characters, set height), lighten it, and find its joints.
import trimesh, numpy as np, fast_simplification, json, sys
SPEC = {   # file, game height in metres, triangle budget
  'kid':    ('/tmp/models/a.glb', 1.62, 9000),
  'runner': ('/tmp/models/b.glb', 1.78, 22000),
  'punk':   ('/tmp/models/punk.glb', 1.85, 9000),
}
def load(name, budget='default'):
    f, H, b0 = SPEC[name]; budget = b0 if budget == 'default' else budget
    m = trimesh.load(f, force='mesh'); v = m.vertices.copy()
    v[:, 0] *= -1; v[:, 2] *= -1               # turn 180 degrees: the model faced +z, the game wants -z
    v -= [ (v[:,0].max()+v[:,0].min())/2, v[:,1].min(), (v[:,2].max()+v[:,2].min())/2 ]
    v *= H / v[:,1].max()
    if budget is None or budget >= len(m.faces): vs, fs = v, m.faces
    else: vs, fs = fast_simplification.simplify(v.astype(np.float32), m.faces.astype(np.int32), target_reduction=1 - budget / len(m.faces))
    m2 = trimesh.Trimesh(vs, fs, process=True); trimesh.repair.fix_normals(m2)
    return m2, H
def blobs(xs, gap):
    xs = np.sort(xs); cuts = np.where(np.diff(xs) > gap)[0]
    return [(a, b) for a, b in zip(np.r_[xs[0], xs[cuts + 1]], np.r_[xs[cuts], xs[-1]])]
def slices(m, H, ys):
    out = []
    for y in ys:
        sec = m.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
        if sec is None: out.append([]); continue
        pl, _ = sec.to_2D(to_2D=np.array([[1,0,0,0],[0,0,1,0],[0,1,0,-y],[0,0,0,1]], float))   # x stays x
        polys = [p for p in pl.polygons_full if p.area > (0.004 * H) ** 2]
        out.append(sorted([(p.bounds[0], p.bounds[2]) for p in polys]))
    return out
def merge(b):   # outer outlines can nest (hood inside face etc.): merge overlapping x-ranges
    r = []
    for a0, a1 in sorted(b):
        if r and a0 <= r[-1][1]: r[-1] = (r[-1][0], max(r[-1][1], a1))
        else: r.append((a0, a1))
    return r
def landmarks(m, H):
    v = m.vertices; out = {'H': H, 'top': float(v[:,1].max())}
    ys = np.linspace(0.02 * H, 0.95 * H, 140); n = [merge(b) for b in slices(m, H, ys)]
    cnt = np.array([len(b) for b in n])
    i = 0
    while i < len(ys) and cnt[i] < 2: i += 1
    while i < len(ys) and cnt[i] == 2: i += 1
    out['crotch'] = float(ys[max(0, i - 1)])
    arm = [k for k in range(len(ys)) if cnt[k] >= 3 and ys[k] > out['crotch']]
    out['hand'] = float(ys[arm[0]]) if arm else out['crotch'] + 0.1 * H
    out['armpit'] = float(ys[arm[-1]]) if arm else out['crotch'] + 0.3 * H
    k = arm[-1] if arm else int(np.searchsorted(ys, out['armpit']))
    mid = min(n[k], key=lambda ab: abs((ab[0] + ab[1]) / 2)); out['torsoHalf'] = float(max(abs(mid[0]), abs(mid[1])))
    if arm: out['handX'] = float(max(abs(n[arm[0]][0][0]), abs(n[arm[0]][-1][1])))
    best, by = 1e9, out['armpit']
    for y, b in zip(ys, n):
        if out['armpit'] < y < 0.9 * H and b:
            w = max(bb[1] for bb in b) - min(bb[0] for bb in b)
            if w < best: best, by = w, y
    out['neck'] = float(by); out['counts'] = ''.join(str(min(c, 9)) for c in cnt)
    return out
if __name__ == '__main__':
    for name in SPEC:
        m, H = load(name); lm = landmarks(m, H)
        print(name, len(m.faces), {k: (round(v, 3) if not isinstance(v, str) else v) for k, v in lm.items()})
