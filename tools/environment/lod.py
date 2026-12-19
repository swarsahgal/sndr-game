# Lighter copies for the far distance: crowd figures in two steps down, and pillar/arch for the far bays.
# Shapes are slimmed from the game's own files; texture coordinates are the same flat front projection, recomputed.
import json, numpy as np, fast_simplification, trimesh
E = 'models/env/'; pj = json.load(open(E + 'props.json'))
def read(name):
    M = pj[name]; buf = open(E + M['file'], 'rb').read(); o = M['offsets']; n = M['verts']
    v = np.frombuffer(buf, np.float32, n * 3, o[0]).reshape(-1, 3).copy()
    paint = np.frombuffer(buf, np.uint8, n * 4, o[3]).reshape(-1, 4)
    f = np.frombuffer(buf, np.uint32 if M['index32'] else np.uint16, M['tris'] * 3, o[4]).reshape(-1, 3).astype(np.int32)
    return M, v, paint, f
def write(src, name, tris):
    M, v, paint, f = read(src)
    v2, f2 = fast_simplification.simplify(v, f, target_reduction=1 - tris / len(f))
    mm = trimesh.Trimesh(v2, f2, process=True); vv = mm.vertices.astype(np.float32); ff = mm.faces; nn = mm.vertex_normals.astype(np.float32)
    if M.get('texture'):
        lo = np.array(M['min']); sz = np.array(M['size']); uv = np.c_[(vv[:, 0] - lo[0]) / sz[0], (vv[:, 1] - lo[1]) / sz[1]].clip(0, 1)
    else: uv = np.zeros((len(vv), 2))
    col = paint[0, :3]; pt = np.c_[np.tile(col, (len(vv), 1)), np.clip((0.4 - np.abs(nn[:, 2])) / 0.3, 0, 1) * 255].astype(np.uint8)
    parts, offs, pos = [], [], 0
    for a in [vv, np.clip(np.round(nn * 127), -127, 127).astype(np.int8), np.round(uv * 65535).astype(np.uint16), pt, ff.astype(np.uint16).ravel()]:
        bt = a.tobytes(); offs.append(pos); parts.append(bt); pad = (-len(bt)) % 4; parts.append(b'\0' * pad); pos += len(bt) + pad
    open(E + name + '.bin', 'wb').write(b''.join(parts))
    pj[name] = dict(M, file=name + '.bin', verts=len(vv), tris=len(ff), index32=False, offsets=offs); print(name, len(ff))
for src, steps in [('crowd_kid', [('crowd_kid_mid', 450), ('crowd_kid_far', 140)]), ('crowd_punk', [('crowd_punk_mid', 450), ('crowd_punk_far', 140)]),
                   ('pillar', [('pillar_lo', 500)]), ('arch', [('arch_lo', 600)])]:
    for name, t in steps: write(src, name, t)
json.dump(pj, open(E + 'props.json', 'w'), indent=1)
