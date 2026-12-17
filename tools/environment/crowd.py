# Light posed copies of the kid and punk for the side crowd: pose baked in (kid waving one hand up, punk arms out),
# slimmed to a small triangle budget, no colours (the game tints them one colour each)
import json, numpy as np, fast_simplification, trimesh
from scipy.spatial.transform import Rotation as Rot
M = '/home/claude/sndr-game/models/'; OUT = '/home/claude/sndr-game/models/env/'
meta = json.load(open(M + 'characters.json'))
POSE = { 'kid':  {'upperArm.L': -0.3, 'upperArm.R': 0.3, 'foreArm.L': -0.1, 'foreArm.R': 0.1},     # arms down at their sides
         'punk': {'upperArm.L': -0.25, 'upperArm.R': 0.25, 'foreArm.L': -0.1, 'foreArm.R': 0.1} }
def load(name):
    m = meta[name]['lo']; buf = open(M + m['file'], 'rb').read(); o = m['offsets']; n = m['verts']
    pos = np.frombuffer(buf, np.float32, n * 3, o[0]).reshape(-1, 3)
    si = np.frombuffer(buf, np.uint8, n * 4, o[4]).reshape(-1, 4); sw = np.frombuffer(buf, np.uint8, n * 4, o[5]).reshape(-1, 4) / 255.0
    idx = np.frombuffer(buf, np.uint32 if m['index32'] else np.uint16, m['tris'] * 3, o[6]).reshape(-1, 3)
    return pos, si, sw, idx
def pose(name, pos, si, sw):
    bones = meta[name]['bones']; W = []
    for i, b in enumerate(bones):   # world matrix of each bone with the pose's rotation about z
        L = np.eye(4); par = b['parent']; pp = np.array(bones[par]['pos']) if par >= 0 else np.zeros(3)
        L[:3, 3] = np.array(b['pos']) - pp; L[:3, :3] = Rot.from_euler('z', POSE[name].get(b['name'], 0)).as_matrix()
        W.append((W[par] if par >= 0 else np.eye(4)) @ L)
    S = [W[i] @ np.linalg.inv(np.r_[np.c_[np.eye(3), np.array(b['pos'])], [[0, 0, 0, 1]]]) for i, b in enumerate(bones)]
    S = np.array(S); h = np.c_[pos, np.ones(len(pos))]; out = np.zeros_like(pos)
    for k in range(4): out += sw[:, k:k + 1] * np.einsum('nij,nj->ni', S[si[:, k]], h)[:, :3]
    return out
for name, budget in [('kid', 1600), ('punk', 1600)]:
    pos, si, sw, idx = load(name); v = pose(name, pos, si, sw).astype(np.float32)
    v2, f2 = fast_simplification.simplify(v, idx.astype(np.int32), target_reduction=1 - budget / len(idx))
    mm = trimesh.Trimesh(v2, f2, process=True); n = mm.vertex_normals.astype(np.float32); v2 = mm.vertices.astype(np.float32); f2 = mm.faces
    parts, offs, p = [], [], 0
    def add(a):
        global p; b = a.tobytes(); offs.append(p); parts.append(b); pad = (-len(b)) % 4; parts.append(b'\0' * pad); p += len(b) + pad
    p = 0; add(v2); add(np.clip(np.round(n * 127), -127, 127).astype(np.int8)); add(np.zeros((len(v2), 2), np.uint16)); add(np.zeros((len(v2), 4), np.uint8)); add(f2.astype(np.uint16).ravel())
    open(OUT + 'crowd_' + name + '.bin', 'wb').write(b''.join(parts))
    pj = json.load(open(OUT + 'props.json')); pj['crowd_' + name] = {'file': 'crowd_' + name + '.bin', 'verts': len(v2), 'tris': len(f2), 'index32': False, 'offsets': offs, 'texture': None, 'glow': None,
        'size': [round(float(x), 3) for x in v2.max(0) - v2.min(0)], 'min': [round(float(x), 3) for x in v2.min(0)]}
    json.dump(pj, open(OUT + 'props.json', 'w'), indent=1); print(name, len(f2), pj['crowd_' + name]['size'])
