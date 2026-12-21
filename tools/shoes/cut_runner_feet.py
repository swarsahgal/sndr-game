# Take the runner's old sneakers off its mesh: drop every triangle that sits wholly below the cut height on a leg.
# The trouser cuff stays; the new shoe's collar sits over the cut.
import json, sys, numpy as np
CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.205
meta = json.load(open('models/characters.json')); M = meta['runner']['hi']
buf = open('models/' + M['file'], 'rb').read(); o = M['offsets']; n = M['verts']
pos = np.frombuffer(buf, np.float32, n * 3, o[0]).reshape(-1, 3)
dt = np.uint32 if M['index32'] else np.uint16
idx = np.frombuffer(buf, dt, M['tris'] * 3, o[6]).reshape(-1, 3)
p = pos[idx]; foot = (p[:, :, 1] < CUT).all(1) & (np.abs(p[:, :, 0]) > 0.03).all(1)
keep = idx[~foot]; print('removed', int(foot.sum()), 'of', len(idx), 'triangles')
open('models/' + M['file'], 'wb').write(buf[:o[6]] + keep.astype(dt).tobytes())
M['tris'] = int(len(keep)); json.dump(meta, open('models/characters.json', 'w'), indent=1)
