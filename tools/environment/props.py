# Turn the Flora props into compact game files: slimmed mesh + the reference render laid on as a front-projected texture,
# with a glow mask for the parts that light up (shard veins, the portal's inner rim).
import sys, json, struct, numpy as np, trimesh, fast_simplification
from PIL import Image
from scipy import ndimage as ndi
U = '/mnt/user-data/uploads/'; Z = '/tmp/env/zip/Stylised Dry Vines-%d.png'; OUT = '/tmp/env/out/'
P = {  # name: (model, render, triangle budget, glow, texture size, background threshold)
 'vines':        ('1fb8026d-3D_Model.glb',   1, 1500, None,   512, 28),
 'portal_ring':  ('7ad8f80a-3D_Model_1.glb', 2, 6000, 'red',  1024, 28),
 'block':        ('301ccc83-3D_Model_2.glb', 3, 600,  None,   512, 28),
 'rubble':       ('f5ee9815-3D_Model_3.glb', 4, 2000, None,   512, 28),
 'arch':         ('7a509ec6-3D_Model_8.glb', 5, 3000, None,   1024, 70),
 'pillar':       ('1224f4a8-3D_Model_4.glb', 6, 2500, None,   1024, 28),
 'shard_small':  ('1cecccb3-3D_Model_5.glb', 7, 500,  'blue', 512, 28),
 'shard_medium': ('9f2b1066-3D_Model_6.glb', 8, 700,  'blue', 512, 95),
 'shard_large':  ('66639591-3D_Model_7.glb', 9, 1000, 'blue', 512, 28),
}
BB = {'arch': (54, 816, 47, 1040), 'shard_medium': (49, 817, 425, 773)}
def image(idx, thr):
    im = np.asarray(Image.open(Z % idx).convert('RGB')).astype(np.float32)
    border = np.r_[im[0], im[-1], im[:, 0], im[:, -1]]; bg = np.median(border, 0)
    diff = np.sqrt(((im - bg) ** 2).sum(2))
    lab, _ = ndi.label(diff < thr); edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    fg = ndi.binary_opening(~np.isin(lab, list(edge)), iterations=2)
    lab2, n = ndi.label(fg); sizes = ndi.sum(fg, lab2, range(1, n + 1)); fg = lab2 == (np.argmax(sizes) + 1)
    ys, xs = np.where(fg)
    core = ndi.binary_erosion(fg, iterations=2)
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    return im[iy, ix] / 255.0, (xs.min(), xs.max(), ys.min(), ys.max()), fg, im / 255.0
def glowmask(img, kind):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]; mx = img.max(2); mn = img.min(2); sat = (mx - mn) / (mx + 1e-4)
    if kind == 'blue': m = np.clip((mx - 0.55) / 0.35, 0, 1) * np.clip((b - r * 0.6 - g) / 0.3, 0, 1) * np.clip((sat - 0.2) / 0.3, 0, 1)
    else: m = np.clip((r - 0.45) / 0.35, 0, 1) * np.clip((r - g - 0.3) / 0.3, 0, 1)
    return np.clip(ndi.gaussian_filter(m, 1.2) * 1.4, 0, 1)
def build(name):
    glb, idx, budget, glow, tsz, thr = P[name]
    s = trimesh.load(U + glb); m = list(s.geometry.values())[0] if hasattr(s, 'geometry') else s
    v = m.vertices - [m.bounds[:, 0].mean(), m.bounds[0, 1], m.bounds[:, 2].mean()]   # centred in x and z, standing on y = 0
    f = m.faces
    if budget < len(f):
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - budget / len(f))
    mm = trimesh.Trimesh(v, f, process=True); trimesh.repair.fix_normals(mm)
    v, f, n = mm.vertices.astype(np.float32), mm.faces, mm.vertex_normals.astype(np.float32)
    filled, (x0, x1, y0, y1), fg, raw = image(idx, thr)
    if name in BB:   # dark renders with a glow round them: outline found from edges instead, and no background fill
        x0, x1, y0, y1 = BB[name]; filled = raw; fg = np.zeros(fg.shape, bool); fg[y0:y1 + 1, x0:x1 + 1] = raw[y0:y1 + 1, x0:x1 + 1].max(2) > 0.18
    # crop to the object, then lay the image on from the front: image left/right = -x/+x, top/bottom = top/bottom
    crop = filled[y0:y1 + 1, x0:x1 + 1]; craw = raw[y0:y1 + 1, x0:x1 + 1]
    h, w = crop.shape[:2]; sc = tsz / max(h, w); tw, th = max(8, round(w * sc / 4) * 4), max(8, round(h * sc / 4) * 4)
    Image.fromarray((crop * 255).astype(np.uint8)).resize((tw, th), Image.LANCZOS).save(OUT + name + '.jpg', quality=88)
    lo, hi = v.min(0), v.max(0)
    uv = np.c_[(v[:, 0] - lo[0]) / (hi[0] - lo[0]), (v[:, 1] - lo[1]) / (hi[1] - lo[1])].clip(0, 1)
    # sides that the front picture can't colour well get the object's average colour instead
    avg = np.median(crop[fg[y0:y1 + 1, x0:x1 + 1]], 0)
    mix = np.clip((0.4 - np.abs(n[:, 2])) / 0.3, 0, 1)
    paint = np.c_[np.tile(avg ** 2.2, (len(v), 1)), mix]
    if glow:
        gm = glowmask(craw, glow); gw = 256 if tsz <= 512 else 512
        Image.fromarray((gm * 255).astype(np.uint8)).resize((round(gw * tw / max(tw, th)), round(gw * th / max(tw, th))), Image.BILINEAR).save(OUT + name + '_glow.jpg', quality=85)
    parts, offs, pos = [], [], 0
    def add(a):
        nonlocal pos; b = a.tobytes(); offs.append(pos); parts.append(b); pad = (-len(b)) % 4; parts.append(b'\0' * pad); pos += len(b) + pad
    add(v.astype(np.float32)); add(np.clip(np.round(n * 127), -127, 127).astype(np.int8))
    add(np.round(uv * 65535).astype(np.uint16)); add(np.clip(np.round(paint * 255), 0, 255).astype(np.uint8))
    i32 = len(v) > 65535; add(f.astype(np.uint32 if i32 else np.uint16).ravel())
    open(OUT + name + '.bin', 'wb').write(b''.join(parts))
    return {'file': name + '.bin', 'verts': len(v), 'tris': len(f), 'index32': i32, 'offsets': offs, 'texture': name + '.jpg',
            'glow': name + '_glow.jpg' if glow else None, 'size': [round(float(x), 4) for x in (hi - lo)], 'min': [round(float(x), 4) for x in lo],
            'bbox': [int(x0), int(x1), int(y0), int(y1)]}
meta = {k: build(k) for k in P}
json.dump(meta, open(OUT + 'props.json', 'w'), indent=1)
for k, x in meta.items(): print(k, x['tris'], x['size'], x['bbox'])
