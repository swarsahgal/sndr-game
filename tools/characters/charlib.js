// Build a skinned character from the packed file: one shared geometry, a fresh skeleton per copy.
function charGeometry(T, meta, buf){
  const o = meta.offsets, n = meta.verts, g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(new Float32Array(buf, o[0], n * 3), 3));
  g.setAttribute('normal', new T.BufferAttribute(new Int8Array(buf, o[1], n * 3), 3, true));
  g.setAttribute('color', new T.BufferAttribute(new Uint8Array(buf, o[2], n * 3), 3, true));
  g.setAttribute('skinIndex', new T.BufferAttribute(new Uint8Array(buf, o[3], n * 4), 4));
  g.setAttribute('skinWeight', new T.BufferAttribute(new Uint8Array(buf, o[4], n * 4), 4, true));
  g.setIndex(new T.BufferAttribute(meta.index32 ? new Uint32Array(buf, o[5], meta.tris * 3) : new Uint16Array(buf, o[5], meta.tris * 3), 1));
  g.computeBoundingSphere(); return g;
}
function charInstance(T, meta, geo, mat){
  const bones = meta.bones.map(b => { const bo = new T.Bone(); bo.name = b.name; return bo; });
  meta.bones.forEach((b, i) => { const p = b.parent >= 0 ? meta.bones[b.parent].pos : [0, 0, 0]; bones[i].position.set(b.pos[0] - p[0], b.pos[1] - p[1], b.pos[2] - p[2]); if (b.parent >= 0) bones[b.parent].add(bones[i]); });
  const mesh = new T.SkinnedMesh(geo, mat); mesh.add(bones[0]); mesh.bind(new T.Skeleton(bones)); mesh.frustumCulled = false;
  const by = {}; bones.forEach(b => by[b.name] = b); return { mesh, bones: by };
}
