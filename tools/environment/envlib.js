// Environment props: one shared geometry per prop, drawn many times with InstancedMesh.
function propGeometry(T, meta, buf){
  const o = meta.offsets, n = meta.verts, g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(new Float32Array(buf, o[0], n * 3), 3));
  g.setAttribute('normal', new T.BufferAttribute(new Int8Array(buf, o[1], n * 3), 3, true));
  g.setAttribute('uv', new T.BufferAttribute(new Uint16Array(buf, o[2], n * 2), 2, true));
  g.setAttribute('paint', new T.BufferAttribute(new Uint8Array(buf, o[3], n * 4), 4, true));
  g.setIndex(new T.BufferAttribute(meta.index32 ? new Uint32Array(buf, o[4], meta.tris * 3) : new Uint16Array(buf, o[4], meta.tris * 3), 1));
  g.computeBoundingSphere(); return g;
}
// the reference render as the colour, the prop's average colour on the sides the render can't see, and an optional glow
// mask (the shard veins, the portal's rim) whose colour and strength the music drives
function propMaterial(T, map, glow, opts){
  const m = new T.MeshStandardMaterial(Object.assign({ map, roughness: 0.58, metalness: 0 }, glow ? { emissiveMap: glow, emissive: 0xffffff, emissiveIntensity: 1 } : {}, opts || {}));
  m.onBeforeCompile = sh => {
    sh.vertexShader = 'attribute vec4 paint;\nvarying vec4 vPaint;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvPaint = paint;');
    sh.fragmentShader = 'varying vec4 vPaint;\n' + sh.fragmentShader.replace('#include <map_fragment>',
      '#ifdef USE_MAP\nvec4 sampledDiffuseColor = texture2D( map, vMapUv );\ndiffuseColor.rgb *= mix( sampledDiffuseColor.rgb, vPaint.rgb, vPaint.a );\n#endif');
  };
  m.customProgramCacheKey = () => 'sndr-prop';
  return m;
}
