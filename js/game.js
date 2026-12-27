// ---------- GLB (binary glTF 2.0) loader, hand-written ----------
// three.js core has no GLTFLoader, and we cannot fetch one: the game is one file,
// offline. This reads the container and builds static meshes straight into three.
// Supported: GLB v2, one or more buffers, accessors (VEC3/VEC2/SCALAR; float,
// ushort, uint, ubyte), interleaved or tight bufferViews, node TRS or matrix,
// pbrMetallicRoughness baseColorFactor and baseColorTexture (PNG/JPEG from the bin
// chunk as a blob URL, which never touches the network).
// Not supported yet: skinning/animation, morph targets, sparse accessors, Draco.
function _glbB64ToBuf(b64){
  const bin = atob(b64), n = bin.length, u8 = new Uint8Array(n);
  for(let i=0;i<n;i++) u8[i] = bin.charCodeAt(i);
  return u8.buffer;
}
function _glbParse(buf){
  const dv = new DataView(buf);
  if(dv.getUint32(0,true) !== 0x46546C67) throw new Error('not a GLB');
  const ver = dv.getUint32(4,true); if(ver !== 2) throw new Error('GLB v'+ver+' unsupported');
  let off = 12, json = null, bin = null;
  while(off < dv.getUint32(8,true)){
    const len = dv.getUint32(off,true), type = dv.getUint32(off+4,true);
    const body = buf.slice(off+8, off+8+len);
    if(type === 0x4E4F534A) json = JSON.parse(new TextDecoder().decode(new Uint8Array(body)));
    else if(type === 0x004E4942) bin = body;
    off += 8 + len;
  }
  if(!json) throw new Error('GLB without JSON chunk');
  return {json, bin};
}
const _GLB_CT = {5120:[Int8Array,1],5121:[Uint8Array,1],5122:[Int16Array,2],5123:[Uint16Array,2],5125:[Uint32Array,4],5126:[Float32Array,4]};
const _GLB_NC = {SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16};
function _glbAccessor(g, bin, i){
  const a = g.accessors[i], bv = g.bufferViews[a.bufferView];
  const [Arr, sz] = _GLB_CT[a.componentType], nc = _GLB_NC[a.type];
  const base = (bv.byteOffset||0) + (a.byteOffset||0);
  const stride = bv.byteStride || 0;
  const out = new Arr(a.count*nc);
  if(!stride || stride === nc*sz){
    out.set(new Arr(bin, base, a.count*nc));
  } else {
    const dv = new DataView(bin);
    for(let v=0; v<a.count; v++) for(let c=0; c<nc; c++){
      const o = base + v*stride + c*sz;
      let val;
      if(a.componentType===5126) val = dv.getFloat32(o,true);
      else if(a.componentType===5123) val = dv.getUint16(o,true);
      else if(a.componentType===5125) val = dv.getUint32(o,true);
      else if(a.componentType===5121) val = dv.getUint8(o);
      else if(a.componentType===5122) val = dv.getInt16(o,true);
      else val = dv.getInt8(o);
      out[v*nc+c] = val;
    }
  }
  return out;
}
function _glbTexture(g, bin, texIndex, cache, texMap){
  if(texIndex === undefined || texIndex === null) return null;
  if(cache[texIndex]) return cache[texIndex];
  const tex = g.textures[texIndex];
  const img = g.images[tex.source];
  let url = null;
  if(img.bufferView !== undefined){
    const bv = g.bufferViews[img.bufferView];
    const bytes = new Uint8Array(bin, bv.byteOffset||0, bv.byteLength);
    url = URL.createObjectURL(new Blob([bytes], {type: img.mimeType || 'image/png'}));
  } else if(img.uri){
    if(img.uri.slice(0,5) === 'data:'){ url = img.uri; }
    else if(texMap){
      // a GLB that points at a sibling file: the build inlined that file, so look it up
      const base = img.uri.split('/').pop();
      url = texMap[base] || texMap[img.uri] || null;
      if(!url) console.warn('glb: texture not inlined:', img.uri);
    }
  }
  if(!url) return null;
  const t = new THREE.TextureLoader().load(url);
  t.flipY = false; t.encoding = THREE.sRGBEncoding;
  t.anisotropy = 1; t.minFilter = THREE.LinearMipmapLinearFilter;
  cache[texIndex] = t;
  return t;
}
function _glbGeo(g, bin, prim, mat){
  const geo = new THREE.BufferGeometry();
  const at = prim.attributes || {};
  if(at.POSITION !== undefined){
    geo.setAttribute('position', new THREE.BufferAttribute(_glbAccessor(g,bin,at.POSITION), 3));
  }
  if(at.NORMAL !== undefined){
    geo.setAttribute('normal', new THREE.BufferAttribute(_glbAccessor(g,bin,at.NORMAL), 3));
  }
  if(at.TEXCOORD_0 !== undefined){
    geo.setAttribute('uv', new THREE.BufferAttribute(_glbAccessor(g,bin,at.TEXCOORD_0), 2));
  }
  if(at.TEXCOORD_1 !== undefined){
    geo.setAttribute('uv2', new THREE.BufferAttribute(_glbAccessor(g,bin,at.TEXCOORD_1), 2));
  }
  if(at.COLOR_0 !== undefined){
    const ca = g.accessors[at.COLOR_0];
    const arr = _glbAccessor(g,bin,at.COLOR_0);
    const n = _GLB_NC[ca.type];
    const f = new Float32Array(arr.length);
    const scale = (ca.componentType === 5126) ? 1 : (ca.componentType === 5123 ? 1/65535 : 1/255);
    for(let i=0;i<arr.length;i++) f[i] = arr[i]*scale;
    geo.setAttribute('color', new THREE.BufferAttribute(f, n));
  }
  // skinning: four influences, joint indices raw, weights normalised to 0..1
  if(at.JOINTS_0 !== undefined){
    const ja = g.accessors[at.JOINTS_0];
    const arr = _glbAccessor(g,bin,at.JOINTS_0);
    const n = _GLB_NC[ja.type];
    const f = new Float32Array(arr.length);
    for(let i=0;i<arr.length;i++) f[i] = arr[i];
    geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(f, n));
  }
  if(at.WEIGHTS_0 !== undefined){
    const wa = g.accessors[at.WEIGHTS_0];
    const arr = _glbAccessor(g,bin,at.WEIGHTS_0);
    const n = _GLB_NC[wa.type];
    const f = new Float32Array(arr.length);
    const scale = (wa.componentType === 5126) ? 1 : (wa.componentType === 5123 ? 1/65535 : 1/255);
    for(let i=0;i<arr.length;i++) f[i] = arr[i]*scale;
    // a stray set of weights that does not sum to 1 makes the mesh shrink; fix it
    for(let v=0; v<f.length; v+=n){
      let sum=0; for(let c=0;c<n;c++) sum+=f[v+c];
      if(sum > 1e-5 && Math.abs(sum-1) > 1e-3) for(let c=0;c<n;c++) f[v+c]/=sum;
    }
    geo.setAttribute('skinWeight', new THREE.BufferAttribute(f, n));
  }
  if(prim.indices !== undefined){
    geo.setIndex(new THREE.BufferAttribute(_glbAccessor(g,bin,prim.indices), 1));
  }
  if(!geo.attributes.normal) geo.computeVertexNormals();
  return geo;
}
function buildGLB(buf, opts){
  opts = opts || {};
  const {json:g, bin} = _glbParse(buf);
  const root = new THREE.Group();
  const texCache = {}, matCache = {};
  const matFor = (mi)=>{
    if(mi === undefined) mi = -1;
    if(matCache[mi]) return matCache[mi];
    const m = (mi >= 0 && g.materials) ? g.materials[mi] : {};
    const p = (m.pbrMetallicRoughness) || {};
    const col = p.baseColorFactor || [1,1,1,1];
    const tex = p.baseColorTexture ? _glbTexture(g, bin, p.baseColorTexture.index, texCache, opts.textures) : null;
    const mat = new THREE.MeshStandardMaterial({
      roughness: 0.85, metalness: 0.0,
      color: new THREE.Color(col[0], col[1], col[2]),
      map: tex || null,
      transparent: (col[3] !== undefined && col[3] < 1) || m.alphaMode === 'BLEND',
      side: (m.doubleSided ? THREE.DoubleSide : THREE.FrontSide),
      flatShading: !!opts.flatShading
    });
    if(m.alphaMode === 'MASK'){ mat.alphaTest = (m.alphaCutoff !== undefined ? m.alphaCutoff : 0.5); }
    mat.name = m.name || ('glb_mat_'+mi);
    matCache[mi] = mat;
    return mat;
  };
  // --- node graph: joints become Bones, everything else a Group ---
  const nodes = g.nodes || [];
  const jointSet = new Set();
  (g.skins||[]).forEach(sk=>(sk.joints||[]).forEach(j=>jointSet.add(j)));
  const objs = new Array(nodes.length);
  const usedNames = {};
  const uniq = (nm, i)=>{
    nm = nm || ('node_'+i);
    if(usedNames[nm] !== undefined){ usedNames[nm]++; nm = nm+'_'+usedNames[nm]; }
    else usedNames[nm] = 0;
    return nm;
  };
  for(let i=0;i<nodes.length;i++){
    const nd = nodes[i];
    const o = jointSet.has(i) ? new THREE.Bone() : new THREE.Group();
    o.name = uniq(nd.name, i);
    if(nd.matrix){ o.applyMatrix4(new THREE.Matrix4().fromArray(nd.matrix)); }
    else {
      if(nd.translation) o.position.fromArray(nd.translation);
      if(nd.rotation) o.quaternion.fromArray(nd.rotation);
      if(nd.scale) o.scale.fromArray(nd.scale);
    }
    objs[i] = o;
  }
  for(let i=0;i<nodes.length;i++){
    (nodes[i].children||[]).forEach(c=>{ if(objs[c]) objs[i].add(objs[c]); });
  }
  // --- skins ---
  const skins = (g.skins||[]).map(sk=>{
    const bones = (sk.joints||[]).map(j=>objs[j]);
    let inv = null;
    if(sk.inverseBindMatrices !== undefined){
      const arr = _glbAccessor(g, bin, sk.inverseBindMatrices);
      inv = [];
      for(let i=0;i<bones.length;i++) inv.push(new THREE.Matrix4().fromArray(arr, i*16));
    }
    return new THREE.Skeleton(bones, inv);
  });
  // --- meshes on their nodes ---
  let skinnedCount = 0, meshCount = 0;
  for(let i=0;i<nodes.length;i++){
    const nd = nodes[i];
    if(nd.mesh === undefined) continue;
    const prims = g.meshes[nd.mesh].primitives || [];
    for(const prim of prims){
      const mat0 = matFor(prim.material);
      const geo = _glbGeo(g, bin, prim, mat0);
      // VERTEX COLOURS. The material this loader builds never asked for them, so every COLOR_0
      // model rendered white. If the geometry carries a colour attribute, clone the material and
      // turn vertexColors on. glTF stores these linear, which is what three multiplies them as.
      let mat = mat0;
      if(geo.attributes.color && !mat0.vertexColors){
        mat = mat0.clone(); mat.vertexColors = true;
      }
      if(nd.skin !== undefined && geo.attributes.skinIndex && skins[nd.skin]){
        const sm = new THREE.SkinnedMesh(geo, mat);
        sm.castShadow = true; sm.receiveShadow = true;
        // glTF says a skinned mesh node's own transform is ignored; the bones place it
        sm.bind(skins[nd.skin], new THREE.Matrix4());
        // cull skinned meshes too, or every animal in the world is drawn every frame.
        // the sphere is padded because the pose can reach outside the bind pose
        geo.computeBoundingSphere();
        if(geo.boundingSphere) geo.boundingSphere.radius *= 1.6;
        sm.frustumCulled = true;
        sm.name = objs[i].name + '_skinned';
        root.add(sm);
        skinnedCount++;
      } else {
        const me = new THREE.Mesh(geo, mat);
        me.castShadow = true; me.receiveShadow = true;
        objs[i].add(me);
        meshCount++;
      }
    }
  }
  // attach the node roots that have no parent
  const childSet = new Set();
  nodes.forEach(nd=>(nd.children||[]).forEach(c=>childSet.add(c)));
  for(let i=0;i<nodes.length;i++) if(!childSet.has(i)) root.add(objs[i]);
  // --- animation clips ---
  const clips = [];
  for(const anim of (g.animations||[])){
    const tracks = [];
    for(const ch of (anim.channels||[])){
      const sm = anim.samplers[ch.sampler];
      if(!sm) continue;
      const times = Float32Array.from(_glbAccessor(g, bin, sm.input));
      let vals = _glbAccessor(g, bin, sm.output);
      const node = objs[ch.target.node];
      const name = node ? node.name : ('node_'+ch.target.node);
      const path = ch.target.path;
      let interp = sm.interpolation || 'LINEAR';
      if(interp === 'CUBICSPLINE'){
        // glTF stores in-tangent, value, out-tangent per key: keep the value
        const nc = (path === 'rotation') ? 4 : 3;
        const n = Math.floor(vals.length / (3*nc));
        const out = new Float32Array(n*nc);
        for(let k=0;k<n;k++) for(let c=0;c<nc;c++) out[k*nc+c] = vals[(k*3+1)*nc+c];
        vals = out;
      }
      let tr = null;
      if(path === 'rotation') tr = new THREE.QuaternionKeyframeTrack(name+'.quaternion', times, vals);
      else if(path === 'translation') tr = new THREE.VectorKeyframeTrack(name+'.position', times, vals);
      else if(path === 'scale') tr = new THREE.VectorKeyframeTrack(name+'.scale', times, vals);
      else continue;
      tr.setInterpolation(interp === 'STEP' ? THREE.InterpolateDiscrete
                        : interp === 'CUBICSPLINE' ? THREE.InterpolateSmooth
                        : THREE.InterpolateLinear);
      tracks.push(tr);
    }
    if(!tracks.length) continue;
    let dur = 0;
    for(const t of tracks){ const last = t.times[t.times.length-1]; if(last > dur) dur = last; }
    const clip = new THREE.AnimationClip(anim.name || ('clip'+clips.length), dur, tracks);
    clips.push(clip);
  }
  root.userData.glbClips = clips;
  root.userData.glbInfo = {skinned:skinnedCount, meshes:meshCount, bones:jointSet.size, clips:clips.length};
  return root;
}
function glbFromBase64(b64, opts){ return buildGLB(_glbB64ToBuf(b64), opts); }

// ---------- clip control ----------
// play by name, loop, set time, cross-fade. One animator per loaded model; the game
// loop ticks every animator it has been given.
const GLB_ANIMATORS = [];
function glbAnimator(root){
  const mixer = new THREE.AnimationMixer(root);
  const clips = {};
  for(const c of (root.userData.glbClips||[])) clips[c.name] = c;
  const actions = {};
  const api = {
    root, mixer, clips,
    names(){ return Object.keys(clips); },
    action(name){
      if(actions[name]) return actions[name];
      const c = clips[name];
      if(!c) return null;
      const a = mixer.clipAction(c);
      actions[name] = a;
      return a;
    },
    play(name, o){
      o = o || {};
      const a = api.action(name);
      if(!a) return null;
      a.reset();
      a.setLoop(o.loop === false ? THREE.LoopOnce : THREE.LoopRepeat, o.loop === false ? 1 : Infinity);
      a.clampWhenFinished = !!o.clamp;
      a.timeScale = (o.timeScale === undefined ? 1 : o.timeScale);
      if(o.time !== undefined) a.time = o.time;
      a.enabled = true;
      a.setEffectiveWeight(1);
      a.play();
      if(o.fade) a.fadeIn(o.fade);
      return a;
    },
    crossfade(fromName, toName, dur){
      const from = api.action(fromName), to = api.action(toName);
      if(!to) return null;
      if(!from){ return api.play(toName, {}); }
      to.reset(); to.enabled = true; to.setEffectiveWeight(1); to.setLoop(THREE.LoopRepeat, Infinity); to.play();
      from.crossFadeTo(to, dur || 0.25, false);
      return to;
    },
    setTime(name, t){
      const a = api.action(name);
      if(!a) return;
      a.paused = true; a.time = t; a.setEffectiveWeight(1); a.play();
      mixer.update(0);
    },
    update(dt){ mixer.update(dt); },
    stopAll(){ mixer.stopAllAction(); }
  };
  GLB_ANIMATORS.push(api);
  return api;
}
// nothing past this needs its skeleton moving: the far animals are a few pixels tall and
// 23 of the 37 rigs sat outside it at spawn. Their last pose is kept, so a rig that walks
// back into range picks up where it left off.
const ANIM_CULL = 62;
// SKINNED COST: stopping the mixer past 62 m was not enough - the meshes still rendered as
// SkinnedMesh, so every vertex was skinned and the bone texture uploaded every frame. The
// research measured 37 skinned meshes, 162,720 triangles, about half the scene pass, with not
// one of them inside 30 m. Past STATIC_CULL the rig is swapped for a static mesh baked from
// its current pose: identical pixels at that distance, no skinning, no bone upload.
const STATIC_CULL = 45;
function _bakeStatic(root){
  const list = [];
  root.traverse(o=>{ if(o.isSkinnedMesh) list.push(o); });
  for(const sm of list){
    if(!sm.userData._static){
      let ok = false;
      try{
        const g = sm.geometry.clone();
        const pos = g.attributes.position;
        const v = new THREE.Vector3();
        if(typeof sm.boneTransform === 'function'){
          for(let i=0;i<pos.count;i++){ v.fromBufferAttribute(pos, i); sm.boneTransform(i, v); pos.setXYZ(i, v.x, v.y, v.z); }
          pos.needsUpdate = true;
          ok = true;
        }
        g.deleteAttribute('skinIndex'); g.deleteAttribute('skinWeight');
        const m = new THREE.Mesh(g, sm.material);
        m.castShadow = sm.castShadow; m.receiveShadow = sm.receiveShadow;
        m.frustumCulled = true;
        m.name = sm.name + '_static';
        sm.parent.add(m);
        sm.userData._static = m;
      }catch(e){ window.__bakeErr = String(e).slice(0,90); }
      if(!sm.userData._static) return false;
      if(!ok) return false;
    }
    sm.userData._static.visible = true;
    sm.visible = false;
  }
  return true;
}
function _unbakeStatic(root){
  root.traverse(o=>{ if(o.isSkinnedMesh){ if(o.userData._static) o.userData._static.visible = false; o.visible = true; } });
}
const _animPos = new THREE.Vector3();
function _glbTickAnimators(dt){
  const px = (typeof player !== 'undefined') ? player.x : 0;
  const pz = (typeof player !== 'undefined') ? player.z : 0;
  let skipped = 0;
  for(let i=0;i<GLB_ANIMATORS.length;i++){
    const api = GLB_ANIMATORS[i];
    const root = api.root;
    if(root && root.getWorldPosition){
      root.getWorldPosition(_animPos);
      const dx = _animPos.x - px, dz = _animPos.z - pz;
      const d2 = dx*dx + dz*dz;
      // past the distance the rig is drawn as a baked static mesh; inside it, back to skinning
      if(d2 > STATIC_CULL*STATIC_CULL){
        if(!api._staticOn){ if(_bakeStatic(root)) api._staticOn = true; }
      } else if(api._staticOn){
        _unbakeStatic(root); api._staticOn = false;
      }
      if(d2 > ANIM_CULL*ANIM_CULL){ skipped++; continue; }
    }
    api.update(dt);
  }
  window.__animSkipped = skipped;
}


// ---------- asset table: one config line per model ----------
// Everything the scene needs to know about a model lives in a row of this table, so
// swapping a bad model is a config edit, not a code change. b64 is the base64 GLB
// (the build inlines the file); a row can also carry an already-decoded group.
const ASSET_TABLE = [];
const ASSET_CACHE = {};
function registerAsset(row){
  // {key, b64, role:'tree'|'rock'|'hunter'|'prey'|'predator', scale, clips:{idle,run,attack},
  //  shadow:true, merge:true}
  ASSET_TABLE.push(row);
  return row;
}
function _assetRow(key){
  for(const r of ASSET_TABLE) if(r.key === key) return r;
  return null;
}
// A missing row used to be a silent absence - the thing that emptied the forest and then
// a handful of terrain chunks. Now it is a named error on the page as well as a throw.
const MISSING_ASSETS = [];
function loadAsset(key, opts){
  opts = opts || {};
  if(ASSET_CACHE[key] && !opts.fresh) return ASSET_CACHE[key];
  const row = _assetRow(key);
  if(!row){
    if(MISSING_ASSETS.indexOf(key) < 0){
      MISSING_ASSETS.push(key);
      window.__missingAssets = MISSING_ASSETS.slice();
      try{ console.error('[assets] no row for "'+key+'" - the asset table was read before it was filled'); }catch(e){}
    }
    throw new Error('no asset row for '+key);
  }
  // the site build fetches the GLB as a file, so a row can carry a buffer instead of base64
  const g = row.group ? row.group.clone(true)
    : row.buf ? buildGLB(row.buf, {flatShading: !!row.flatShading, textures: row.textures})
    : glbFromBase64(row.b64, {flatShading: !!row.flatShading, textures: row.textures});
  if(row.merge) mergeStaticParts(g);
  g.scale.multiplyScalar(row.scale === undefined ? 1 : row.scale);
  g.userData.assetKey = key;
  g.userData.role = row.role;
  if(!opts.fresh) ASSET_CACHE[key] = g;
  return g;
}
// spawn one animated instance: returns {obj, animator, row}
function spawnAsset(key, x, y, z, yaw, opts){
  const g = loadAsset(key, {fresh:true});
  g.position.set(x, y, z);
  if(yaw !== undefined) g.rotation.y = yaw;
  scene.add(g);
  const row = _assetRow(key);
  // seat it: models arrive with the pivot wherever the author left it (often the centre),
  // so drop the object until its lowest point sits on the ground. row.pivot:'base' skips it.
  if(opts && opts.seat === false){ /* caller placed it exactly */ }
  else if(!row.pivot || row.pivot === 'auto'){
    const bb = new THREE.Box3().setFromObject(g);
    const ground = terrainHeight(g.position.x, g.position.z);
    if(isFinite(bb.min.y)) g.position.y += (ground - bb.min.y);
  }
  let animator = null;
  if(g.userData.glbClips && g.userData.glbClips.length){
    animator = glbAnimator(g);
    const idle = (row.clips && row.clips.idle) || (animator.clips.idle ? 'idle' : null);
    if(idle) animator.play(idle, {loop:true});
  }
  return {obj:g, animator, row};
}
// How big a model actually is. A skinned mesh's geometry box is in bind space and says
// nothing useful (these rigs store a 4 cm box for a deer), so for those the vertices are
// skinned on the CPU for a sample and the box is taken from the posed result.
function assetBounds(root){
  root.updateMatrixWorld(true);
  const bb = new THREE.Box3(), v = new THREE.Vector3();
  root.traverse(o=>{
    if(o.isSkinnedMesh && o.skeleton){
      o.skeleton.update();
      const pos = o.geometry.attributes.position;
      const step = Math.max(1, Math.floor(pos.count / 300));
      for(let i=0;i<pos.count;i+=step){
        v.fromBufferAttribute(pos, i);
        if(o.boneTransform) o.boneTransform(i, v);
        v.applyMatrix4(o.matrixWorld);
        bb.expandByPoint(v);
      }
    } else if(o.isMesh){
      if(!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      const b2 = o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld);
      bb.union(b2);
    }
  });
  if(bb.isEmpty()) return {h:0, minY:0, size:new THREE.Vector3()};
  const size = new THREE.Vector3(); bb.getSize(size);
  return {h:size.y, minY:bb.min.y, size, box:bb};
}
function assetHeight(root){ const b = assetBounds(root); return {h:b.h, minY:b.minY, by:'bounds'}; }
function fitAsset(root, targetHeight){
  const b = assetBounds(root);
  if(b.h > 0.001) root.scale.multiplyScalar(targetHeight / b.h);
  return root;
}
// ---------- static merge ----------
// Models often arrive as many primitives that share a material. One mesh per material
// is the difference between a forest of 4 draw calls per tree and 20. Skinned meshes
// are left alone; they have to keep their skeleton.
function mergeStaticParts(root){
  const buckets = new Map();
  const drop = [];
  root.traverse(o=>{
    if(!o.isMesh || o.isSkinnedMesh || o.isInstancedMesh) return;
    if(o.morphTargetInfluences && o.morphTargetInfluences.length) return;
    const key = o.material;
    if(!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(o);
  });
  let mergedCount = 0;
  for(const [mat, list] of buckets){
    if(list.length < 2) continue;
    root.updateMatrixWorld(true);
    const inv = new THREE.Matrix4().copy(root.matrixWorld).invert();
    let vTotal = 0, iTotal = 0;
    const prepped = [];
    for(const m of list){
      const geo = m.geometry.index ? m.geometry.toNonIndexed() : m.geometry;
      const rel = new THREE.Matrix4().multiplyMatrices(inv, m.matrixWorld);
      prepped.push({geo, rel, src:m});
      vTotal += geo.attributes.position.count;
      iTotal += 0;
    }
    const pos = new Float32Array(vTotal*3);
    const nrm = new Float32Array(vTotal*3);
    const uv  = new Float32Array(vTotal*2);
    const col = new Float32Array(vTotal*3);
    let anyUv = false, anyCol = false;
    for(const p of prepped){ if(p.geo.attributes.uv) anyUv = true; if(p.geo.attributes.color) anyCol = true; }
    let o3 = 0;
    const v = new THREE.Vector3(), nm = new THREE.Matrix3();
    for(const p of prepped){
      const a = p.geo.attributes.position, n = p.geo.attributes.normal;
      const u = p.geo.attributes.uv, c = p.geo.attributes.color;
      nm.getNormalMatrix(p.rel);
      for(let i=0;i<a.count;i++){
        v.set(a.getX(i), a.getY(i), a.getZ(i)).applyMatrix4(p.rel);
        pos[o3] = v.x; pos[o3+1] = v.y; pos[o3+2] = v.z;
        if(n){ v.set(n.getX(i), n.getY(i), n.getZ(i)).applyMatrix3(nm).normalize(); }
        else v.set(0,1,0);
        nrm[o3] = v.x; nrm[o3+1] = v.y; nrm[o3+2] = v.z;
        const j = (o3/3);
        if(u && anyUv){ uv[j*2] = u.getX(i); uv[j*2+1] = u.getY(i); }
        if(c && anyCol){ col[j*3] = c.getX(i); col[j*3+1] = c.getY(i); col[j*3+2] = c.getZ(i); }
        else if(anyCol){ col[j*3] = 1; col[j*3+1] = 1; col[j*3+2] = 1; }
        o3 += 3;
      }
      if(p.geo !== p.src.geometry) p.geo.dispose();
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    if(anyUv) geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    if(anyCol) geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.computeBoundingSphere();
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = list.some(m=>m.castShadow);
    mesh.receiveShadow = list.some(m=>m.receiveShadow);
    mesh.name = 'merged_' + (mat.name || mat.type);
    root.add(mesh);
    for(const m of list){ drop.push(m); mergedCount += list.length; }
  }
  for(const m of drop){ if(m.parent) m.parent.remove(m); }
  return mergedCount;
}
// ---------- instancing: one draw call for many copies ----------
// Static models only (trees, rocks, grass clumps). Returns the InstancedMeshes added.
function instanceAsset(key, placements, opts){
  opts = opts || {};
  const g = loadAsset(key, {fresh:true});
  mergeStaticParts(g);
  const meshes = [];
  g.traverse(o=>{ if(o.isMesh && !o.isSkinnedMesh) meshes.push(o); });
  const out = [];
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
  const e = new THREE.Euler();
  g.updateMatrixWorld(true);
  for(const src of meshes){
    const geo = src.geometry.clone();
    const inst = new THREE.InstancedMesh(geo, src.material, placements.length);
    for(let i=0;i<placements.length;i++){
      const pl = placements[i];
      p.set(pl.x, pl.y, pl.z);
      e.set(pl.rx||0, pl.ry||0, pl.rz||0);
      q.setFromEuler(e);
      s.setScalar(pl.scale === undefined ? 1 : pl.scale);
      m4.compose(p, q, s);
      m4.premultiply(new THREE.Matrix4().multiplyMatrices(new THREE.Matrix4(), src.matrixWorld));
      inst.setMatrixAt(i, m4);
    }
    inst.instanceMatrix.needsUpdate = true;
    inst.castShadow = opts.shadow !== false;
    inst.receiveShadow = true;
    inst.name = 'inst_'+key;
    scene.add(inst);
    out.push(inst);
  }
  return out;
}


// ---------- boot audit: every asset the manifest promises must have a row with data ----------
function auditAssets(){
  const man = (window.__SITE_MAN && window.__SITE_MAN.models) || [];
  const have = {};
  for(const r of ASSET_TABLE) have[r.key] = r;
  const missing = man.filter(m => !have[m.key]).map(m => m.key);
  const noData = ASSET_TABLE.filter(r => !r.buf && !r.b64 && !r.group).map(r => r.key);
  const out = { rows: ASSET_TABLE.length, manifest: man.length, missing, noData,
                keys: ASSET_TABLE.map(r => r.key) };
  window.__assetAudit = out;
  if(missing.length || noData.length){
    const msg = 'ASSET AUDIT FAILED' +
      (missing.length ? ' - no row for: ' + missing.join(', ') : '') +
      (noData.length ? ' - no data for: ' + noData.join(', ') : '');
    window.__assetAuditError = msg;
    try{ console.error(msg); }catch(e){}
    const el = document.getElementById('loadErr');
    if(el){ el.textContent = msg; }
  }
  return out;
}


// ---------- deterministic RNG + noise ----------
if(THREE.ColorManagement) THREE.ColorManagement.legacyMode = false;

function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;var t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
const rng = mulberry32(20261224);
function rand(a,b){return a+(b-a)*rng();}

function hash2(x,y){
  let h = x*374761393 + y*668265263;
  h = (h ^ (h>>13)) * 1274126177;
  return ((h ^ (h>>16)) & 0x7fffffff) / 0x7fffffff;
}
function smooth(t){return t*t*(3-2*t);}
function vnoise(x,y){
  const xi=Math.floor(x), yi=Math.floor(y), xf=x-xi, yf=y-yi;
  const a=hash2(xi,yi), b=hash2(xi+1,yi), c=hash2(xi,yi+1), d=hash2(xi+1,yi+1);
  const u=smooth(xf), v=smooth(yf);
  return (a*(1-u)+b*u)*(1-v) + (c*(1-u)+d*u)*v;
}
function fbm(x,y,oct,lac,gain){
  lac=lac||2.0; gain=gain||0.5;
  let s=0, amp=1, norm=0, fx=x, fy=y;
  for(let i=0;i<oct;i++){ s+=amp*vnoise(fx,fy); norm+=amp; amp*=gain; fx*=lac; fy*=lac; }
  return s/norm;               // 0..1
}
function fbmS(x,y,oct){ return fbm(x,y,oct)*2-1; }  // -1..1

// ---------- world constants ----------
const WORLD = 1560;           // world spans -780..780 on x and z (~50x the old 220 area)
const CHUNKED = true;         // chunk-streamed world (see 02b-chunks.js)
const HALF = WORLD/2;
// Deterministic scatter. Math.random() made the beast count 14-18 between loads,
// which is a range nobody can test against and nobody can report honestly. One
// seeded stream, drawn in a fixed order, gives the same world every boot.
let _srng = 0x9e3779b9;
function srnd(){
  _srng = (_srng + 0x6D2B79F5) | 0;
  let t = _srng;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const SEA_Y = -1.2;           // sea level: everything below this is water
// a low, warm sun: one offset used by the light, the leaf backlight and the sky glow,
// so they can never drift apart
const SUN_OFFSET = new THREE.Vector3(-78, 30, 58);   // low and raking: long shadows, side-lit trunks
const POND_Y = SEA_Y + 0.9;   // water table in the swamp basins

// the island: an irregular coastline, with cliffs on some stretches and beach on others
function coastRadius(a){
  const n  = fbm(Math.cos(a)*1.9+11.3, Math.sin(a)*1.9+5.7, 3);
  const n2 = fbm(Math.cos(a)*5.3+3.1,  Math.sin(a)*5.3+9.2, 2);
  return 640 + n*95 + n2*34;               // 640..769, a big irregular island
}
function cliffness(a){ return fbm(Math.cos(a)*2.4+41.7, Math.sin(a)*2.4+17.9, 2); }  // 0..1

// ---------- regions ----------
// Each region has its own terrain profile, palette and vegetation set.
const REGIONS = [
  {name:'forest',   x:-330, z:-150, amp:13, base: 7, rough:1.00, treeD:1.00, kind:'conifer'},
  {name:'mountain', x: 300, z:-430, amp:95, base:26, rough:1.45, treeD:0.05, kind:'conifer'},
  {name:'desert',   x:-400, z: 360, amp:11, base: 5, rough:0.45, treeD:0.03, kind:'palm'},
  {name:'swamp',    x: 360, z: 330, amp: 5, base: 1.4, rough:0.55, treeD:0.75, kind:'dead'},
  {name:'caves',    x:  60, z:  40, amp:26, base:12, rough:1.15, treeD:0.55, kind:'conifer'},
  {name:'coast',    x:   0, z:   0, amp: 0, base: 0, rough:0, treeD:0, kind:'none'}
];
const OASES = [[-455, 300], [-360, 410], [-500, 395]];
const OASIS_R = 62;
function oasisDist(x,z){
  let best=1e9;
  for(const o of OASES){ const d=Math.hypot(x-o[0], z-o[1]); if(d<best) best=d; }
  return best;
}
const LANDMARK_BUTTE = {x:-392, z: 330, r:34, h:31};
const REG_SIGMA = 330;
// how far each region reaches. A single wide sigma let the cave hill tint the swamp
// and the whole map drift toward forest green.
const REG_SIG = {forest:340, mountain:250, desert:290, swamp:290, caves:140};
function regionAt(x,z){
  // warped distance so borders are organic rather than round
  const wx = x + 90*(fbm(x*0.0016+5.1, z*0.0016+2.3, 2)-0.5);
  const wz = z + 90*(fbm(x*0.0016+9.7, z*0.0016+7.4, 2)-0.5);
  let sum=0, out={};
  for(const r of REGIONS){
    if(r.name==='coast') continue;
    const dx=wx-r.x, dz=wz-r.z;
    const sg=REG_SIG[r.name]||REG_SIGMA;
    const w=Math.exp(-(dx*dx+dz*dz)/(2*sg*sg));
    out[r.name]=w; sum+=w;
  }
  for(const k in out) out[k]=out[k]/sum;
  return out;
}
function regionBlend(w, key){          // weighted scalar
  let v=0; for(const r of REGIONS){ if(r.name==='coast') continue; v += (w[r.name]||0)*r[key]; }
  return v;
}

// coastal facts at a point: d = metres inland from the shoreline (negative at sea),
// cw = 0 on beach stretches and 1 on cliff stretches, sandW = width of the sand ring there
function coastInfo(x,z){
  const rr=Math.hypot(x,z), ang=Math.atan2(z,x);
  const Rc=coastRadius(ang), cl=cliffness(ang);
  const cw=smooth(clamp01((cl-0.40)/0.35));
  const d=Rc-rr;
  const sandW=(9.5+3.5*fbm(Math.cos(ang)*4.1+21.0, Math.sin(ang)*4.1+6.0, 2))*(1-cw)+1.0*cw;
  return {rr:rr, ang:ang, Rc:Rc, cl:cl, cw:cw, d:d, sandW:sandW};
}

// river: a polyline that descends gently from north-west to south-east
const RIVER_PTS = [
  [-330, 250], [-250, 205], [-160, 140], [ -60,  70],
  [  60,   0], [ 190, -80], [ 330, -190], [ 470, -330], [ 590, -470]
];
const RIVER_Y0 = 13.0, RIVER_Y1 = -1.9;  // falls from inland high ground to the sea
const RIVER_HW = 5.2;         // water half width: 7.5 made a 15 m channel the player could stand
                              // in the middle of with both banks reading as distant strips
const BANK_W  = 26.0;         // carve blend width

// cave sits on a plateau on a hill, entrance facing south-west (toward spawn)
const CAVE = { x: 38, z: 22, rx: 12.0, ry: 10.0, plateauR: 15.0, blend: 30.0 };
// The first frame is the whole first impression. The old spawn put the player on the
// beach facing the cave: sand, a flat water plane and a box-built mound, the three
// weakest surfaces in the world. He now starts in the meadow with the tree line and
// whatever is grazing in it in front of him.
const SPAWN = { x: 10, z: 110 };

// pre-sample the river path for fast nearest-point queries
const RIVER_SAMPLES = (function(){
  const out=[]; const N=150;
  for(let i=0;i<=N;i++){
    const t=i/N*(RIVER_PTS.length-1);
    const i0=Math.min(RIVER_PTS.length-2, Math.floor(t));
    const f=t-i0;
    // smooth (cosine) interpolation between control points
    const s=(1-Math.cos(f*Math.PI))/2;
    const ax=RIVER_PTS[i0][0], az=RIVER_PTS[i0][1];
    const bx=RIVER_PTS[i0+1][0], bz=RIVER_PTS[i0+1][1];
    let px=ax+(bx-ax)*s, pz=az+(bz-az)*s;
    // meander: a river on flat ground bends instead of running dead straight, and a
    // uniform channel reads as a canal however the water is shaded. Two slow waves,
    // faded out at both ends so the source and the sea mouth stay put.
    const u=i/N;
    const taper=Math.sin(Math.PI*Math.min(1,Math.max(0,(u-0.02)/0.96)));
    const off=(Math.sin(u*Math.PI*5.2+0.6)*7.5 + Math.sin(u*Math.PI*11.4+2.1)*3.2)*taper;
    const tx=bx-ax, tz=bz-az, tl=Math.hypot(tx,tz)||1;
    px += (-tz/tl)*off; pz += (tx/tl)*off;
    out.push([px, pz, u]);
  }
  return out;
})();

// nearest point on the river: returns {d, t}
function riverInfo(x,z){
  let best=1e9, bt=0;
  for(let i=0;i<RIVER_SAMPLES.length-1;i++){
    const p=RIVER_SAMPLES[i], q=RIVER_SAMPLES[i+1];
    const dx=q[0]-p[0], dz=q[1]-p[1];
    const l2=dx*dx+dz*dz;
    let t=((x-p[0])*dx+(z-p[1])*dz)/l2;
    t=t<0?0:(t>1?1:t);
    const px=p[0]+dx*t, pz=p[1]+dz*t;
    const d2=(x-px)*(x-px)+(z-pz)*(z-pz);
    if(d2<best){ best=d2; bt=p[2]+(q[2]-p[2])*t; }
  }
  return { d: Math.sqrt(best), t: bt, hw: riverHW(bt) };
}
function riverLevel(t){ return RIVER_Y0 + (RIVER_Y1-RIVER_Y0)*t; }
// the width varies along the river: broad pools, narrow runs between banks
function riverHW(t){
  return RIVER_HW*(0.68 + 0.42*(0.5+0.5*Math.sin(t*17.3+1.1)) + 0.20*(0.5+0.5*Math.sin(t*39.7+0.4)));
}

// worn dirt trail from the spawn pad to the cave mouth
const TRAIL = (function(){
  const doorX = CAVE.x + Math.cos(Math.atan2(SPAWN.z-CAVE.z, SPAWN.x-CAVE.x))*CAVE.rx*1.02;
  const doorZ = CAVE.z + Math.sin(Math.atan2(SPAWN.z-CAVE.z, SPAWN.x-CAVE.x))*CAVE.rx*1.02;
  const pts=[];
  for(let i=0;i<=40;i++){
    const t=i/40;
    const x=SPAWN.x+(doorX-SPAWN.x)*t;
    const z=SPAWN.z+(doorZ-SPAWN.z)*t;
    // bend the trail so it is not a straight ruler line
    const b=Math.sin(t*Math.PI)*6.0;
    pts.push([x + b*0.6, z - b*0.9]);
  }
  return pts;
})();
function trailDist(x,z){
  let best=1e9;
  for(let i=0;i<TRAIL.length-1;i++){
    const p=TRAIL[i], q=TRAIL[i+1];
    const dx=q[0]-p[0], dz=q[1]-p[1], l2=dx*dx+dz*dz||1;
    let t=((x-p[0])*dx+(z-p[1])*dz)/l2; t=t<0?0:(t>1?1:t);
    const px=p[0]+dx*t, pz=p[1]+dz*t;
    const d2=(x-px)*(x-px)+(z-pz)*(z-pz);
    if(d2<best) best=d2;
  }
  return Math.sqrt(best);
}

// ---------- terrain height ----------
function clamp01(v){ return v<0?0:(v>1?1:v); }

// the raw land before the cave shelf and the spawn pad are levelled
function baseH(x,z){
  const w = regionAt(x,z);
  const rb = regionBlend(w,'base');
  const ra = regionBlend(w,'amp');
  const rr = regionBlend(w,'rough');

  // rolling land, scaled by the local region's amplitude
  let h = rb
        + ra*0.34*fbmS(x*0.0026+11.3, z*0.0026+4.7, 4)
        + ra*0.16*fbmS(x*0.0091+3.1,  z*0.0091+9.2, 3)
        + 1.5*rr*fbmS(x*0.031+7.7,   z*0.031+1.4, 2);

  // mountain ridges: sharpened ridged noise where the mountain weight is high
  const mw = w.mountain||0;
  if(mw>0.02){
    const rid = 1-Math.abs(fbmS(x*0.0042+21.7, z*0.0042+13.2, 4));
    h += mw*rid*rid*135;
    // broken rock: sharp small-scale relief so the face is not a smooth ramp
    h += mw*2.6*fbmS(x*0.055+3.9, z*0.055+8.1, 2);
    h += mw*1.1*Math.abs(fbmS(x*0.13+1.7, z*0.13+4.3, 2));
  }
  // desert dunes: long soft ridges
  const dw = w.desert||0;
  if(dw>0.02){
    // asymmetric dune profile: a long windward rise and a steep slip face
    const ph = x*0.0085 + z*0.0042 + 1.4*fbm(x*0.0035+3.3, z*0.0035+8.1, 2);
    const s = ph - Math.floor(ph);
    const prof = s < 0.74 ? Math.pow(s/0.74, 1.6) : 1.0 - Math.pow((s-0.74)/0.26, 0.75);
    h += dw*(prof*8.5 - 2.6);
  }
  // swamp: flatten toward a low water table with soft pockets
  const sw = w.swamp||0;
  if(sw>0.02){
    const pocket = fbm(x*0.0055+17.1, z*0.0055+3.9, 3);
    h = h*(1-sw*0.85) + sw*(1.2 + 1.7*pocket);
    // basins that hold standing water: bowls cut down below the water table
    const basin = fbm(x*0.0085+61.7, z*0.0085+27.4, 3);
    if(basin > 0.40) h -= sw*Math.min(9.0, (basin-0.40)*26);
  }

  // hill that the cave is cut into
  const dch = Math.hypot(x-(CAVE.x+10), z-(CAVE.z+10));
  h += 14.0*Math.exp(-(dch*dch)/(2*30*30));

  // a small knoll at the spawn so the first view looks out over the land
  const dsk = Math.hypot(x-SPAWN.x, z-SPAWN.z);
  h += 3.4*Math.exp(-(dsk*dsk)/(2*10*10));

  // river valley
  const ri = riverInfo(x,z);
  const bed = riverLevel(ri.t) - 0.62;
  if(ri.d < BANK_W){
    const s = smooth(clamp01((ri.d-ri.hw)/(BANK_W-ri.hw)));
    h = bed + (h-bed)*s;
  }
  // SHOULDER. The carve above only pulls the ground down near the water; the landform itself
  // climbs 5-6 m within 13 m of the water in the hilly regions, which made the river a trench
  // you cannot see the water from. For the first 14 m the bank may not rise faster than about
  // 1 m in 4.5 m, then the clamp fades out over 4 m so there is no cliff where it ends.
  {
    const wy = riverLevel(ri.t) - 0.05;
    const shoulder = wy + 0.22*Math.max(0, ri.d-ri.hw);
    const t = clamp01((ri.d - (ri.hw+14))/4);
    h = h*t + Math.min(h, shoulder)*(1-t);
  }

  // ---- the island: land falls to the sea, beaches on some stretches, cliffs on others
  const ci = coastInfo(x,z);
  const cw = ci.cw, d = ci.d;
  const W = 26 - 18*cw;
  const shoreY = SEA_Y + 0.30 + Math.max(0,d)*(0.045 + 1.45*cw);
  const wgt = 1 - smooth(clamp01(d/W));
  h = h*(1-wgt) + shoreY*wgt;
  if(ci.rr > ci.Rc){
    h = SEA_Y - 0.28 - Math.min(9.5, (ci.rr-ci.Rc)*(0.34 + 1.30*cw));
  }
  return h;
}

const CAVE_Y  = baseH(CAVE.x, CAVE.z);          // flat shelf the cave sits on
const SPAWN_H = baseH(SPAWN.x, SPAWN.z);        // flat pad where the player starts

function terrainHeight(x,z){
  let h = baseH(x,z);

  const dc = Math.hypot(x-CAVE.x, z-CAVE.z);
  if(dc < CAVE.blend){
    const s = smooth(clamp01((dc-CAVE.plateauR)/(CAVE.blend-CAVE.plateauR)));
    h = CAVE_Y + (h-CAVE_Y)*s;
  }
  const ds = Math.hypot(x-SPAWN.x, z-SPAWN.z);
  if(ds < 9){
    const s = smooth(clamp01(ds/9));
    h = SPAWN_H + (h-SPAWN_H)*s;
  }
  return h;
}


// ---------- geometry helpers ----------
function mergeParts(parts){
  // parts: [{geo, matrix, color, jitter}]
  // de-index first: an indexed geometry reports its unique vertex count, but the
  // loop below writes one vertex per triangle corner, so sizing the buffers from
  // the indexed count silently truncated every part after the first indexed one.
  const geos = parts.map(p => p.geo.index ? p.geo.toNonIndexed() : p.geo);
  let total=0;
  for(const g of geos) total += g.attributes.position.count;
  const pos=new Float32Array(total*3), col=new Float32Array(total*3), uv=new Float32Array(total*2);
  const v=new THREE.Vector3(), c=new THREE.Color();
  let o=0, ou=0;
  for(let pi=0; pi<parts.length; pi++){
    const p=parts[pi], g=geos[pi];
    const arr=g.attributes.position.array;
    c.set(p.color);
    for(let i=0;i<arr.length;i+=3){
      v.set(arr[i],arr[i+1],arr[i+2]).applyMatrix4(p.matrix);
      pos[o]=v.x; pos[o+1]=v.y; pos[o+2]=v.z;
      const j=p.jitter? 1+(p.jitter*(hash2(Math.round(v.x*7),Math.round(v.z*7))-0.5)) : 1;
      col[o]=c.r*j; col[o+1]=c.g*j; col[o+2]=c.b*j;
      uv[ou]=0.75; uv[ou+1]=0.75;          // the white slot of the shared prop atlas
      o+=3; ou+=2;
    }
    if(g!==p.geo) g.dispose();
  }
  const out=new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos,3));
  out.setAttribute('color', new THREE.BufferAttribute(col,3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv,2));
  out.computeVertexNormals();
  return out;
}


function mergePartsUV(parts){
  // same as mergeParts, but keeps UVs so a texture can ride on top of the vertex
  // colours, and shades each piece dark at its own base: bark is dark where it
  // meets the ground and where a branch meets the trunk.
  const geos = parts.map(p => p.geo.index ? p.geo.toNonIndexed() : p.geo);
  let total=0;
  for(const g of geos) total += g.attributes.position.count;
  const pos=new Float32Array(total*3), col=new Float32Array(total*3), uv=new Float32Array(total*2);
  const v=new THREE.Vector3(), c=new THREE.Color();
  let o=0, ou=0;
  for(let pi=0; pi<parts.length; pi++){
    const p=parts[pi], g=geos[pi];
    const arr=g.attributes.position.array, ua=g.attributes.uv ? g.attributes.uv.array : null;
    const bark = (p.geo===G_TRUNK || p.geo===G_BRANCH || p.geo===G_LIMB || p.geo===G_ROOT || p.geo===G_LOG);
    c.set(p.color);
    for(let i=0;i<arr.length;i+=3){
      const ly=arr[i+1];
      v.set(arr[i],arr[i+1],arr[i+2]).applyMatrix4(p.matrix);
      pos[o]=v.x; pos[o+1]=v.y; pos[o+2]=v.z;
      const j=p.jitter? 1+(p.jitter*(hash2(Math.round(v.x*7),Math.round(v.z*7))-0.5)) : 1;
      const base = bark ? (0.84 + 0.16*Math.min(1, Math.max(0, ly+0.5))) : 1;   // no per-segment step: it read as brickwork
      col[o]=c.r*j*base; col[o+1]=c.g*j*base; col[o+2]=c.b*j*base;
      // the bark atlas now covers its whole canvas, so bark UVs are used unscaled and
      // wrap; non-bark parts go to a separate mesh with no map at all
      // the tile repeats around and up the trunk: one copy stretched over a whole
      // trunk has no visible grain at gameplay distance
      if(bark && ua){ uv[ou]=ua[(i/3)*2]*2.0; uv[ou+1]=ua[(i/3)*2+1]*3.0; }
      else { uv[ou]=0; uv[ou+1]=0; }
      o+=3; ou+=2;
    }
    if(g!==p.geo) g.dispose();
  }
  const out=new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos,3));
  out.setAttribute('color', new THREE.BufferAttribute(col,3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv,2));
  out.computeVertexNormals();
  return out;
}


// ---------- procedural ground texture (no external assets) ----------
// Pure luminance detail that multiplies the terrain's own vertex colours, so the
// trail / sand / scree colouring survives while the ground stops looking plastic.
function makeGroundTexture(){
  const S=512;
  const cv=document.createElement('canvas'); cv.width=cv.height=S;
  const ctx=cv.getContext('2d');
  ctx.fillStyle='#f2f2f2'; ctx.fillRect(0,0,S,S);
  let seed=20260101;
  const rnd=()=>{ seed=(seed*1664525+1013904223)&0x7fffffff; return seed/0x7fffffff; };
  // wrap-aware draw: repeat the stamp at 9 offsets so the tile has no seams
  function wrap(fn){
    for(let ox=-1;ox<=1;ox++)for(let oy=-1;oy<=1;oy++){
      ctx.save(); ctx.translate(ox*S, oy*S); fn(); ctx.restore();
    }
  }
  // 1. big soft blotches: uneven ground, mossy patches, worn earth
  for(let i=0;i<150;i++){
    const x=rnd()*S, y=rnd()*S, r=10+rnd()*64;
    const dark=rnd()<0.62;
    wrap(()=>{
      const g=ctx.createRadialGradient(x,y,0,x,y,r);
      const a=0.12+rnd()*0.24;
      g.addColorStop(0, dark?'rgba(70,70,70,'+a+')':'rgba(255,255,255,'+a+')');
      g.addColorStop(1, 'rgba(128,128,128,0)');
      ctx.fillStyle=g; ctx.beginPath(); ctx.arc(x,y,r,0,7); ctx.fill();
    });
  }
  // 2. tuft fans: little rosettes of blades, so the surface has grass-scale structure
  ctx.lineCap='round';
  for(let i=0;i<1500;i++){
    const x=rnd()*S, y=rnd()*S, n=4+Math.floor(rnd()*5), rr=3+rnd()*7;
    const base=rnd()<0.5? 'rgba(26,28,22,' : 'rgba(158,158,142,';
    for(let k=0;k<n;k++){
      const a=(k/n)*Math.PI*2+rnd()*0.7, len=rr*(0.6+rnd()*0.8);
      const a2=0.10+rnd()*0.22;
      ctx.strokeStyle=base+a2+')';
      ctx.lineWidth=0.9+rnd()*1.1;
      wrap(()=>{ ctx.beginPath(); ctx.moveTo(x,y);
        ctx.lineTo(x+Math.cos(a)*len, y+Math.sin(a)*len*0.85); ctx.stroke(); });
    }
  }
  // 3. fine grain: dense tiny strokes = blades and litter seen from above
  for(let i=0;i<22000;i++){
    const x=rnd()*S, y=rnd()*S;
    const len=1.5+rnd()*6, ang=(rnd()-0.5)*0.9+Math.PI*0.5;
    const light=rnd()<0.5;
    const a=0.07+rnd()*0.20, w=0.7+rnd()*1.3;
    ctx.strokeStyle= light? 'rgba(255,255,255,'+a+')' : 'rgba(34,34,34,'+a+')';
    ctx.lineWidth=w;
    const dx=Math.cos(ang)*len, dy=Math.sin(ang)*len;
    wrap(()=>{ ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(x+dx,y+dy); ctx.stroke(); });
  }
  // 3. a few pebbles / twigs for scale reference
  for(let i=0;i<220;i++){
    const x=rnd()*S, y=rnd()*S, r=0.8+rnd()*2.2;
    const light=rnd()<0.45;
    ctx.fillStyle= light? 'rgba(235,235,235,0.30)' : 'rgba(60,60,60,0.26)';
    wrap(()=>{ ctx.beginPath(); ctx.arc(x,y,r,0,7); ctx.fill(); });
  }
  const tex=new THREE.CanvasTexture(cv);
  tex.wrapS=tex.wrapT=THREE.RepeatWrapping;
  tex.anisotropy=4;
  return tex;
}

// ---------- terrain ----------
function buildTerrain(){
  const SEG=110;
  const geo=new THREE.PlaneGeometry(WORLD,WORLD,SEG,SEG);
  geo.rotateX(-Math.PI/2);
  const g=geo.toNonIndexed();
  geo.dispose();
  const p=g.attributes.position;
  const colors=new Float32Array(p.count*3);
  const c=new THREE.Color();
  const grassA=new THREE.Color(0x4f7a3a), grassB=new THREE.Color(0x6f9a45),
        rockC=new THREE.Color(0x77736a), sandC=new THREE.Color(0x67603f),
        bedC=new THREE.Color(0x4d4936), wetSandC=new THREE.Color(0x4e4b34),
        dryC=new THREE.Color(0x9aa057), darkC=new THREE.Color(0x3d5f2e),
        dirtC=new THREE.Color(0x6b6044),
        forestFloorC=new THREE.Color(0x3c4a28),
        dryGrassC=new THREE.Color(0x7d7a46), mossC=new THREE.Color(0x33502c);
  const screeC=new THREE.Color(0x6f6a5e), screeD=new THREE.Color(0x4b463c), tc=new THREE.Color();
  const hc=new Map();
  function H(x,z){ const k=x+'|'+z; let v=hc.get(k); if(v===undefined){ v=terrainHeight(x,z); hc.set(k,v); } return v; }
  function shadeVertex(x,z,c){
    const h=H(x,z);
    const dx=(H(x+1.2,z)-H(x-1.2,z))/2.4;
    const dz=(H(x,z+1.2)-H(x,z-1.2))/2.4;
    const slope=Math.min(1, Math.sqrt(dx*dx+dz*dz)*0.72);
    const ri=riverInfo(x,z);
    const n=fbm(x*0.06+5, z*0.06+2, 3);
    const dry=fbm(x*0.021+19, z*0.021+41, 3);
    c.copy(grassA).lerp(grassB, n);
    if(dry>0.58) c.lerp(dryC, Math.min(0.55,(dry-0.58)*2.2));
    const fine=fbm(x*0.42+31, z*0.42+17, 2);
    c.lerp(fine>0.5? grassB: darkC, Math.min(0.45, Math.abs(fine-0.5)*1.4));
    if(dry<0.40) c.lerp(darkC, Math.min(0.45,(0.40-dry)*2.0));
    if(slope>0.22) c.lerp(rockC, Math.min(1,(slope-0.22)/0.35));
    if(ri.d < ri.hw+1.6){ c.lerp(sandC, 0.42*(1-Math.min(1,(ri.d-ri.hw)/1.6))); }
    // damp band right at the waterline so the bank meets the water instead of ending at it
    if(ri.d < ri.hw+0.9){ const wk=1-Math.min(1,(ri.d-ri.hw)/0.9); c.multiplyScalar(1-0.30*wk*wk); }
    if(ri.d < ri.hw+0.6){ c.lerp(bedC, 0.85); }
    const td=trailDist(x,z);
    if(td < 2.1){ c.lerp(dirtC, 0.78*(1-Math.min(1,td/2.1))); }
    if(h>16) c.lerp(rockC, Math.min(1,(h-16)/10));
    // island shore: a sand ring measured from the coastline, wet sand at the waterline,
    // bare rock on the cliff stretches and on anything steep
    const ci=coastInfo(x,z);
    if(ci.d > -8){
      const sk=clamp01((ci.sandW+2.0-ci.d)/(ci.sandW+2.0));
      const beach=(1-ci.cw*0.85);
      if(sk>0) c.lerp(sandC, Math.min(1, (0.30+0.62*sk)*beach));
      if(ci.d < 2.2){ const wk=clamp01((2.2-ci.d)/2.2); c.lerp(wetSandC, 0.55*beach*Math.pow(wk,1.4)); }
      if(ci.d < -0.6) c.lerp(bedC, Math.min(0.9,(-ci.d)*0.22));
      if(ci.cw>0.25) c.lerp(rockC, Math.min(0.75, ci.cw*0.75));
    }
    if(slope>0.34 && h>SEA_Y+0.8) c.lerp(rockC, Math.min(0.88,(slope-0.34)/0.26));
    const dcave=Math.hypot(x-CAVE.x, z-CAVE.z);
    if(dcave < CAVE.plateauR+7){
      const k=1-Math.min(1, Math.max(0,dcave-CAVE.rx*0.9)/(CAVE.plateauR+7-CAVE.rx*0.9));
      tc.copy(screeC).lerp(screeD, fbm(x*0.3+7,z*0.3+3,2));
      c.lerp(tc, 0.28+0.62*k);
    }
    const sh=canopyShade(x,z);
    if(sh<0.98) c.lerp(forestFloorC, (1-sh)*0.85);
    c.multiplyScalar(0.64+0.36*sh);
    c.multiplyScalar(1+(hash2(Math.round(x*9),Math.round(z*9))-0.5)*0.12);
    // large-scale patchiness: past the grass field and the canopy the hill used to
    // read as one flat tone, so break it up at 40-60 m with slow value and hue drift
    {
      const big = fbm(x*0.013+31, z*0.013+17, 3);
      const mid = fbm(x*0.055+7, z*0.055+23, 2);
      c.multiplyScalar(0.80 + 0.42*big + 0.10*mid);
      c.lerp(dryGrassC, clamp01((big-0.55)*0.55));
      c.lerp(mossC,    clamp01((0.42-big)*0.50));
    }
  }
  for(let i=0;i<p.count;i++){
    const x=p.getX(i), z=p.getZ(i);
    p.setY(i, H(x,z));
    shadeVertex(x,z,c);
    colors[i*3]=c.r; colors[i*3+1]=c.g; colors[i*3+2]=c.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(colors,3));
  const uv=new Float32Array(p.count*2);
  for(let i=0;i<p.count;i++){ uv[i*2]=p.getX(i)/7; uv[i*2+1]=p.getZ(i)/7; }
  g.setAttribute('uv', new THREE.BufferAttribute(uv,2));
  g.computeVertexNormals();
  const m=new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true, map:makeGroundTexture()});
  const mesh=new THREE.Mesh(g,m);
  mesh.name='terrain';
  return mesh;
}

// ---------- sea ----------
function buildSea(){
  const angs=180, radii=[];
  for(let r=18;r<150;r+=3.2) radii.push(r);
  for(let r=150;r<3200;r*=1.09) radii.push(r);
  radii.push(4200);
  const pos=[], shore=[], idx=[];
  for(let j=0;j<radii.length;j++){
    const r=radii[j];
    for(let i=0;i<=angs;i++){
      const a=i/angs*Math.PI*2;
      const x=Math.cos(a)*r, z=Math.sin(a)*r;
      pos.push(x, SEA_Y, z);
      shore.push(r - coastRadius(a));
    }
  }
  const row=angs+1;
  for(let j=0;j<radii.length-1;j++)for(let i=0;i<angs;i++){
    const a=j*row+i, b=a+1, c2=a+row, d=c2+1;
    idx.push(a,c2,b, b,c2,d);
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('aShore', new THREE.Float32BufferAttribute(shore,1));
  g.setIndex(idx);
  g.computeVertexNormals();
  const mat=new THREE.ShaderMaterial({
    transparent:false, depthWrite:true, side:THREE.DoubleSide,
    // the sea read as a pale turquoise sheet next to a deep green forest: darker and greener
    // now, so the water belongs to the coast instead of fighting it
    uniforms:{ uTime:{value:0}, uDeep:{value:new THREE.Color(0x123243)}, uShallow:{value:new THREE.Color(0x2c6266)} },
    vertexShader:`
      uniform float uTime; varying vec3 vW; varying float vS;
      attribute float aShore;
      void main(){
        vec3 p=position;
        float swell = sin(p.x*0.075+uTime*0.9)*0.16 + sin(p.z*0.061-uTime*0.75)*0.14
                    + sin((p.x+p.z)*0.021+uTime*0.5)*0.22;
        // flat surface: a displaced sheet shows crest slivers of shallower water at grazing angles
        p.y += 0.0;
        vec4 wp=modelMatrix*vec4(p,1.0); vW=wp.xyz; vS=aShore;
        gl_Position=projectionMatrix*viewMatrix*wp;
      }`,
    fragmentShader:`
      uniform float uTime; uniform vec3 uDeep; uniform vec3 uShallow;
      varying vec3 vW; varying float vS;
      void main(){
        if(vS < -1.5) discard;
        // linear ramp: a curved ramp over an interpolated attribute facets at every triangle edge
        float offshore = clamp(vS/52.0, 0.0, 1.0);
        vec3 col = mix(uShallow, uDeep, offshore);
        float rip = sin(vW.x*1.15+uTime*1.1)*0.5 + sin(vW.z*1.35-uTime*0.9)*0.5
                  + sin((vW.x*0.42+vW.z*0.37)+uTime*0.55)*0.5;
        // fine detail only close to the camera: at grazing angles it would alias into streaks
        float detail = 1.0 - smoothstep(14.0, 85.0, length(vW - cameraPosition));
        col *= 0.97 + 0.045*rip*detail*(1.0-offshore);
        col = pow(clamp(col,0.0,1.0), vec3(0.4545));    // to display space
        // haze into the sky at the horizon so the sea has no hard edge
        float hz = smoothstep(120.0, 800.0, vS);
        col = mix(col, vec3(0.70,0.81,0.88), hz*0.94) ;
        // surf where the sea meets the island
        float band = 1.0 - smoothstep(0.0, 3.0, abs(vS));
        float foam = band * smoothstep(0.30,0.95, sin(vW.x*0.55+vW.z*0.5+uTime*1.4)*0.5+0.5) * max(detail,0.30);
        float spark = sin(vW.x*0.42+uTime*0.7)*sin(vW.z*0.39-uTime*0.6);
        col += vec3(max(0.0,spark)*0.045)*detail*(1.0-offshore);
        col = mix(col, vec3(0.95,0.98,0.97), foam*0.62);
        col = mix(col, vec3(0.80,0.92,0.93), band*0.16);
        gl_FragColor=vec4(col, 1.0);
      }`
  });
  const mesh=new THREE.Mesh(g, mat);
  mesh.name='sea';
  return {mesh:mesh, mat:mat};
}

// ---------- river bed ----------
// The water surface is translucent at the edges, so something has to be under it that
// is not grass: a shallow U of sand and gravel laid along the same samples, sand at the
// rim, darker gravel in the channel, plus stones along both banks. It skips the cave
// footprint exactly as the water quads do, or the cave gets a sand floor.
function buildRiverBed(){
  const N=RIVER_SAMPLES.length-1, cols=8;
  const pos=[], col=[], idx=[];
  // wet sand under water, not beach sand in sun: the first pass was pale enough to read
  // as a beach strip lying in front of the river
  // DARK SILT: the bed was pale sand and the surface is thin, so the river composited to the
  // colour of the bed. A forest river's bed is dark; the surface supplies the light.
  const cSand=new THREE.Color(0x3b382d), cGrav=new THREE.Color(0x2c2a22), cWet=new THREE.Color(0x23211b);
  const frame=(i)=>{
    const s=RIVER_SAMPLES[i];
    const s0=RIVER_SAMPLES[Math.max(0,i-1)], s1=RIVER_SAMPLES[Math.min(N,i+1)];
    let tx=s1[0]-s0[0], tz=s1[1]-s0[1];
    const tl=Math.hypot(tx,tz)||1; tx/=tl; tz/=tl;
    return [s, -tz, tx];                       // sample, normal x, normal z
  };
  for(let i=0;i<=N;i++){
    const [s,nx,nz]=frame(i);
    const base=riverLevel(s[2]);
    for(let j=0;j<=cols;j++){
      const f=j/cols*2-1, af=Math.abs(f);
      const w=riverHW(s[2])*0.88*f;   // narrower than the water, so the surface covers it
      const px=s[0]+nx*w, pz=s[1]+nz*w;
      // never float above the ground: on the bank the sand lies on the terrain, in the
      // channel it lies just under the water surface, whichever is lower
      // NEVER above the surface: following the bank up put pale sand quads above the water,
      // and at eye level they read as hard-edged white blocks floating on the river.
      const y=Math.min(base - 0.10 - 0.20*(1.0-af*af), terrainHeight(px,pz)+0.02, base - 0.14);
      pos.push(px, y, pz);
      const n=hash2(i*13+7, j*5+3);
      const cc=cSand.clone().lerp(af>0.55? cWet : cGrav, af>0.55? 0.30 : 0.25+0.45*n);
      col.push(cc.r,cc.g,cc.b);
    }
  }
  for(let i=0;i<N;i++)for(let j=0;j<cols;j++){
    const a=i*(cols+1)+j, b=a+1, c2=a+cols+1, d=c2+1;
    const mx=(pos[a*3]+pos[d*3])*0.5, mz=(pos[a*3+2]+pos[d*3+2])*0.5;
    if(Math.hypot(mx-CAVE.x, mz-CAVE.z) < CAVE.rx*1.18) continue;
    // sand belongs in the channel, not painted across the meadow: drop any quad whose
    // ground is already above the water line
    // keep the bed WELL under the surface: this check used the analytic height while the drawn mesh
    // is interpolated and sits lower on a slope, so a 2 cm margin let the bed surface on hillsides a
    // hundred metres from the river and render there as a white patch.
    if(terrainHeight(mx,mz) > riverLevel(RIVER_SAMPLES[i][2]) - 0.55) continue;
    idx.push(a,c2,b, b,c2,d);
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col,3));
  g.setIndex(idx);
  g.computeVertexNormals();
  const mesh=new THREE.Mesh(g, new THREE.MeshLambertMaterial({vertexColors:true, side:THREE.DoubleSide,
    color:0x4a4638,
    polygonOffset:true, polygonOffsetFactor:-2, polygonOffsetUnits:-4}));
  mesh.name='riverbed';

  const parts=[];
  const bb=new THREE.IcosahedronGeometry(1,0);
  const m4=new THREE.Matrix4(), q=new THREE.Quaternion(), e=new THREE.Euler(), tr=new THREE.Vector3(), sc=new THREE.Vector3();
  for(let k=0;k<130;k++){
    const i=Math.floor(srnd()*N);
    const [s,nx,nz]=frame(i);
    const f=(srnd()*2-1)*1.06;
    const x=s[0]+nx*riverHW(s[2])*f, z=s[1]+nz*riverHW(s[2])*f;
    if(Math.hypot(x-CAVE.x, z-CAVE.z) < CAVE.rx*1.18) continue;
    const sz2=0.14+srnd()*0.32;
    m4.compose(tr.set(x, riverLevel(s[2])-0.14+sz2*0.2, z),
               q.setFromEuler(e.set(srnd()*3, srnd()*3, srnd()*3)),
               sc.set(sz2*(1+srnd()*0.7), sz2*0.55, sz2*(1+srnd()*0.7)));
    parts.push({geo:bb, matrix:m4.clone(), color: srnd()<0.5?0x403b31:0x4a443a, jitter:0.22});
  }
  if(parts.length){
    const stones=new THREE.Mesh(mergeParts(parts), new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true, color:0x6a6456}));
    stones.name='riverbed_stones';
    mesh.add(stones);
  }
  return mesh;
}

// ---------- water ----------
function buildWater(){
  const N=RIVER_SAMPLES.length-1;
  const cols=6;
  const pos=[], idx=[], edge=[];
  for(let i=0;i<=N;i++){
    const s=RIVER_SAMPLES[i];
    const s0=RIVER_SAMPLES[Math.max(0,i-1)], s1=RIVER_SAMPLES[Math.min(N,i+1)];
    let tx=s1[0]-s0[0], tz=s1[1]-s0[1];
    const tl=Math.hypot(tx,tz)||1; tx/=tl; tz/=tl;
    const nx=-tz, nz=tx;
    const y=riverLevel(s[2])-0.05;
    for(let j=0;j<=cols;j++){
      const f=j/cols*2-1;
      const w=riverHW(s[2])*1.06*f;
      pos.push(s[0]+nx*w, y, s[1]+nz*w);
      edge.push(Math.abs(f));
    }
  }
  for(let i=0;i<N;i++)for(let j=0;j<cols;j++){
    const a=i*(cols+1)+j, b=a+1, c2=a+cols+1, d=c2+1;
    // the river's high ground runs past the cave, and its surface sat 0.6 m above the
    // cave floor: a sheet of water inside the cave. Nothing is drawn inside the footprint.
    const mx=(pos[a*3]+pos[d*3])*0.5, mz=(pos[a*3+2]+pos[d*3+2])*0.5;
    if(Math.hypot(mx-CAVE.x, mz-CAVE.z) < CAVE.rx*1.18) continue;
    idx.push(a,c2,b, b,c2,d);
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('aEdge', new THREE.Float32BufferAttribute(edge,1));
  g.setIndex(idx);
  g.computeVertexNormals();

  const mat=new THREE.ShaderMaterial({
    transparent:true, depthWrite:false, side:THREE.DoubleSide,
    uniforms:{ uTime:{value:0},
      // a forest river is dark green-brown, not turquoise: the brightness in the
      // surface comes from the sky reflection, not from the base colour
      uDeep:{value:new THREE.Color(0x1b5f74)},
      uShallow:{value:new THREE.Color(0x46a3b2)},
      uBed:{value:new THREE.Color(0x5a4a30)},
      uSunDir:{value:new THREE.Vector3(0.4,0.7,0.5).normalize()},
      // the mirror has to be as bright as the sky it reflects: these were mid-grey, so a surface
      // that was 90% reflection still came out darker than the grass beside it and read as tar.
      uSkyLow:{value:new THREE.Color(0xb8c6c2)},
      uSkyHigh:{value:new THREE.Color(0x9fbdd8)},
      // ENVIRONMENT: a cube captured once at boot from the water's own position. A two-colour
      // sky gradient was all this surface could reflect, which is why it read as wet road.
      uEnv:{value:null}, uEnvOn:{value:0.0} },
    vertexShader:`
      uniform float uTime; varying vec3 vW; varying float vH; varying float vE;
      attribute float aEdge;
      void main(){
        vec3 p=position;
        float w = sin(p.x*0.85+uTime*2.4)*0.055 + sin(p.z*1.15-uTime*1.9)*0.045
                + sin((p.x+p.z)*0.45+uTime*3.1)*0.025;
        p.y += w; vH=w; vE=aEdge;
        vec4 wp=modelMatrix*vec4(p,1.0); vW=wp.xyz;
        gl_Position=projectionMatrix*viewMatrix*wp;
      }`,
    fragmentShader:`
      uniform float uTime; uniform vec3 uDeep; uniform vec3 uShallow, uSkyLow, uSkyHigh, uBed, uSunDir;
      uniform samplerCube uEnv; uniform float uEnvOn;
      varying vec3 vW; varying float vH; varying float vE;
      float hash21(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
      float vnoise(vec2 p){
        vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
        float a=hash21(i), b=hash21(i+vec2(1,0)), c=hash21(i+vec2(0,1)), d=hash21(i+vec2(1,1));
        return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
      }
      void main(){
        float rip = sin(vW.x*0.9+uTime*1.6)*0.5 + sin(vW.z*1.3-uTime*1.1)*0.3
                  + sin((vW.x*2.1+vW.z*1.7)+uTime*2.3)*0.2;
        float sh = 0.5+0.5*rip;
        // vE is 0 in the channel and 1 at the bank: use it as a depth cue
        float depthT = smoothstep(0.02,0.92,vE);
        vec3 base = mix(uDeep, uShallow, pow(depthT,1.9)*0.55);
        base = mix(base, uDeep*0.9, (1.0-depthT)*0.35);
        // ripple normal: the surface is never a mirror, so break the reflection
        // short wavelengths across the flow as well as along it, with a noise-warped
        // phase: long stretched ripples read as rain blur on tarmac, not as water
        float ph = vnoise(vW.xz*0.6)*3.0 + vnoise(vW.xz*1.7+11.0)*1.3;
        // amplitude roughly doubled: at 390 px the old 0.02 tilt moved the normal a couple of
        // degrees and the surface read as flat glass with grit on it
        float rx = sin(vW.x*2.3+uTime*1.7+ph)*0.042
                 + sin((vW.x+vW.z)*4.7-uTime*2.4+ph*1.7)*0.026
                 + sin(vW.z*7.3+vW.x*3.1+uTime*3.3)*0.014;
        float rz = sin(vW.z*2.1-uTime*1.4+ph*0.7)*0.042
                 + sin((vW.x-vW.z)*5.3+uTime*2.1+ph*1.3)*0.026
                 + sin(vW.x*8.1-vW.z*4.3-uTime*2.9)*0.014;
        vec3 N = normalize(vec3(rx, 1.0, rz));
        vec3 V = normalize(cameraPosition - vW);
        // sky reflection: brightness lives here, not in the water colour
        // only the far third of the river picks up the sky: a wide Fresnel made the
        // whole surface pale grey, which read as wet tarmac
        // 7.0 made the mirror a thin band at the far end; 3.0 turns the whole surface
        // reflective as it recedes, which is the cue that says water rather than wet stone.
        float fres = pow(1.0 - clamp(dot(N,V),0.0,1.0), 3.0);
        vec3 R = reflect(-V, N);
        vec3 sky = mix(uSkyLow, uSkyHigh, clamp(R.y*2.4, 0.0, 1.0));
        // the reflection is capped and dimmed: at grazing angles an uncapped sky mix
        // turned the whole river into a pale grey road
        // the sky may brighten the surface but must not wash the hue out of it: the
        // mix is capped and the base hue is pulled back in afterwards, because a
        // neutral grey river is what made this read as wet asphalt
        // with the double gamma gone the surface needs its reflection back, or it reads as wet
        // asphalt: the sky term is the only thing that tells the eye this is water and not tar.
        // the real surroundings where they were captured, the gradient as the fallback
        vec3 env = vec3(0.0);
        if(uEnvOn > 0.5) env = textureCube(uEnv, R).rgb;
        vec3 refl = mix(sky*0.85, env, uEnvOn*0.62);
        // the reflection is tinted toward the water's own colour: an untinted grey sky in the
        // mirror is what made a blocky surface read as slate paving
        refl *= vec3(0.70, 0.88, 0.92);
        // the water needs a colour of its own: at eye level the sky mix owned the whole surface
        // and it read as fog, at grazing angle it read as a shadow. The sky is a highlight now, not
        // the colour.
        vec3 col = mix(base, refl, 0.15 + 0.42*fres);
        // the 0.40 pull-back to the base colour was a guard against a grey road, written when the
        // shader was double-gamma-encoding. With that fixed it only drags the reflection back down,
        // which is why the surface still read as tar. 0.12 keeps it as a hue anchor, not a dimmer.
        col = mix(col, base, 0.12);
        // sun glint: a broken bright path where the sun reflects off the ripples
        vec3 H = normalize(uSunDir + V);
        // at 13 m on a phone the channel is about 400 px: a pow(160) lobe is a couple of
        // pixels wide and does not exist. Wide lobe, big mask, so the sun path is a band
        // of light on the water rather than a sparkle.
        float spec = pow(max(dot(N,H),0.0), 26.0);
        float specMask = smoothstep(0.18,0.80, vnoise(vec2(vW.x*0.55, vW.z*0.42)+uTime*0.22));
        col += vec3(1.0,0.95,0.82)*spec*specMask*0.90;   // broken glints, not pale scratches
        // large slow swell: metres across and seconds long, so the surface moves at a
        // distance instead of shimmering below the pixel grid
        float sw = sin(vW.x*0.34 + vW.z*0.27 + uTime*0.85)*0.5
                 + sin(vW.x*0.11 - vW.z*0.16 - uTime*0.41)*0.5;
        col *= 0.90 + 0.13*sw;
        // tree shade on the water: dark green-black bands where the bank canopy hangs
        // over the surface, open water between them
        float band = smoothstep(0.30,0.90, vnoise(vec2(vW.x*0.045+3.0, vW.z*0.045+7.0)));
        col = mix(col, col*vec3(0.40,0.50,0.46), band*0.55);
        // BLOCKY WATER: the surface is drawn as one-metre cells, each a flat shade, with a darker
        // seam between them. A mirror-smooth river is the one surface that still said "3D game"
        // next to a blocky bank; Minecraft's water is blocks at a level.
        vec2 wcell = floor(vW.xz);
        float wch = hash21(wcell);
        col *= 0.86 + wch*0.26;
        vec2 wf = fract(vW.xz);
        float wEdge = min(min(wf.x, 1.0-wf.x), min(wf.y, 1.0-wf.y));
        col = mix(col*0.74, col, smoothstep(0.0, 0.08, wEdge));
        // the bed shows through in the shallows at the bank, which is what makes it
        // read as water over ground rather than a flat surface
        // the bank is where the water has to stop being a road: near the edge the surface
        // has to be thin enough to show sand and stones under it, and to go translucent
        // the shallow end used to take 70% of the bed colour, which in a wide channel turned
        // the whole surface sand-pale. 0.28 keeps the shallow hint without owning the colour.
        col = mix(col, uBed*1.25, pow(1.0-depthT, 2.2)*0.34);
        col = mix(col, vec3(0.46,0.55,0.50), smoothstep(0.34,0.02,depthT)*0.30);
        // the waterline has to break in value against the bank, or the surface and the shore are one
        // pale mass. vE runs 0 in the channel, 1 at the bank.
        col *= mix(1.0, 0.68, smoothstep(0.72, 1.0, vE));
        // small broken surface highlights, not a smooth sheen
        float sp1 = vnoise(vec2(vW.x*7.0+uTime*0.9, vW.z*9.0-uTime*0.7));
        float sp2 = vnoise(vec2(vW.x*17.0-uTime*1.3, vW.z*13.0+uTime*1.1));
        col += vec3(0.16,0.18,0.15)*smoothstep(0.80,0.97,sp1)*0.10;
        col += vec3(0.22,0.23,0.20)*smoothstep(0.88,0.99,sp2)*0.07;
        // gentle value drift along the river
        col *= 0.94 + 0.10*sin(vW.x*0.07+vW.z*0.05);
        float glint = smoothstep(0.90,1.0, sh)*smoothstep(0.2,0.6, sin(vW.x*3.3+vW.z*2.7+uTime*0.7)*0.5+0.5);
        col += vec3(glint*0.04);
        // (a distance darkening was tried here and removed: water seen at a grazing angle goes
        // BRIGHTER, because it becomes a mirror of the sky. Darkening it made the river read as
        // wet tarmac, which is the exact failure the comments below were written about.)
        // NO second gamma: the uniforms are hex colours (already sRGB-ish) and this material
        // writes gl_FragColor directly, so the old pow(0.4545) encoded them twice and washed the
        // surface out to the sky's brightness. That was the ice look.
        col = clamp(col, 0.0, 1.0);
        // shore: the water darkens and thins into a ragged edge instead of stopping
        // on a ruler-straight line, so the bank line is broken by noise, not drawn
        float wobT = sin(vW.x*2.3+vW.z*2.1+uTime*1.3)*0.5+0.5;
        float nEdge = vnoise(vec2(vW.x*1.9, vW.z*1.9))*0.055 + vnoise(vec2(vW.x*5.3, vW.z*5.3))*0.022;
        float edge = vE + nEdge - 0.035;
        float wet = smoothstep(0.72,1.0,edge);
        col = mix(col, base*0.72, wet*0.55);
        float foamLine = smoothstep(0.90,1.0,edge) * smoothstep(0.55,0.95,wobT) * 0.55;
        col = mix(col, vec3(0.70,0.74,0.68), foamLine*0.16);
        // a wide transparent skirt: at 13 m the old 0.93-1.02 ramp was two pixels wide and
        // read as a cut line against the grass. The outer third now fades out.
        float alpha = 1.0 - smoothstep(0.86,1.03,edge);
        alpha *= mix(0.99, 0.82, smoothstep(0.86,1.03,vE));
        gl_FragColor=vec4(col, alpha);
      }`
  });
  const mesh=new THREE.Mesh(g,mat);
  mesh.name='water';
  mesh.renderOrder=2;
  // ---- one cube capture at boot, from the water's own position ----
  // Cost: six faces at 160 px, once, before the first playable frame. Nothing per frame except the
  // textureCube sample above. It is NOT re-captured as the player moves: the far bank and the canopy
  // do not change over a walk, and re-capturing would cost six scene renders per update.
  let ENV = null;
  function captureWaterEnv(){
    try{
      if(!g.boundingBox) g.computeBoundingBox();
      const c = g.boundingBox.getCenter(new THREE.Vector3());
      c.y = g.boundingBox.max.y + 1.4;
      ENV = new THREE.CubeCamera(0.5, 420, new THREE.WebGLCubeRenderTarget(160, {generateMipmaps:true, minFilter:THREE.LinearMipmapLinearFilter}));
      ENV.position.copy(c);
      scene.add(ENV);
      const wasVisible = mesh.visible;
      mesh.visible = false;
      ENV.update(renderer, scene);
      mesh.visible = wasVisible;
      mat.uniforms.uEnv.value = ENV.renderTarget.texture;
      mat.uniforms.uEnvOn.value = 1.0;
      window.__waterEnv = {x:+c.x.toFixed(1), y:+c.y.toFixed(1), z:+c.z.toFixed(1), size:160};
      return true;
    }catch(e){ window.__waterEnvErr = String(e).slice(0,120); return false; }
  }
  window.__captureWaterEnv = captureWaterEnv;
  return {mesh, mat, captureWaterEnv};
}

// ---------- sky + lights ----------
function buildSky(){
  const g=new THREE.SphereGeometry(420, 24, 14);
  const sxz=new THREE.Vector2(SUN_OFFSET.x, SUN_OFFSET.z).normalize();
  const m=new THREE.ShaderMaterial({
    side:THREE.BackSide, depthWrite:false, fog:false,
    uniforms:{
      uTop:{value:new THREE.Color(0x4d8cc6)}, uMid:{value:new THREE.Color(0xc4dae9)},
      uBot:{value:new THREE.Color(0xe9e5d4)}, uWarm:{value:new THREE.Color(0xf8cf98)},
      uSun:{value:sxz}
    },
    vertexShader:`varying float vY; varying vec3 vDir;
      void main(){ vDir=normalize(position); vY=vDir.y;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
    fragmentShader:`uniform vec3 uTop,uMid,uBot,uWarm; uniform vec2 uSun; varying float vY; varying vec3 vDir;
      void main(){
        float t=clamp(vY,0.0,1.0); float b=clamp(-vY*2.0,0.0,1.0);
        vec3 c=mix(uMid,uTop,pow(t,0.75)); c=mix(c,uBot,b);
        // the sun is low, so its warmth sits in a band at the horizon on its side
        vec2 h=normalize(vec2(vDir.x, vDir.z)+vec2(1e-5));
        float side=max(dot(h,uSun),0.0);
        float band=exp(-abs(vY)*6.5);
        c=mix(c,uWarm,pow(side,3.0)*band*0.80);
        gl_FragColor=vec4(c,1.0);}`
  });
  const mesh=new THREE.Mesh(g,m);
  mesh.name='sky';
  return mesh;
}

// ---------- clouds ----------
// One soft cloud layer: a single plane high overhead with procedural fbm in the
// fragment shader. No geometry shards and no angles to catch the light wrong.
// Hidden whenever the camera rises above it, so it never covers the island.
function buildClouds(){
  const g = new THREE.PlaneGeometry(7000, 7000, 1, 1);
  g.rotateX(Math.PI/2);
  const mat = new THREE.ShaderMaterial({
    transparent:true, depthWrite:false, fog:false, side:THREE.DoubleSide,
    uniforms:{ uTime:{value:0}, uSun:{value:new THREE.Vector2(SUN_OFFSET.x, SUN_OFFSET.z).normalize()} },
    vertexShader:[
      'varying vec3 vW;',
      'void main(){ vec4 w = modelMatrix * vec4(position,1.0); vW = w.xyz;',
      '  gl_Position = projectionMatrix * viewMatrix * w; }'
    ].join('\n'),
    fragmentShader:[
      'varying vec3 vW;',
      'uniform float uTime;',
      'uniform vec2 uSun;',
      'float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }',
      'float n2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);',
      '  float a = h21(i), b = h21(i+vec2(1.0,0.0)), c = h21(i+vec2(0.0,1.0)), d = h21(i+vec2(1.0,1.0));',
      '  return mix(mix(a,b,f.x), mix(c,d,f.x), f.y); }',
      'float fbm2(vec2 p){ float v = 0.0, a = 0.5;',
      '  for(int i=0;i<5;i++){ v += a * n2(p); p = p * 2.07 + 13.0; a *= 0.5; } return v; }',
      'void main(){',
      '  vec2 p = vW.xz * 0.00085 + vec2(uTime*0.0032, uTime*0.0019);',
      '  float w = fbm2(p + fbm2(p*0.55)*0.85);',
      '  float cover = smoothstep(0.52, 0.82, w);',
      '  float fade = 1.0 - smoothstep(1500.0, 2900.0, length(vW.xz));',
      '  float a = cover * fade * 0.80;',
      '  if(a < 0.004) discard;',
      '  vec3 col = mix(vec3(0.88,0.92,0.98), vec3(1.0,1.0,1.0), smoothstep(0.46,0.95,w));',
      '  vec2 hd = normalize(vW.xz + vec2(1e-5));',
      // the warm sun term at 0.55 turned single cloud patches into brown slabs hanging in the sky,
      // which read as floating debris in a still frame. Clouds are white with a warm edge, not tan.
      '  col = mix(col, vec3(1.0,0.97,0.92), pow(max(dot(hd,uSun),0.0),2.0)*0.22);',
      '  gl_FragColor = vec4(col, a); }'
    ].join('\n')
  });
  const mesh = new THREE.Mesh(g, mat);
  mesh.position.y = 215;
  mesh.frustumCulled = false;
  mesh.renderOrder = -5;
  mesh.name = 'clouds';
  return mesh;
}


// ---------- collision registry ----------
const COLLIDERS = [];   // {x,z,r}

// ---------- trees ----------
function planTrees(){
  const out=[];
  let tries=0;
  while(out.length<1400 && tries<110000){
    tries++;
    const x=rand(-HALF+8, HALF-8), z=rand(-HALF+8, HALF-8);
    const ri=riverInfo(x,z);
    if(ri.d < RIVER_HW+3.2) continue;
    if(Math.hypot(x-CAVE.x, z-CAVE.z) < CAVE.plateauR+9.0) continue;
    if(Math.hypot(x-SPAWN.x, z-SPAWN.z) < 5) continue;
    if(trailDist(x,z) < 2.6) continue;
    if(terrainHeight(x,z) < SEA_Y+1.5) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.6) continue;
    const dens=fbm(x*0.018+31, z*0.018+17, 3)*0.75 + fbm(x*0.06+7, z*0.06+3, 2)*0.25;
    if(dens<0.27) continue;
    const h=terrainHeight(x,z);
    const sl=Math.max(Math.abs(terrainHeight(x+1.5,z)-h), Math.abs(terrainHeight(x,z+1.5)-h));
    if(sl>1.1) continue;
    out.push({x:x, z:z, y:h, sca:rand(1.25,2.30), rotY:rand(0,Math.PI*2), broadleaf:rng()<0.3, v:rng(), dead:rng()<0.035});
  }
  return out;
}
let TREES = CHUNKED? [] : planTrees();
if(!CHUNKED) (function groveAroundSpawn(){
  const extra=[];
  for(let i=0;i<70;i++){
    const a=rand(0,Math.PI*2), r=rand(6,26);
    const x=SPAWN.x+Math.cos(a)*r, z=SPAWN.z+Math.sin(a)*r;
    if(Math.abs(x)>HALF-6||Math.abs(z)>HALF-6) continue;
    if(riverInfo(x,z).d < RIVER_HW+3) continue;
    if(trailDist(x,z) < 3.0) continue;
    if(terrainHeight(x,z) < SEA_Y+1.5) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.6) continue;
    if(Math.hypot(x-CAVE.x,z-CAVE.z) < CAVE.plateauR+5) continue;
    const h=terrainHeight(x,z);
    const sl=Math.max(Math.abs(terrainHeight(x+1.5,z)-h), Math.abs(terrainHeight(x,z+1.5)-h));
    if(sl>1.2) continue;
    extra.push({x:x, z:z, y:h, sca:rand(1.2,2.1), rotY:rand(0,Math.PI*2), broadleaf:rng()<0.35, v:rng(), dead:rng()<0.02});
  }
  TREES = TREES.concat(extra);
})();

// coarse grid so terrain can ask "is this spot under a canopy?" cheaply
const TREE_GRID = (function(){
  const cell=6, map=new Map();
  const key=(i,j)=>i+','+j;
  for(const t of TREES){
    const i=Math.floor(t.x/cell), j=Math.floor(t.z/cell);
    for(let di=-1;di<=1;di++)for(let dj=-1;dj<=1;dj++){
      const k=key(i+di,j+dj);
      if(!map.has(k)) map.set(k,[]);
      map.get(k).push(t);
    }
  }
  return {cell:cell, map:map, key:key};
})();
// 1 = open sun, lower = under a canopy
function canopyShade(x,z){
  const k=TREE_GRID.key(Math.floor(x/TREE_GRID.cell), Math.floor(z/TREE_GRID.cell));
  const list=TREE_GRID.map.get(k);
  if(!list) return 1;
  let sh=1;
  for(const t of list){
    const d=Math.hypot(x-t.x, z-t.z);
    const r=1.5+t.sca*1.15;
    if(d<r) sh=Math.min(sh, 0.62 + 0.38*(d/r));
  }
  return sh;
}

function buildForest(){
  const parts=[];
  const m4=new THREE.Matrix4(), q=new THREE.Quaternion(), sc=new THREE.Vector3(), tr=new THREE.Vector3(), e=new THREE.Euler();
  const coneGeos=[];
  for(let i=0;i<5;i++) coneGeos.push(new THREE.ConeGeometry(1,1,8,1,true));
  const blobGeo=new THREE.IcosahedronGeometry(1,0);

  function trunk(x,y,z,h,r0,r1,lean,rotY){
    const g=new THREE.CylinderGeometry(r1,r0,h,5,1,true);
    m4.compose(tr.set(x,y+h/2,z), q.setFromEuler(e.set(lean*Math.cos(rotY),rotY,lean*Math.sin(rotY))), sc.set(1,1,1));
    parts.push({geo:g, matrix:m4.clone(), color:0x4a3628, jitter:0.22});
  }

  for(const t of TREES){
    const x=t.x, z=t.z, h=t.y, sca=t.sca, rotY=t.rotY;
    const tint=0.86+0.28*hash2(Math.round(x*3), Math.round(z*3));

    if(t.broadleaf){
      trunk(x, h, z, 2.9*sca, 0.30*sca, 0.16*sca, 0.05, rotY);
      for(let i=0;i<2;i++){
        const a=rotY+i*2.4;
        const g=new THREE.CylinderGeometry(0.07*sca,0.12*sca,1.5*sca,5,1,true);
        m4.compose(tr.set(x+Math.cos(a)*0.42*sca, h+2.35*sca, z+Math.sin(a)*0.42*sca),
                   q.setFromEuler(e.set(0.55*Math.sin(a), a, -0.55*Math.cos(a))), sc.set(1,1,1));
        parts.push({geo:g, matrix:m4.clone(), color:0x463327, jitter:0.2});
      }
      const blobs=5;
      for(let i=0;i<blobs;i++){
        const a=rotY+i*(Math.PI*2/blobs)+0.4;
        const rr=(i===0?0:0.75)*sca*rand(0.85,1.15);
        const s=(i===0? 1.85 : rand(1.05,1.5))*sca;
        m4.compose(tr.set(x+Math.cos(a)*rr, h+(3.25+(i===0?0.65:rand(-0.15,0.35)))*sca, z+Math.sin(a)*rr),
                   q.setFromEuler(e.set(rand(0,3),rand(0,3),rand(0,3))),
                   sc.set(s*rand(0.95,1.25), s*rand(0.75,0.95), s*rand(0.95,1.25)));
        const shade=0.78+0.34*hash2(i*7+Math.round(x), Math.round(z*3));
        const c=new THREE.Color(0x4b7a33).multiplyScalar(shade*tint);
        parts.push({geo:blobGeo, matrix:m4.clone(), color:c.getHex(), jitter:0.26});
      }
    } else {
      trunk(x, h, z, 3.2*sca, 0.24*sca, 0.11*sca, 0.03, rotY);
      if(t.dead){
        // bare storm-killed tree: trunk plus a few snapped limbs
        for(let i=0;i<4;i++){
          const a=rotY+i*1.7+rand(-0.3,0.3);
          const bh=rand(1.1,2.2)*sca;
          const g=new THREE.CylinderGeometry(0.035*sca,0.075*sca,bh,5,1,true);
          m4.compose(tr.set(x+Math.cos(a)*bh*0.34, h+(1.7+i*0.45)*sca, z+Math.sin(a)*bh*0.34),
                     q.setFromEuler(e.set(0.9*Math.sin(a), a, -0.9*Math.cos(a))), sc.set(1,1,1));
          parts.push({geo:g, matrix:m4.clone(), color:0x53412f, jitter:0.2});
        }
      } else {
      // three silhouettes: slim spruce, full spruce, wide fir
      const shape=t.v;
      const slim= shape<0.34? 0.86 : (shape>0.72? 1.14 : 1.0);
      const tall= shape<0.34? 1.16 : (shape>0.72? 0.88 : 1.0);
      const tiers=[[1.10,0.60,2.45,0.00],[1.32,1.15,2.40,0.00],[1.18,1.85,2.20,0.00],[0.92,2.55,2.00,0.00],[0.60,3.20,1.75,0.00]];
      const nt = shape<0.34? 5 : (shape>0.72? 4 : 5);
      for(let i=0;i<nt;i++){
        const tt=tiers[i];
        const rad=tt[0]*sca*slim*rand(0.90,1.10), hh=tt[2]*sca*tall*rand(0.90,1.12);
        const yy=h+tt[1]*sca*tall+tt[3]*sca;
        const lean=0.05*Math.sin(rotY+i);
        m4.compose(tr.set(x+Math.sin(rotY+i)*0.08*sca, yy+hh*0.5, z+Math.cos(rotY+i)*0.08*sca),
                   q.setFromEuler(e.set(lean,rotY+i*0.9,lean*0.7)), sc.set(rad,hh,rad));
        const shade=(0.82+0.3*hash2(i*13+Math.round(x*3), Math.round(z*3)))*tint;
        const base=i<2?0x2f5c2b:0x3a6b31;
        const c=new THREE.Color(base).multiplyScalar(shade);
        parts.push({geo:coneGeos[i%5], matrix:m4.clone(), color:c.getHex(), jitter:0.24});
      }
      }
    }
    COLLIDERS.push({x:x, z:z, r:0.6*sca});
  }
  const geo=mergeParts(parts);
  const mesh=new THREE.Mesh(geo, new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true}));
  mesh.name='trees';

  // soft contact shadows so trunks sit on the ground instead of floating
  const group=new THREE.Group();
  group.name='forest';
  group.add(mesh);
  group.add(buildTreeShadows());
  return group;
}

function buildTreeShadows(){
  const pos=[], idx=[];
  const SEG=9;
  let v=0;
  for(const t of TREES){
    const r=(t.broadleaf?1.5:1.15)*t.sca;
    const y=t.y+0.03;
    pos.push(t.x, y, t.z);
    for(let i=0;i<SEG;i++){
      const a=i/SEG*Math.PI*2;
      pos.push(t.x+Math.cos(a)*r, y, t.z+Math.sin(a)*r);
    }
    for(let i=0;i<SEG;i++){
      idx.push(v, v+1+i, v+1+((i+1)%SEG));
    }
    v+=SEG+1;
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setIndex(idx);
  const m=new THREE.MeshBasicMaterial({color:0x1d2a16, transparent:true, opacity:0.28, depthWrite:false});
  const mesh=new THREE.Mesh(g,m);
  mesh.name='treeShadows';
  mesh.renderOrder=1;
  return mesh;
}

// ---------- rocks ----------
function buildRocks(){
  const parts=[];
  const base=new THREE.IcosahedronGeometry(1,0);
  const baseHi=new THREE.IcosahedronGeometry(1,1);   // big stones get real facets, not four flat planes
  const baseRound=new THREE.IcosahedronGeometry(1,2); // stones he can walk up to: round, not wedges
  const m4=new THREE.Matrix4(), q=new THREE.Quaternion(), sc=new THREE.Vector3(), tr=new THREE.Vector3(), e=new THREE.Euler();
  for(let i=0;i<150;i++){
    const x=rand(-HALF+5, HALF-5), z=rand(-HALF+5, HALF-5);
    const ri=riverInfo(x,z);
    if(ri.d < RIVER_HW+1.2) continue;
    const dc=Math.hypot(x-CAVE.x, z-CAVE.z);
    if(dc < CAVE.plateauR+4) continue;
    if(trailDist(x,z) < 3.0) continue;
    if(terrainHeight(x,z) < SEA_Y+1.5) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.6) continue;
    const h=terrainHeight(x,z);
    const big = rng()<0.13;
    const s = big? rand(1.0,1.9) : rand(0.35,0.95);
    m4.compose(tr.set(x,h+s*0.20,z), q.setFromEuler(e.set(rand(0,3),rand(0,3),rand(0,3))), sc.set(s*rand(0.8,1.3), s*rand(0.55,0.95), s*rand(0.8,1.3)));
    // forest stone: warm grey-brown with moss and damp, never chalk
    const rp = rng();
    const rcol = rp<0.30 ? 0x44483b : (rp<0.62 ? 0x514c40 : 0x5c5346);
    parts.push({geo: big? baseHi : base, matrix:m4.clone(), color: rcol, jitter:0.34});
    if(big && s>1.4) COLLIDERS.push({x, z, r:s*0.8});
  }
  // pebbles and small stones along the river banks
  let peb=0, pt=0;
  while(peb<420 && pt<9000){
    pt++;
    const x=rand(-HALF+4, HALF-4), z=rand(-HALF+4, HALF-4);
    const ri=riverInfo(x,z);
    if(ri.d < RIVER_HW+0.30 || ri.d > RIVER_HW+3.4) continue;
    if(terrainHeight(x,z) < SEA_Y+0.6) continue;
    const h=terrainHeight(x,z);
    const s2=rand(0.10,0.42);
    m4.compose(tr.set(x,h+s2*0.3,z), q.setFromEuler(e.set(rand(0,3),rand(0,3),rand(0,3))), sc.set(s2*1.3,s2*0.7,s2*1.3));
    // bank stones sit in wet shade: darker and greener than the rock faces
    parts.push({geo:base, matrix:m4.clone(), color: rng()<0.45?0x4b4d40:0x5a5648, jitter:0.30});
    peb++;
  }
  const geo=mergeParts(parts);
  const mesh=new THREE.Mesh(geo, new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true}));
  mesh.name='rocks';
  return mesh;
}

// ---------- cave ----------
const DOOR_ANGLE = Math.atan2(SPAWN.z-CAVE.z, SPAWN.x-CAVE.x);
const DOOR_HALF  = 0.42;

function angDiff(a,b){ let d=a-b; while(d>Math.PI)d-=Math.PI*2; while(d<-Math.PI)d+=Math.PI*2; return d; }

function caveShellGeometry(rx,ry,rz,rings,segs,scale,amp){
  const pos=[], col=[];
  const pt=(th,ph)=>{
    const st=Math.sin(th);
    const n=fbm(Math.cos(ph)*1.6+3.1, Math.sin(ph)*1.6+th*2.4+7.7, 3);
    const k=1+(n-0.5)*amp;
    return [ rx*scale*k*st*Math.cos(ph), ry*scale*k*Math.cos(th), rz*scale*k*st*Math.sin(ph) ];
  };
  // one circular hole for the door tunnel; everything else is a closed room
  const doorPt=[rx*scale*0.99*Math.cos(DOOR_ANGLE), 2.3, rz*scale*0.99*Math.sin(DOOR_ANGLE)];
  const skipPt=(c)=>{
    const dx=c[0]-doorPt[0], dy=c[1]-doorPt[1], dz=c[2]-doorPt[2];
    return (dx*dx+dy*dy+dz*dz) < 2.55*2.55;
  };
  // the pale grey here was what read as a pipe flange round the mouth: the shell has to
  // sit in the same family as the boulders he sees it through
  const cA=new THREE.Color(0x3a3c36), cB=new THREE.Color(0x56584f), cMoss=new THREE.Color(0x38442f);
  const push=(a,b,c)=>{
    pos.push(a[0],a[1],a[2], b[0],b[1],b[2], c[0],c[1],c[2]);
    const yy=(a[1]+b[1]+c[1])/3, xx=(a[0]+b[0]+c[0])/3, zz=(a[2]+b[2]+c[2])/3;
    const t=clamp01(yy/(ry*scale));
    const nz=fbm(xx*0.6+13, zz*0.6+5, 2);
    const cc=cA.clone().lerp(cB, 0.25+0.75*nz);
    if(t>0.55 && nz>0.5) cc.lerp(cMoss, Math.min(0.5,(t-0.55)*1.4));
    const j=0.92+0.16*hash2(Math.round(xx*5), Math.round(zz*5));
    col.push(cc.r*j,cc.g*j,cc.b*j, cc.r*j,cc.g*j,cc.b*j, cc.r*j,cc.g*j,cc.b*j);
  };
  for(let i=0;i<rings;i++){
    const t0=i/rings*Math.PI*0.5, t1=(i+1)/rings*Math.PI*0.5;
    for(let j=0;j<segs;j++){
      const p0=j/segs*Math.PI*2, p1=(j+1)/segs*Math.PI*2;
      const A=pt(t0,p0), B=pt(t0,p1), C=pt(t1,p0), D=pt(t1,p1);
      const cen=[(A[0]+B[0]+C[0]+D[0])/4,(A[1]+B[1]+C[1]+D[1])/4,(A[2]+B[2]+C[2]+D[2])/4];
      if(skipPt(cen)) continue;
      push(A,B,C); push(B,D,C);
    }
  }
  // skirt: a short wall from the equator down past the floor, so the shell meets
  // the floor with no gap and you never see out under the wall
  {
    const th=Math.PI*0.5;
    for(let j=0;j<segs;j++){
      const p0=j/segs*Math.PI*2, p1=(j+1)/segs*Math.PI*2;
      const A=pt(th,p0), B=pt(th,p1);
      if(skipPt([(A[0]+B[0])/2,-0.9,(A[2]+B[2])/2])) continue;
      const A2=[A[0]*0.985,-2.0,A[2]*0.985], B2=[B[0]*0.985,-2.0,B[2]*0.985];
      push(A,B,B2); push(A,B2,A2);
    }
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col,3));
  g.computeVertexNormals();
  return g;
}

function caveInteriorMaterial(glowPos, mouthPos, side){
  return new THREE.ShaderMaterial({
    vertexColors:true, side: side||THREE.DoubleSide, fog:false,
    uniforms:{
      uGlowPos:{value:new THREE.Vector3(glowPos[0],glowPos[1],glowPos[2])},
      uMouthPos:{value:new THREE.Vector3(mouthPos[0],mouthPos[1],mouthPos[2])},
      uGlowCol:{value:new THREE.Color(0xffc07a)}
    },
    vertexShader:`
      varying vec3 vW; varying vec3 vC;
      void main(){ vC=color; vec4 wp=modelMatrix*vec4(position,1.0); vW=wp.xyz;
        gl_Position=projectionMatrix*viewMatrix*wp; }`,
    fragmentShader:`
      uniform vec3 uGlowPos,uMouthPos,uGlowCol; varying vec3 vW; varying vec3 vC;
      void main(){
        float d=distance(vW,uGlowPos);
        float dm=distance(vW,uMouthPos);
        float lit = 0.66 + 1.42/(1.0+d*d*1.15) + 0.40/(1.0+dm*dm*0.42);
        // neutral cool rock, warming only in the pocket right around the crystals
        vec3 tint = mix(vec3(0.72,0.76,0.88), uGlowCol, clamp((lit-0.85)*1.15,0.0,1.0));
        // two scales of mottle: one per vertex, one on a 40 cm world grid, so the shell
        // reads as broken rock at arm's length instead of a smooth painted tunnel
        float n1 = fract(sin(dot(vC,vec3(91.7,37.3,17.1)))*43758.5453);
        vec3 cell = floor(vW*2.4);
        float n2 = fract(sin(dot(cell,vec3(12.9898,78.233,37.719)))*43758.5453);
        float n3 = fract(sin(dot(floor(vW*0.9),vec3(39.346,11.135,83.155)))*43758.5453);
        float facet = 0.60 + 0.30*n1 + 0.34*n2 + 0.26*n3;
        // damp patches pick up a colder, greener cast; dry faces stay neutral
        vec3 mottle = mix(vec3(1.0), vec3(0.88,0.97,0.90), smoothstep(0.55,0.95,n3)*0.7);
        vec3 col = vC*lit*tint*facet*mottle;
        col = pow(clamp(col,0.0,1.0), vec3(0.65));   // lift the darks so rock reads, not void
        gl_FragColor=vec4(col, 1.0);
      }`
  });
}

let CAVE_GROUP = null;   // the cave group, so the facade can be attached once assets exist
// buildCave runs at module load, BEFORE the asset table is filled, so loadAsset("cave_entrance")
// throws there and the facade silently never appeared. It is attached from 05b-boot instead.
function attachCaveFacade(group){
  if(!group) return false;
  const dcx=Math.cos(DOOR_ANGLE), dcz=Math.sin(DOOR_ANGLE);
  // ---- Garo's cave facade (batch 2) ----
  // cave_entrance.glb: 15 m wide, 9 m tall, 6 m deep, opening 5 m wide facing +Z. Its own dark
  // backing wall (18 triangles, linear 0.007/0.009/0.011 = #14171B) is a painted "inside" that
  // reads as a black slab behind a real mouth, so those triangles are cut out and the model is
  // joined to the interior the game already has. The model's own z runs -4.5..+1.5, so the
  // facade's back sits at FACADE_D-4.5 from the cave centre; at 13.5 that is 2.9 m inside the
  // shell surface at the door, which also puts its back corners (11.7 m out) inside the dome so
  // no slot of daylight shows between the facade and the shell.
  let facadeOK = false;
  const FACADE_D = 12.9;
  try{
    const fac = loadAsset('cave_entrance', {fresh:true});
    const DARK = [0.007, 0.009, 0.011];
    let cut = 0;
    const keep = [];
    fac.traverse(o=>{ if(o.isMesh && o.geometry) keep.push(o); });
    for(const o of keep){
      const geo = o.geometry, col = geo.attributes.color, posA = geo.attributes.position;
      if(!col){ continue; }
      const idx = geo.index ? geo.index.array : null;
      const nTri = (idx ? idx.length : posA.count)/3;
      const P = [], C = [];
      const dark = (i)=>Math.abs(col.getX(i)-DARK[0])<0.004 && Math.abs(col.getY(i)-DARK[1])<0.004 && Math.abs(col.getZ(i)-DARK[2])<0.004;
      for(let t=0;t<nTri;t++){
        const a = idx?idx[t*3]:t*3, b = idx?idx[t*3+1]:t*3+1, c = idx?idx[t*3+2]:t*3+2;
        if(dark(a) && dark(b) && dark(c)){ cut++; continue; }
        for(const i of [a,b,c]){
          P.push(posA.getX(i), posA.getY(i), posA.getZ(i));
          C.push(col.getX(i), col.getY(i), col.getZ(i));
        }
      }
      const g2 = new THREE.BufferGeometry();
      g2.setAttribute('position', new THREE.Float32BufferAttribute(P,3));
      g2.setAttribute('color', new THREE.Float32BufferAttribute(C,3));
      g2.computeVertexNormals();
      o.geometry = g2;
    }
    // The GLB's own material is a lit standard material and its greys came out white plaster
    // against this world's rock. Same family as the cave stone instead: flat-shaded lambert,
    // vertex colours kept, and the whole thing pulled down to the grey the boulders use.
    const facMat = new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true, color:0x8a8a82});
    fac.traverse(o=>{ if(o.isMesh){ o.material = facMat; o.castShadow = true; o.receiveShadow = true; } });
    fac.scale.setScalar(0.92);
    fac.position.set(dcx*FACADE_D, -1.35, dcz*FACADE_D);   // the bottom row is buried, the shelf slopes
    fac.rotation.y = Math.PI/2 - DOOR_ANGLE;                // the model's +Z faces out of the mouth
    fac.updateMatrixWorld(true);
    group.add(fac);
    facadeOK = true;
    window.__caveFacade = {cut:cut, d:FACADE_D};
  }catch(e){
    try{ console.error('[cave] facade not placed: '+e); }catch(e2){}
  }
  if(!facadeOK){
    // the old plug: only without the facade, which would otherwise sit in front of it as a
    // black wall 1.7 m inside the mouth
    const capG = new THREE.CircleGeometry(3.1, 20);
    const cap = new THREE.Mesh(capG, new THREE.MeshBasicMaterial({color:0x04050a}));
    cap.position.set(dcx*10.2, 2.10, dcz*10.2);
    cap.rotation.y = Math.atan2(dcx, dcz);
    group.add(cap);
  } else {
    // collision: the walls either side of the opening, never the opening itself. The player's
    // collision model is circles, so these are circles along the front face plane.
    const px2 = -dcz, pz2 = dcx;                 // along the facade's width
    const faceD = FACADE_D + 1.5;                // its front face
    for(let u=-7.2; u<=7.21; u+=1.6){
      if(Math.abs(u) < 2.6) continue;            // the opening: 5 m wide, walk straight in
      COLLIDERS.push({x: CAVE.x + dcx*faceD + px2*u, z: CAVE.z + dcz*faceD + pz2*u, r: 1.05});
    }
  }

  return facadeOK;
}

function buildCave(){
  const group=new THREE.Group();
  group.name='cave';
  group.position.set(CAVE.x, CAVE_Y, CAVE.z);

  const R=CAVE.rx, H=CAVE.ry;
  const m4=new THREE.Matrix4(), q=new THREE.Quaternion(), sc=new THREE.Vector3(), tr=new THREE.Vector3(), e=new THREE.Euler();
  const dcx=Math.cos(DOOR_ANGLE), dcz=Math.sin(DOOR_ANGLE);
  const glowW=[CAVE.x+dcx*3.4, CAVE_Y+2.4, CAVE.z+dcz*3.4];
  const mouthW=[CAVE.x+dcx*R*0.85, CAVE_Y+1.5, CAVE.z+dcz*R*0.85];

  const shellMat=caveInteriorMaterial(glowW, mouthW, THREE.DoubleSide);
  const floorMat=caveInteriorMaterial(glowW, mouthW, THREE.DoubleSide);

  // the inside is a surface a player stands in, so it gets more subdivision than the
  // outside needs: at 14x44 the facets read as big flat triangles at arm's length
  const inner=caveShellGeometry(R*0.96, H*0.84, R*0.96, 22, 64, 1.0, 0.12);
  group.add(new THREE.Mesh(inner, shellMat));

  // the throat is the first thing he sees from inside: 16 segments put metre-wide flat
  // faces right in his face, so it gets a lot more of them. It also has to be the same
  // rock as the rest of the interior - a plain dark Lambert cylinder read as brown
  // cardboard, because nothing in it varies and nothing in it is lit like stone.
  const throat=new THREE.CylinderGeometry(2.55, 2.30, 7.0, 40, 8, true);
  throat.rotateX(Math.PI/2);
  throat.translate(0,0,-3.5);
  {
    const tp=throat.attributes.position, tc=new Float32Array(tp.count*3);
    for(let i=0;i<tp.count;i++){
      const x=tp.getX(i), y=tp.getY(i), z=tp.getZ(i);
      const n=0.5+0.5*Math.sin(x*3.1+y*2.3+z*4.7);
      const m=0.5+0.5*Math.sin(x*7.7+z*9.1+y*5.3);
      // the shader lifts darks (pow 0.65), so the tunnel stone has to start almost black
      // or it reads as a pale concrete collar round the mouth from the trail
      const v=0.030+0.025*n+0.015*m;
      tc[i*3]=v*0.92; tc[i*3+1]=v*0.96; tc[i*3+2]=v*1.10;
    }
    throat.setAttribute('color', new THREE.BufferAttribute(tc,3));
  }
  const throatMesh=new THREE.Mesh(throat, shellMat);
  throatMesh.position.set(dcx*12.6, 2.30, dcz*12.6);
  throatMesh.rotation.y = Math.atan2(dcx, dcz);
  group.add(throatMesh);



  // floor: a jittered slab of packed earth with rock debris on it, so it does not
  // read as a flat disc with a hard rim
  const fl=new THREE.CircleGeometry(R*0.99, 36);
  fl.rotateX(-Math.PI/2);
  {
    const fp=fl.attributes.position;
    for(let i=0;i<fp.count;i++){
      const x=fp.getX(i), z=fp.getZ(i);
      const rr=Math.hypot(x,z);
      if(rr>0.001){
        const k=1+(fbm(x*0.35+11, z*0.35+5, 2)-0.5)*0.18;
        fp.setX(i, x*k); fp.setZ(i, z*k);
      }
      fp.setY(i, (fbm(x*0.5+3, z*0.5+9, 2)-0.5)*0.22);
    }
    const flc=new Float32Array(fp.count*3);
    const fc=new THREE.Color(0x4b463d), fd=new THREE.Color(0x272219);
    for(let i=0;i<fp.count;i++){
      const x=fp.getX(i), z=fp.getZ(i);
      const rr=Math.min(1, Math.hypot(x,z)/(R*0.99));
      const n2=fbm(x*0.55+21, z*0.55+13, 2);
      const cc=fc.clone().lerp(fd, 0.30+0.45*n2+0.25*rr);
      flc[i*3]=cc.r; flc[i*3+1]=cc.g; flc[i*3+2]=cc.b;
    }
    fl.setAttribute('color', new THREE.BufferAttribute(flc,3));
  }
  // the cave stands on open terrain, so the world's own green ground sits at the same
  // height as this slab and z-fights with it: the inside was a speckled mix of dirt and
  // grass. polygon offset makes the slab win the depth test without moving it, so the
  // player still stands on the terrain he walks on and does not sink into the floor.
  const floor=new THREE.Mesh(fl, new THREE.MeshLambertMaterial({vertexColors:true, color:0xffffff, side:THREE.DoubleSide, flatShading:true,
    polygonOffset:true, polygonOffsetFactor:-2, polygonOffsetUnits:-4}));
  floor.position.y=0.09;
  group.add(floor);

  // rubble on the cave floor
  {
    const parts2=[];
    const bb=new THREE.IcosahedronGeometry(1,0);
    for(let i=0;i<26;i++){
      const a=rand(0,Math.PI*2), rr=rand(1.0,R*0.46);
      if(Math.abs(angDiff(a,DOOR_ANGLE))<1.45) continue;
      const s3=rand(0.20,0.70);
      m4.compose(tr.set(Math.cos(a)*rr, s3*0.30, Math.sin(a)*rr),
                 q.setFromEuler(e.set(rand(0,3),rand(0,3),rand(0,3))),
                 sc.set(s3*rand(1.0,1.6), s3*rand(0.45,0.8), s3*rand(1.0,1.6)));
      parts2.push({geo:bb, matrix:m4.clone(), color: i%3? 0x3c352c : 0x484034, jitter:0.24});
    }
    group.add(new THREE.Mesh(mergeParts(parts2), new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true})));
  }

  // glowing crystals deep inside
  const crys=new THREE.Group();
  const ccol=[new THREE.Color(0xff7a2e), new THREE.Color(0xffc266), new THREE.Color(0xfff0c4)];
  // one faceted crystal: an octahedron stretched into a prism-like spike, with a
  // per-face brightness so each facet catches the glow differently
  const makeCrystal=(len,rad,ci)=>{
    const g=new THREE.OctahedronGeometry(1,0);
    const p=g.attributes.position, col=new Float32Array(p.count*3);
    const base=ccol[ci%3];
    for(let f=0;f<p.count;f+=3){
      const bright=0.34+0.66*Math.pow(rng(),0.7);
      const c=base.clone().multiplyScalar(bright);
      for(let k=0;k<3;k++){ col[(f+k)*3]=c.r; col[(f+k)*3+1]=c.g; col[(f+k)*3+2]=c.b; }
    }
    g.setAttribute('color', new THREE.BufferAttribute(col,3));
    const m=new THREE.Mesh(g, new THREE.MeshBasicMaterial({vertexColors:true}));
    m.scale.set(rad, len, rad);
    return m;
  };
  for(let i=0;i<14;i++){
    const s2=rand(0.13,0.26);
    const m=makeCrystal(s2*rand(2.0,3.8), s2*rand(0.85,1.15), i);
    const a=rand(0,Math.PI*2), rr=rand(0,0.78);
    m.position.set(Math.cos(a)*rr, rand(0.06,0.34), Math.sin(a)*rr);
    m.rotation.set(rand(-0.30,0.30), rand(0,3), rand(-0.30,0.30));
    crys.add(m);
  }
  // a few small crystals at the base, brighter, so the cluster has depth
  for(let i=0;i<7;i++){
    const s2=rand(0.08,0.13);
    const m=makeCrystal(s2*rand(1.6,2.6), s2, 2);
    const a=rand(0,Math.PI*2), rr=rand(0.55,1.05);
    m.position.set(Math.cos(a)*rr, rand(0.02,0.10), Math.sin(a)*rr);
    m.rotation.set(rand(-0.4,0.4), rand(0,3), rand(-0.4,0.4));
    crys.add(m);
  }
  // rock base the crystals grow out of
  {
    const baseG=new THREE.IcosahedronGeometry(1,0);
    const bm=new THREE.Mesh(baseG, new THREE.MeshLambertMaterial({color:0x3a332b, flatShading:true}));
    bm.scale.set(1.05,0.30,1.00); bm.position.y=0.06; crys.add(bm);
  }
  crys.position.set(dcx*3.4, 0.06, dcz*3.4);
  group.add(crys);

  const pl2=new THREE.PointLight(0xffc27a, 1.9, 22, 1.7);
  pl2.position.set(glowW[0]-CAVE.x, 2.0, glowW[2]-CAVE.z);
  group.add(pl2);

  // ---- rocky hill built from packed boulders ----
  const parts=[];
  // BLOCKY CAVE: these were icosahedron spheres. At 2.5-3 m across the courses fused into one
  // smooth brown dome that sat in a blocky forest like a bread roll. Every cave stone is a cube
  // now, so the landmark is built out of blocks like everything else. No sphere path is left.
  const base=new THREE.BoxGeometry(1,1,1);
  const baseHi=new THREE.BoxGeometry(1,1,1);
  const baseRound=new THREE.BoxGeometry(1,1,1);
  const rock=(x,y,z,sx,sy,sz,color,jit)=>{
    m4.compose(tr.set(x,y,z), q.setFromEuler(e.set(rand(0,3),rand(0,3),rand(0,3))), sc.set(sx,sy,sz));
    // the jambs and the lintel are the stones a player stands next to at the mouth: they get
    // a much denser sphere so the inside of the cave is not a handful of flat wedges
    const vol = sx*sy*sz;
    parts.push({geo:(vol > 6 ? baseRound : vol > 2.2 ? baseHi : base), matrix:m4.clone(), color, jitter:jit});
  };
  // these sit under a sun plus a strong hemisphere fill, so the base colour has to be
  // much darker than the stone it should read as: at 0x3b382f and up it came out chalk
  const rockCols=[0x3b382f,0x443f35,0x4b463a,0x332f28];
  const mossy=[0x35402c,0x3d4530];
  const rings=9;
  for(let i=0;i<rings;i++){
    const elev=((i+0.55)/rings)*Math.PI*0.5;
    const rBase=R*Math.cos(elev)*1.16;
    const y=H*Math.sin(elev) + (i>=rings-3? 2.2 : 0);
    const r=rBase;
    const n=Math.max(9, Math.round((Math.PI*2*r)/2.5));
    for(let j=0;j<n;j++){
      const a=j/n*Math.PI*2 + i*0.41;
      const dp=Math.abs(angDiff(a,DOOR_ANGLE));
      const ragged=0.34 + 0.12*hash2(i*7+3, j*11+5) + (y<3.2?0.20:0);
      if(dp<ragged && y<6.4) continue;
      const s=Math.max(1.4, Math.min(3.0, (Math.PI*2*r/n)*0.80));
      // damp moss on the low course, dry stone above
      const lowCol = y<3.6 ? mossy[(i+j)%2] : rockCols[(i*3+j)%4];
      rock(Math.cos(a)*r, y+s*0.12, Math.sin(a)*r,
           s*rand(0.9,1.25), s*rand(0.6,0.95), s*rand(0.9,1.25), lowCol, 0.24);
    }
  }
  // door jambs + lintel
  const px=-dcz, pz=dcx;
  for(const sgn of [-1,1]){
    rock(dcx*R*0.92 + px*6.4*sgn, 2.8, dcz*R*0.92 + pz*6.4*sgn, 2.2, 3.6, 2.2, 0x4a463c, 0.18);
    rock(dcx*R*1.00 + px*8.0*sgn, 1.0, dcz*R*1.00 + pz*8.0*sgn, 2.4, 1.9, 2.4, 0x3b382f, 0.20);
  }
  rock(dcx*R*0.76, 7.9, dcz*R*0.76, 4.0, 1.7, 3.0, 0x4f4a3e, 0.16);
  // a ragged ring of stones round the mouth. The shell's own door hole has a clean edge,
  // and a clean edge at an entrance reads as a pipe flange: these break it up, uneven in
  // size, angle and colour, so no ring survives.
  {
    const doorX=dcx*R*0.99, doorZ=dcz*R*0.99, doorY=2.3;
    const perpX=-dcz, perpZ=dcx, N=15;
    for(let k=0;k<N;k++){
      const ph=(k/N)*Math.PI*2 + (srnd()-0.5)*0.30;
      // they frame the hole, they do not fill it: the opening is 2.55 across, so the
      // stone centres sit outside that radius and the stones stay under about a metre
      const rr=3.95 + (srnd()-0.5)*1.1;
      const s2=0.45 + srnd()*0.60;
      const px2=doorX + perpX*Math.cos(ph)*rr;
      const pz2=doorZ + perpZ*Math.cos(ph)*rr;
      const py2=Math.max(0.5, doorY + Math.sin(ph)*rr*0.94);
      const col2=(k%3===0)? mossy[k%2] : rockCols[(k*5)%4];
      rock(px2, py2, pz2, s2*(0.9+srnd()*0.5), s2*(0.8+srnd()*0.4), s2*(0.9+srnd()*0.5), col2, 0.26);
    }
  }
  rock(0, H*0.98, 0, 3.0, 1.6, 3.0, 0x453f36, 0.18);
  // talus at the foot
  for(let i=0;i<70;i++){
    const a=rand(0,Math.PI*2);
    if(Math.abs(angDiff(a,DOOR_ANGLE))<0.58+0.10*rng()) continue;
    const r=R*rand(0.95,1.20);
    const s=rand(0.45,1.25);
    rock(Math.cos(a)*r, s*0.30, Math.sin(a)*r, s*1.25, s*0.9, s*1.25, 0x47423a, 0.22);
  }
  let caveRockMat;
  if(typeof ROCK_MAT !== 'undefined' && ROCK_MAT){
    caveRockMat = ROCK_MAT.clone();
    caveRockMat.vertexColors = true;
    caveRockMat.flatShading = true;   // cubes: flat facets, no rounded shading on the cave
    caveRockMat.side = THREE.FrontSide;
    // the cliff stone is pale and warm; the cave has to sit in the same family but darker,
    // or it reads as a pile of bread rolls on a green hill
    caveRockMat.color = new THREE.Color(0x5f6064);
  } else {
    caveRockMat = new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true});
  }
  const shellMesh = new THREE.Mesh(mergeParts(parts), caveRockMat);
  shellMesh.castShadow = true; shellMesh.receiveShadow = true;
  group.add(shellMesh);
  CAVE_GROUP = group;

  return group;
}

function caveBlocked(x,z){
  const dx=x-CAVE.x, dz=z-CAVE.z;
  const r=Math.hypot(dx,dz);
  const inner=CAVE.rx*0.80, outer=CAVE.rx*1.06;
  if(r<inner || r>outer) return false;
  const a=Math.atan2(dz,dx);
  if(Math.abs(angDiff(a,DOOR_ANGLE))<0.18) return false;
  return true;
}


// ---------- fallen logs and stumps (cover you can crouch behind) ----------
function buildLogs(){
  const parts=[];
  const m4=new THREE.Matrix4(), q=new THREE.Quaternion(), sc=new THREE.Vector3(), tr=new THREE.Vector3(), e=new THREE.Euler();
  const logCols=[0x4a3a2a,0x554430,0x3f3226];
  const mossCols=[0x4f6b33,0x5a7438,0x44602c];
  let made=0, tries=0;
  while(made<54 && tries<4000){
    tries++;
    const x=rand(-HALF+10, HALF-10), z=rand(-HALF+10, HALF-10);
    if(riverInfo(x,z).d < RIVER_HW+2.0) continue;
    if(Math.hypot(x-CAVE.x,z-CAVE.z) < CAVE.plateauR+6) continue;
    if(Math.hypot(x-SPAWN.x,z-SPAWN.z) < 7) continue;
    if(trailDist(x,z) < 2.4) continue;
    if(terrainHeight(x,z) < SEA_Y+1.2) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.6) continue;
    const dens=fbm(x*0.02+61, z*0.02+9, 2);
    if(dens<0.34) continue;
    const h=terrainHeight(x,z);
    const len=rand(2.2,5.4), rad=rand(0.20,0.42);
    const yaw=rand(0,Math.PI*2);
    const g=new THREE.CylinderGeometry(rad*0.82, rad, len, 7, 1, false);
    g.rotateZ(Math.PI/2);
    m4.compose(tr.set(x, h+rad*0.80, z), q.setFromEuler(e.set(rand(-0.05,0.05), yaw, rand(-0.06,0.06))), sc.set(1,1,1));
    parts.push({geo:g, matrix:m4.clone(), color:logCols[Math.floor(rng()*3)], jitter:0.24});
    // moss cap along the top of the log
    const mg=new THREE.CylinderGeometry(rad*0.72, rad*0.72, len*0.92, 6, 1, false);
    mg.rotateZ(Math.PI/2);
    m4.compose(tr.set(x, h+rad*1.18, z), q.setFromEuler(e.set(0, yaw, 0)), sc.set(1,1,1));
    parts.push({geo:mg, matrix:m4.clone(), color:mossCols[Math.floor(rng()*3)], jitter:0.3});
    // a couple of colliders along the trunk so it blocks and hides
    const n=Math.max(2, Math.round(len/1.6));
    for(let i=0;i<n;i++){
      const f=(i/(n-1)-0.5)*len*0.8;
      COLLIDERS.push({x:x+Math.cos(yaw)*f, z:z-Math.sin(yaw)*f, r:rad*1.15});
    }
    made++;
  }
  // stumps
  for(let i=0;i<34;i++){
    const x=rand(-HALF+10, HALF-10), z=rand(-HALF+10, HALF-10);
    if(riverInfo(x,z).d < RIVER_HW+2.0) continue;
    if(Math.hypot(x-CAVE.x,z-CAVE.z) < CAVE.plateauR+6) continue;
    if(Math.hypot(x-SPAWN.x,z-SPAWN.z) < 6) continue;
    if(trailDist(x,z) < 2.0) continue;
    if(terrainHeight(x,z) < SEA_Y+1.2) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.6) continue;
    const h=terrainHeight(x,z);
    const rad=rand(0.28,0.55), hh=rand(0.35,0.95);
    const g=new THREE.CylinderGeometry(rad, rad*1.12, hh, 7, 1, false);
    m4.compose(tr.set(x, h+hh*0.5-0.06, z), q.setFromEuler(e.set(0, rand(0,3), 0)), sc.set(1,1,1));
    parts.push({geo:g, matrix:m4.clone(), color:0x51402e, jitter:0.22});
    const top=new THREE.CylinderGeometry(rad*0.92, rad*0.92, 0.08, 7, 1, false);
    m4.compose(tr.set(x, h+hh-0.02, z), q.setFromEuler(e.set(0, 0, 0)), sc.set(1,1,1));
    parts.push({geo:top, matrix:m4.clone(), color:0x8a7150, jitter:0.18});
    COLLIDERS.push({x:x, z:z, r:rad*1.15});
  }
  const mesh=new THREE.Mesh(mergeParts(parts), new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true}));
  mesh.name='logs';
  return mesh;
}

// ---------- bushes / undergrowth (future hiding cover) ----------
function buildBushes(){
  const parts=[];
  const blob=new THREE.IcosahedronGeometry(1,0);
  const m4=new THREE.Matrix4(), q=new THREE.Quaternion(), sc=new THREE.Vector3(), tr=new THREE.Vector3(), e=new THREE.Euler();
  let made=0, tries=0;
  while(made<150 && tries<8000){
    tries++;
    const x=rand(-HALF+6, HALF-6), z=rand(-HALF+6, HALF-6);
    const ri=riverInfo(x,z);
    if(ri.d < RIVER_HW+1.0) continue;
    if(Math.hypot(x-CAVE.x, z-CAVE.z) < CAVE.plateauR+1) continue;
    if(Math.hypot(x-SPAWN.x, z-SPAWN.z) < 4) continue;
    if(trailDist(x,z) < 3.2) continue;
    if(terrainHeight(x,z) < SEA_Y+1.1) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.2) continue;
    const dens=fbm(x*0.035+61, z*0.035+23, 2);
    if(dens<0.45) continue;
    const h=terrainHeight(x,z);
    const n=2+Math.floor(rng()*4);
    for(let i=0;i<n;i++){
      const s=rand(0.34,0.86);
      m4.compose(tr.set(x+rand(-0.8,0.8), h+0.30*s+rand(0,0.22), z+rand(-0.8,0.8)),
                 q.setFromEuler(e.set(rand(0,3),rand(0,3),rand(0,3))),
                 sc.set(s*rand(0.9,1.5), s*rand(0.7,1.0), s*rand(0.9,1.5)));
      parts.push({geo:blob, matrix:m4.clone(), color: i%2?0x3c6b32:0x315a2b, jitter:0.3});
    }
    made++;
  }
  const mesh=new THREE.Mesh(mergeParts(parts), new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true}));
  mesh.name='bushes';
  return mesh;
}

// ---------- grass ----------
function buildGrass(){
  const pos=[], col=[];
  const cBase=new THREE.Color(0x33501d), cMid=new THREE.Color(0x5f8a33), cTip=new THREE.Color(0xa9c46a);
  const cDry=new THREE.Color(0x9aa257);
  const c=new THREE.Color();
  function clump(x,y,z,s,tint){
    const nb=3+Math.floor(rng()*2);
    const rot0=rand(0,Math.PI*2);
    for(let k=0;k<nb;k++){
      const a=rot0+k*(Math.PI*2/nb)+rand(-0.3,0.3);
      const lean=rand(0.12,0.45);
      const bh=s*rand(0.55,1.05);
      const w=s*rand(0.060,0.100);
      const bx=x+Math.cos(a)*s*0.16, bz=z+Math.sin(a)*s*0.16;
      const tx=bx+Math.cos(a)*lean*bh, tz=bz+Math.sin(a)*lean*bh, ty=y+bh;
      const px=-Math.sin(a)*w, pz=Math.cos(a)*w;
      const tw=0.22;
      const b1=0.80+0.4*rng();
      // two triangles: base quad narrowing to a point
      pos.push(bx-px,y,bz-pz, bx+px,y,bz+pz, tx+px*tw,ty,tz+pz*tw);
      pos.push(bx+px,y,bz+pz, tx-px*tw,ty,tz-pz*tw, tx+px*tw,ty,tz+pz*tw);
      const dryK=rng()<0.10? 0.55 : 0;
      c.copy(cBase).lerp(cMid,0.15+0.5*tint); c.lerp(cDry,dryK); c.multiplyScalar(b1);
      col.push(c.r,c.g,c.b); col.push(c.r,c.g,c.b);
      c.copy(cMid).lerp(cTip,0.35+0.55*tint); c.lerp(cDry,dryK*1.4); c.multiplyScalar(b1);
      col.push(c.r,c.g,c.b);
      c.copy(cBase).lerp(cMid,0.15+0.5*tint); c.lerp(cDry,dryK); c.multiplyScalar(b1);
      col.push(c.r,c.g,c.b);
      c.copy(cMid).lerp(cTip,0.25+0.45*tint); c.lerp(cDry,dryK*1.4); c.multiplyScalar(b1);
      col.push(c.r,c.g,c.b);
      c.copy(cMid).lerp(cTip,0.35+0.55*tint); c.lerp(cDry,dryK*1.4); c.multiplyScalar(b1);
      col.push(c.r,c.g,c.b);
    }
  }
  let made=0, tries=0;
  while(made<27000 && tries<1100000){
    tries++;
    const x=rand(-HALF+3, HALF-3), z=rand(-HALF+3, HALF-3);
    const ri=riverInfo(x,z);
    if(ri.d < RIVER_HW+0.3) continue;
    if(Math.hypot(x-CAVE.x, z-CAVE.z) < CAVE.rx*1.06) continue;
    if(trailDist(x,z) < 0.85) continue;
    if(terrainHeight(x,z) < SEA_Y+1.0) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.2) continue;
    const dens=fbm(x*0.09+3, z*0.09+77, 2);
    if(dens<0.09) continue;
    const h=terrainHeight(x,z);
    const tint=rng();
    const s=rand(0.55,1.15);
    clump(x, h-0.03, z, s, tint);
    if(rng()<0.30) clump(x+rand(-0.4,0.4), h-0.03, z+rand(-0.4,0.4), s*rand(0.55,0.85), tint);
    made++;
  }
  // short trampled grass on and beside the trail, so the player's feet are never on bare ground
  let made2=0, tries2=0;
  while(made2<3200 && tries2<90000){
    tries2++;
    const x=rand(-HALF+3, HALF-3), z=rand(-HALF+3, HALF-3);
    if(trailDist(x,z)>1.9) continue;
    if(terrainHeight(x,z) < SEA_Y+1.0) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+1.2) continue;
    if(riverInfo(x,z).d < RIVER_HW+0.3) continue;
    if(Math.hypot(x-CAVE.x, z-CAVE.z) < CAVE.rx*1.06) continue;
    const h=terrainHeight(x,z);
    clump(x, h-0.03, z, rand(0.26,0.55), rng());
    made2++;
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col,3));
  g.computeVertexNormals();
  const mesh=new THREE.Mesh(g, new THREE.MeshLambertMaterial({vertexColors:true, side:THREE.DoubleSide}));
  mesh.name='grass';
  return mesh;
}


// ---------- chunked, streamed world ----------
// The island is ~1560 units across. Terrain and props are generated per chunk from
// the seed and only kept while they are near the player.

const CH = 96;                                   // chunk size in world units
const CHUNKS_PER_SIDE = Math.ceil(WORLD/CH);     // 17
const CH_OFF = -WORLD/2;                         // chunk grid starts at -HALF
// VOXEL must be declared before this line: it is read at module level (a const in its TDZ
// throws on typeof, and that killed the whole bundle for two builds)
const VOXEL = !/[#&]smooth/.test(location.href);
const VOX_H = 1.0;                                   // a true cube: 1 x 1 x 1 m, Minecraft's ratio
                                                     // against a 1.8 m hunter                                   // one block high: the height SNAPS to whole
                                                     // blocks, so a gentle slope steps instead of
                                                     // reading as a smooth ramp
const LOD0_R = VOXEL ? 56 : 190, LOD1_R = VOXEL ? 180 : 400, LOD2_R = 540;  // terrain detail rings
// Minecraft's block is one metre and its player is under two blocks tall. At 3 m blocks the hunter
// was shorter than one block, and that ratio is what said "blocky low-poly" instead of Minecraft.
const PROP_R = 360, PROP_NEAR_R = 250, GRASS_R = 95;
const SCATTER_R = 110;  // real rocks, dead wood and undergrowth only where they read
// A real tree inside this radius, an imposter atlas beyond it. At 5 m the swap landed in the
// middle of the frame and the imposter's atlas cell read as huge flat green plates at 8 m,
// which is what the player sees when he walks towards a tree. The near ring now reaches far
// enough that the swap happens where a whole tree is only a few pixels wide.
// VOXEL: a photoreal tree atlas quad inside 16 m was the big smooth pine standing in the foreground
// of the frame. Blocks only start where the tree is small enough not to matter.
const IMP_R = VOXEL ? 115 : 16;
const BILL_R = 150;   // past this a tree is two crossed cards, not a trunk and 10 leaf cards
const KID_R = 80;     // saplings and undergrowth only right around the player

// A material with vertexColors on and a geometry that has NO colour attribute renders black:
// the shader reads the default (0,0,0). That is what put a black slab lying across the grass -
// a rock prop with the scanned rock material and no colours of its own. Rather than trust every
// builder to remember, fill white wherever the attribute is missing.
function ensureVertexColour(root){
  if(!root || !root.traverse) return 0;
  let fixed = 0;
  root.traverse(o=>{
    if(!o.isMesh) return;
    const m = o.material;
    if(!m || !m.vertexColors) return;
    const g = o.geometry;
    if(!g || !g.attributes || !g.attributes.position || g.attributes.color) return;
    const n = g.attributes.position.count;
    // MID GREY, NOT WHITE. Filling a missing colour attribute with 1.0 made the bug invisible: the
    // riverbed surfaced on hillsides a hundred metres from any river and rendered as a white patch.
    // A missing attribute now fills neutral and is recorded by name.
    const arr = new Float32Array(n*3); arr.fill(0.5);
    g.setAttribute('color', new THREE.BufferAttribute(arr,3));
    (window.__vcolList = window.__vcolList || []).push((o.name||o.type)+'|'+(m.type||'')+'|'+(o.parent&&o.parent.name?o.parent.name:'')+'|verts='+n);
    fixed++;
  });
  window.__vcolFixed = (window.__vcolFixed||0) + fixed;
  return fixed;
}

const GROUND_TEX = makeGroundTexture();
const TERRAIN_MAT = new THREE.MeshStandardMaterial({vertexColors:true, flatShading:false, map:GROUND_TEX, roughness:1.0, metalness:0.0});
// BARK NEAR FADE: trunk geometry is merged into the chunk mesh, so there is no per-trunk anchor to
// collapse toward. Instead the vertex is collapsed toward the EYE in view space: anything within
// 1.55 m of the lens shrinks into it and stops occluding. That keeps the camera where it belongs -
// pushing the camera back to dodge a trunk shrank the character and opened the wood into a park.
function barkNearFade(sh){
  // FRAGMENT CUT, not a vertex collapse. Scaling the view-space position dragged single vertices
  // toward the eye and smeared whole trunk triangles across the frame as big flat tan polygons -
  // the pale sheets that looked like cardboard in the sky. Cutting the fragment instead leaves
  // every triangle where it is and simply stops drawing the bark that is right on the lens.
  sh.vertexShader = 'varying vec3 vBarkW;\n' + sh.vertexShader.replace(
    '#include <project_vertex>',
    `#include <project_vertex>
     vBarkW = (modelMatrix * vec4(transformed, 1.0)).xyz;`);
  sh.fragmentShader = 'varying vec3 vBarkW;\n' + sh.fragmentShader.replace(
    '#include <clipping_planes_fragment>',
    `#include <clipping_planes_fragment>
     if(distance(vBarkW, cameraPosition) < 1.15) discard;`);
}
const PROP_MAT = new THREE.MeshStandardMaterial({
  vertexColors:true, flatShading:true,
  roughness:0.95, metalness:0.0
});
const ROCK_MAT = new THREE.MeshStandardMaterial({
  vertexColors:true, flatShading:false, roughness:1.0, metalness:0.0
});                                        // normal map is what carries the relief
// everything that is not bark (rock, pebble, mushroom cap) keeps flat vertex colour:
// it shares no atlas with the bark, so nothing can sample an empty texel and go black
const PROP_PLAIN_MAT = new THREE.MeshStandardMaterial({
  vertexColors:true, flatShading:true,
  roughness:0.95, metalness:0.0
});                                        // normal map is what carries the relief

// ---------- bark: a procedural vertical-streak texture, no image files ----------
// Streaks run up the trunk, thin cracks cross them, and the tile is drawn wrap-aware
// so the seam does not show where the cylinder's UVs meet.
function makeBarkTexture(){
  // one atlas: the bark tile in the top-left quarter, the bottom-right quarter pure
  // white. Trunk pieces carry real UVs scaled into the bark quarter; every other prop
  // in the chunk sits on the white quarter and is untouched. That keeps the whole
  // chunk's props on ONE material and one draw call.
  const TW=64, TH=128;
  // the atlas is bark edge to edge and tiles: a quarter-tile atlas put the lower mip
  // levels through the empty quarters, which flattened the trunk at gameplay distance
  const cv=document.createElement('canvas'); cv.width=TW; cv.height=TH;
  const c=cv.getContext('2d');
  c.fillStyle='#8d8272'; c.fillRect(0,0,TW,TH);
  let seed=777123;
  const rnd=()=>{ seed=(seed*1664525+1013904223)&0x7fffffff; return seed/0x7fffffff; };
  for(let i=0;i<170;i++){                     // long vertical streaks
    const x=Math.floor(rnd()*TW), w=1+Math.floor(rnd()*2.2), h=8+rnd()*54, y=rnd()*TH;
    const dark=rnd()<0.62;
    c.fillStyle= dark ? 'rgba(38,27,18,'+(0.22+rnd()*0.34).toFixed(3)+')'
                      : 'rgba(230,220,202,'+(0.10+rnd()*0.18).toFixed(3)+')';
    for(const oy of [0,-TH,TH]) c.fillRect(x, y+oy, w, h);
  }
  for(let i=0;i<52;i++){                      // short cracks, mostly along the grain
    const x=rnd()*TW, y=rnd()*TH, w=1+rnd()*1.8, h=3+rnd()*9;
    c.fillStyle='rgba(30,21,14,'+(0.26+rnd()*0.30).toFixed(3)+')';
    for(const oy of [0,-TH,TH]) c.fillRect(x, y+oy, w, h);
  }
  for(let i=0;i<120;i++){                     // knots and flecks
    const x=rnd()*TW, y=rnd()*TH, r=0.8+rnd()*2.0;
    c.fillStyle= rnd()<0.5 ? 'rgba(52,38,26,0.26)' : 'rgba(236,228,210,0.16)';
    c.beginPath(); c.arc(x,y,r,0,7); c.fill();
  }
  const t=new THREE.CanvasTexture(cv);
  t.wrapS=t.wrapT=THREE.RepeatWrapping;
  t.encoding=THREE.sRGBEncoding;          // bark albedo is colour, not data
  t.minFilter=THREE.LinearMipmapLinearFilter;
  t.generateMipmaps=true;
  t.anisotropy=1;

  // a normal map from the same tile, so the bark has relief at arm's length without
  // one extra triangle. The other quarter is flat, so non-bark props are untouched.
  const src=c.getImageData(0,0,TW,TH).data;
  const ncv=document.createElement('canvas'); ncv.width=TW; ncv.height=TH;
  const nc=ncv.getContext('2d');
  const img=nc.createImageData(TW, TH);
  // every texel must hold a real normal: a (0,0,0) texel has no direction and the
  // surface it covers lights to pure black, which is what the black slab was
  for(let i=0;i<img.data.length;i+=4){ img.data[i]=128; img.data[i+1]=128; img.data[i+2]=255; img.data[i+3]=255; }
  const lum=(x,y)=>{ x=(x+TW)%TW; y=(y+TH)%TH; const i=(y*TW+x)*4;
    return (src[i]*0.299+src[i+1]*0.587+src[i+2]*0.114)/255; };
  for(let y=0;y<TH;y++) for(let x=0;x<TW;x++){
    const dx=(lum(x+1,y)-lum(x-1,y))*3.2, dy=(lum(x,y+1)-lum(x,y-1))*3.2;
    const nx=-dx, ny=-dy, nz=1, l=Math.hypot(nx,ny,nz);
    const i=((y*TW)+x)*4;
    img.data[i]  =Math.round((nx/l*0.5+0.5)*255);
    img.data[i+1]=Math.round((ny/l*0.5+0.5)*255);
    img.data[i+2]=Math.round((nz/l*0.5+0.5)*255);
    img.data[i+3]=255;
  }
  nc.putImageData(img,0,0);
  const nt=new THREE.CanvasTexture(ncv);
  nt.wrapS=nt.wrapT=THREE.RepeatWrapping;
  nt.minFilter=THREE.LinearMipmapLinearFilter;
  return {albedo:t, normal:nt};
}
const BARK_TEX = makeBarkTexture();
PROP_MAT.map = BARK_TEX.albedo;
PROP_MAT.normalMap = BARK_TEX.normal;
PROP_MAT.normalScale = new THREE.Vector2(1.15, 1.15);
PROP_MAT.needsUpdate = true;
const BARK_MAT = PROP_MAT;   // one material for the chunk's props: no extra draw call

// ---------- contact shade: a soft patch under each near tree ----------
// Leaf cards stay out of the shadow pass, so a canopy casts nothing. One radial
// patch per tree, offset away from the sun, puts the dark back under the tree and
// ties the trunk to the ground instead of leaving it standing on lit grass.
function makeContactTexture(){
  const S=64, cv=document.createElement('canvas'); cv.width=cv.height=S;
  const c=cv.getContext('2d');
  const g=c.createRadialGradient(S/2,S/2,1,S/2,S/2,S/2);
  g.addColorStop(0.00,'rgba(255,255,255,0.22)');
  g.addColorStop(0.30,'rgba(255,255,255,0.15)');
  g.addColorStop(0.62,'rgba(255,255,255,0.07)');
  g.addColorStop(0.86,'rgba(255,255,255,0.02)');
  g.addColorStop(1.00,'rgba(255,255,255,0.00)');
  c.fillStyle=g; c.beginPath(); c.arc(S/2,S/2,S/2,0,7); c.fill();
  const t=new THREE.CanvasTexture(cv);
  t.minFilter=THREE.LinearMipmapLinearFilter;
  return t;
}
const REED_MAT = new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true});
const CONTACT_MAT = new THREE.MeshBasicMaterial({
  map:makeContactTexture(), color:0x4a3626, transparent:true, depthWrite:false,
  fog:true, side:THREE.DoubleSide
});
const G_CONTACT = (()=>{ const g=new THREE.PlaneGeometry(1,1); g.rotateX(-Math.PI/2); return g; })();

function buildContactMesh(list){
  if(!list || !list.length) return null;
  const m=new THREE.InstancedMesh(G_CONTACT, CONTACT_MAT, list.length);
  for(let i=0;i<list.length;i++){
    const s=list[i];
    _m4.compose(_tr.set(s.x, s.y, s.z), _q.setFromEuler(_eu.set(0, s.rot||0, 0)), _sc.set(s.r*2, 1, s.r*2));
    m.setMatrixAt(i, _m4);
  }
  m.instanceMatrix.needsUpdate = true;
  m.renderOrder = 1;
  m.frustumCulled = false;
  m.castShadow = false; m.receiveShadow = false;
  return m;
}
// swamp water: sky reflection at grazing angles, murk looking straight down,
// a little ripple close to the camera and none of it far away
const POND_MAT = new THREE.ShaderMaterial({
  transparent:true, fog:true,
  uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.fog, {
    uTime:{value:0}, uDeep:{value:new THREE.Color(0x33443a)}, uSky:{value:new THREE.Color(0xa9c8dc)}
  }]),
  vertexShader:[
    '#include <fog_pars_vertex>',
    'varying vec3 vW; varying vec3 vN;',
    'void main(){',
    '  vec4 w = modelMatrix * vec4(position,1.0); vW = w.xyz;',
    '  vN = normalize(mat3(modelMatrix) * normal);',
    '  vec4 mvPosition = viewMatrix * w;',
    '  gl_Position = projectionMatrix * mvPosition;',
    '  #include <fog_vertex>',
    '}'
  ].join('\n'),
  fragmentShader:[
    '#include <fog_pars_fragment>',
    'uniform float uTime; uniform vec3 uDeep, uSky;',
    'varying vec3 vW; varying vec3 vN;',
    'float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }',
    'float n2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);',
    '  return mix(mix(h21(i),h21(i+vec2(1.0,0.0)),f.x), mix(h21(i+vec2(0.0,1.0)),h21(i+vec2(1.0,1.0)),f.x), f.y); }',
    'void main(){',
    '  vec3 v = normalize(cameraPosition - vW);',
    '  float fres = pow(1.0 - clamp(dot(v, normalize(vN)), 0.0, 1.0), 3.0);',
    '  float d = length(cameraPosition - vW);',
    '  float w = n2(vW.xz*0.55 + vec2(uTime*0.16, uTime*0.11)) + 0.55*n2(vW.xz*1.35 - vec2(uTime*0.23, uTime*0.15));',
    '  float near = smoothstep(50.0, 4.0, d);',
    '  float rip = (w - 0.78) * near * 0.30;',
    '  vec3 col = mix(uDeep, uSky, clamp(fres*0.85 + rip, 0.0, 1.0));',
    '  gl_FragColor = vec4(col, 0.94);',
    '  #include <fog_fragment>',
    '}'
  ].join('\n')
});

// ---------- region palettes ----------
const PAL = {
  forest:   {grass:0x4a7536, grass2:0x6b9a45, floor:0x35502a, rock:0x6f6a5e, sand:0x67603f},
  mountain: {grass:0x5d6b48, grass2:0x77805a, floor:0x4a4a40, rock:0x7d766a, sand:0x67603f},
  desert:   {grass:0xd9a95e, grass2:0xe3bd76, floor:0xc4914a, rock:0xa8895f, sand:0xdcaa5c},
  swamp:    {grass:0x55673a, grass2:0x667a45, floor:0x3d4529, rock:0x54513f, sand:0x6a5f42},
  caves:    {grass:0x4e7539, grass2:0x6d9648, floor:0x3a4a2c, rock:0x736c60, sand:0x67603f}
};
const _pc = {};
for(const k in PAL) _pc[k] = {grass:new THREE.Color(PAL[k].grass), grass2:new THREE.Color(PAL[k].grass2),
  floor:new THREE.Color(PAL[k].floor), rock:new THREE.Color(PAL[k].rock), sand:new THREE.Color(PAL[k].sand)};
// sand and trail dirt are pulled toward the forest floor: a pale tan patch in a dark
// wood is a magnet for the eye whatever it is made of
const C_SAND = new THREE.Color(0x67603f), C_WET = new THREE.Color(0x4e4b34),
      C_BED = new THREE.Color(0x4d4936), C_ROCK = new THREE.Color(0x6b6659),
      C_SNOW = new THREE.Color(0xdde6ea), C_DIRT = new THREE.Color(0x6b6044),
      C_SCREE = new THREE.Color(0x6f6a5e), C_MUD = new THREE.Color(0x8a6f4a),
      C_DRY = new THREE.Color(0x8f9463), C_DAMP = new THREE.Color(0x44553c),
      C_FOAM = new THREE.Color(0xd8dcc8);
      C_CRAG = new THREE.Color(0x565148);

// colour one terrain vertex from its own position (per-vertex, never per-face)
const _cc = new THREE.Color(), _c2 = new THREE.Color();
// colour uses sharpened weights: a point belongs to the region it sits in, and a
// region whose boundary is far away contributes nothing. Raw gaussians overlapped
// enough that a fifth of a desert pixel was forest green, which read as dark brown.
function regionColorAt(x,z){
  const w = regionAt(x,z);
  let sum = 0;
  for(const k in w){ const v = Math.pow(w[k], 2.6); w[k]=v; sum+=v; }
  if(sum>1e-9) for(const k in w) w[k] /= sum;
  return w;
}
function terrainColorAt(x, z, h, slope, out){
  const w = regionColorAt(x, z);
  out.setRGB(0,0,0);
  let tot = 0;
  for(const r of REGIONS){
    if(r.name==='coast') continue;
    const k = w[r.name] || 0;
    if(k <= 0.001) continue;
    tot += k;
    const p = _pc[r.name];
    const n = fbm(x*0.045+13.1, z*0.045+7.7, 2);
    _c2.copy(p.grass).lerp(p.grass2, n);
    // rocky ground on steep faces and high up
    // CONTOUR BANDING. slope is computed per vertex, so a smooth hillside crosses the rock
    // threshold in a clean line and the ground gets soft stripes that follow the contours - they
    // read as a bug however right the average colour is. Jitter the slope with noise before the
    // threshold so the edge breaks up into a ragged boundary instead of a drawn contour.
    const sj = slope + (fbm(x*0.35+3.7, z*0.35+9.1, 1) - 0.5) * 0.16;
    const rocky = clamp01((sj-0.52)/0.30);
    if(rocky>0) _c2.lerp(p.rock, rocky*0.9);
    if(r.name==='mountain'){
      const sc = fbm(x*0.021+51.3, z*0.021+8.8, 2);
      _c2.lerp(C_SCREE, clamp01((h-4)/12)*0.96);                    // bare rock from low down
      _c2.lerp(C_CRAG, clamp01((h-18)/34)*0.88);                    // darker rock above the grass line
      if(sc>0.54) _c2.lerp(C_SCREE, clamp01((sc-0.54)/0.28)*0.55);  // scree fans
      if(h>126) _c2.lerp(C_SNOW, clamp01((h-126)/16)*0.94);         // snow line, summit only
    }
    if(r.name==='desert'){ _c2.lerp(p.sand, 0.35+0.35*n); }
    if(r.name==='swamp'){
      const m=fbm(x*0.02+31.2, z*0.02+4.4, 2);
      _c2.lerp(C_MUD, clamp01((m-0.45)/0.35)*0.75);
      const wet = 1 - clamp01(Math.abs(h-POND_Y)/1.2);      // wet mud at the waterline
      if(wet>0) _c2.lerp(C_MUD, wet*0.88);
    }
    out.r += _c2.r*k; out.g += _c2.g*k; out.b += _c2.b*k;
  }
  if(tot>0.0001){ out.r/=tot; out.g/=tot; out.b/=tot; }

  // canopy darkening in the forest so the floor is not uniform
  const canopy = fbm(x*0.05+91.3, z*0.05+41.7, 2);
  if(canopy>0.52) out.multiplyScalar(1-0.16*clamp01((canopy-0.52)/0.30));

  // mottling: dry patches and damp hollows, so the floor is never one flat green
  const m1 = fbm(x*0.0125+7.3, z*0.0125+3.1, 3);
  const m2 = fbm(x*0.055+41.7, z*0.055+17.9, 2);
  out.lerp(C_DRY,  clamp01((m1-0.42)/0.30)*0.34);
  out.lerp(C_DAMP, clamp01((m2-0.48)/0.32)*0.40);
  // broad earth: patches of bare dirt through the meadow, at a scale the eye can read across
  // a whole frame rather than per block
  const m3 = fbm(x*0.026+3.3, z*0.026+61.7, 2);
  out.lerp(C_DIRT, clamp01((m3-0.56)/0.26)*0.42);

  // trail to the cave, with a mottled edge so it does not read as a painted stripe
  const td = trailDist(x,z);
  const edge = 3.4 + 1.3*fbm(x*0.09+5.1, z*0.09+2.7, 2);
  if(td < edge) out.lerp(C_DIRT, 0.94*(1-Math.min(1,td/edge)));

  // a soft foam line where the ground meets standing water: the shoreline reads as a
  // wet edge instead of a hard cut
  const wl = Math.abs(h - SEA_Y);
  if(wl < 0.55) out.lerp(C_FOAM, (1-wl/0.55)*0.42);

  // river bed and bank
  const ri = riverInfo(x,z);
  // a 3 m sand band on both sides turned the whole river valley into bare tan voxel steps -
  // it read as a quarry, not a forest river. Sand is a narrow strip at the water's edge now;
  // the slopes above it are whatever the meadow is, which is grass.
  if(ri.d < ri.hw+1.2){ out.lerp(C_SAND, 0.40*(1-Math.min(1,(ri.d-ri.hw)/1.2))); }
  if(ri.d < ri.hw+0.9){ const wk=1-Math.min(1,(ri.d-ri.hw)/0.9); out.lerp(C_WET, 0.55*wk*wk); }
  if(ri.d < ri.hw+0.9){ out.lerp(C_BED, 0.8); }

  // cave scree
  const dc = Math.hypot(x-CAVE.x, z-CAVE.z);
  if(dc < CAVE.plateauR+12){
    const k = 1-Math.min(1, Math.max(0,dc-CAVE.rx*0.9)/(CAVE.plateauR+12-CAVE.rx*0.9));
    _c2.copy(C_SCREE).lerp(C_ROCK, fbm(x*0.05+7,z*0.05+3,2));
    out.lerp(_c2, 0.30+0.60*k);
  }

  // coast: sand ring, wet band, bare rock on cliffs
  const ci = coastInfo(x,z);
  if(ci.d > -10){
    const beach = 1-ci.cw*0.85;
    const sk = clamp01((ci.sandW+3.0-ci.d)/(ci.sandW+3.0));
    if(sk>0) out.lerp(C_SAND, Math.min(1,(0.30+0.62*sk)*beach));
    if(ci.d < 2.2){ const wk=clamp01((2.2-ci.d)/2.2); out.lerp(C_WET, 0.55*beach*Math.pow(wk,1.4)); }
    if(ci.d < -0.6) out.lerp(C_BED, Math.min(0.9,(-ci.d)*0.22));
    // cw is a bearing-only cliff weight, so it is high on a whole ray inland.
    // Gate it by distance or every inland point on that bearing turns to grey rock.
    if(ci.cw>0.25){
      const ck = Math.min(0.8, ci.cw*0.8) * (1-clamp01((ci.d-4)/22));
      if(ck>0) out.lerp(C_ROCK, ck);
    }
  }
  if(slope>0.58 && h>SEA_Y+1.0) out.lerp(C_ROCK, Math.min(0.80,(slope-0.58)/0.30));
  // the palette is authored as sRGB hex but three treats vertex colours as linear,
  // so without this every region renders washed out and pale
  if(out.convertSRGBToLinear) out.convertSRGBToLinear();
  // and the hexes themselves are dark greens: converted to linear the ground at spawn
  // measured 0.012/0.018/0.004 - about 4% grey - which is why the near field read as a
  // black carpet on a phone while the fogged distance looked lit. A gamma lift raises
  // the shadowed greens without touching the snow line or the rock.
  out.setRGB(Math.pow(out.r,0.66), Math.pow(out.g,0.66), Math.pow(out.b,0.66));
  // and the greens are still the vivid ones the palette was authored with. Pulling each
  // vertex a fifth of the way to its own luminance keeps the region hue but takes the
  // neon out, which is the "very very saturated" note.
  const lum = 0.2126*out.r + 0.7152*out.g + 0.0722*out.b;
  out.r += (lum-out.r)*0.50; out.g += (lum-out.g)*0.50; out.b += (lum-out.b)*0.50;
  return out;
}

// ---------- terrain chunk ----------
function buildChunkTerrainMesh(cx, cz, segs){
  if(VOXEL) return buildChunkVoxelMesh(cx, cz, segs);
  const x0 = cx*CH+CH_OFF, z0 = cz*CH+CH_OFF;
  const geo = new THREE.PlaneGeometry(CH, CH, segs, segs);
  geo.rotateX(-Math.PI/2);
  const g = geo.toNonIndexed(); geo.dispose();
  const p = g.attributes.position;
  const n = p.count;
  const col = new Float32Array(n*3);
  const uv = new Float32Array(n*2);
  const c = new THREE.Color();
  const TILE = 4.5;   // grain the eye can see at 2-10 m; 14 m tiling read as flat colour
  // sample the height grid once, then read heights and slopes out of it
  const N = segs+1, step = CH/segs;
  const H = new Float32Array(N*N);
  for(let j=0;j<N;j++) for(let i2=0;i2<N;i2++) H[j*N+i2] = terrainHeight(x0+i2*step, z0+j*step);
  // colour and uv once per grid point, then hand them to the duplicated vertices
  const CR = new Float32Array(N*N), CG = new Float32Array(N*N), CB = new Float32Array(N*N);
  for(let j=0;j<N;j++) for(let i2=0;i2<N;i2++){
    const x = x0+i2*step, z = z0+j*step, h = H[j*N+i2];
    const dx = (H[j*N+Math.min(N-1,i2+1)] - H[j*N+Math.max(0,i2-1)])/(2*step);
    const dz = (H[Math.min(N-1,j+1)*N+i2] - H[Math.max(0,j-1)*N+i2])/(2*step);
    const slope = Math.min(1, Math.sqrt(dx*dx+dz*dz)*0.72);
    terrainColorAt(x,z,h,slope,c);
    const k = j*N+i2; CR[k]=c.r; CG[k]=c.g; CB[k]=c.b;
  }
  for(let i=0;i<n;i++){
    const gi = Math.max(0, Math.min(N-1, Math.round((p.getX(i)+CH/2)/step)));
    const gj = Math.max(0, Math.min(N-1, Math.round((p.getZ(i)+CH/2)/step)));
    const x = x0+gi*step, z = z0+gj*step;
    const k = gj*N+gi;
    p.setY(i, H[k]);
    col[i*3]=CR[k]; col[i*3+1]=CG[k]; col[i*3+2]=CB[k];
    uv[i*2]=x/TILE; uv[i*2+1]=z/TILE;
  }
  g.setAttribute('color', new THREE.BufferAttribute(col,3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv,2));
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, TERRAIN_MAT);
  m.position.set(x0+CH/2, 0, z0+CH/2);
  m.receiveShadow = true;
  m.frustumCulled = true;
  return m;
}

// ---------- voxel terrain ----------
// The world stays the same height field; what changes is how it is DRAWN: the surface is cut
// into cubes of one cell, every cell flat at a quantised height, with a wall wherever the
// neighbour block is lower. Flat colour per block, no textures. #smooth in the address gives
// the old interpolated surface back for an A/B.
const VOX_CELL0 = 3.0;                               // near block width; the far LODs use their own
function voxGround(x, z){ return Math.floor(terrainHeight(x, z)/VOX_H)*VOX_H; }

// LAMBERT, NOT STANDARD. A PBR standard material at roughness 1 under a hemisphere light, an
// ambient fill AND an environment map averages every surface toward the same value: that is the
// even, shadowless look the world had. Lambert takes the directional sun at full strength and
// falls off hard, so faces facing away go dark and the light has a direction. It is also cheaper
// on a phone, which is the target.
const VOX_MAT = new THREE.MeshLambertMaterial({vertexColors:true, flatShading:true});

function buildChunkVoxelMesh(cx, cz, segs){
  const x0 = cx*CH+CH_OFF, z0 = cz*CH+CH_OFF;
  const cell = CH/segs, N = segs;
  const G = N+3;                                     // one cell of margin, so the border walls match
  const H = new Float32Array(G*G);
  for(let j=0;j<G;j++) for(let i=0;i<G;i++){
    const x = x0 + (i-1)*cell, z = z0 + (j-1)*cell;
    H[j*G+i] = Math.floor(terrainHeight(x, z)/VOX_H)*VOX_H;
  }
  const hAt = (i,j)=>H[(j+1)*G + (i+1)];
  // SLOPE FROM THE LANDFORM, NOT FROM THE BLOCKS. Slope was measured on the drawn heights one
  // cell apart: a single 1 m step is a gradient of 1.0, so every voxel bank in the world measured
  // as a vertical face and took the rock colour (that is why the river valley read as a quarry and
  // why raising the rock threshold changed nothing). Blur the heights over 5 m and take the
  // gradient of that: a 20 degree bank reads as a bank, a real cliff still reads as a cliff.
  const HS = new Float32Array(G*G);
  for(let j=0;j<G;j++) for(let i=0;i<G;i++){
    let s=0;
    for(let dj=-2;dj<=2;dj++) for(let di=-2;di<=2;di++){
      const ii=Math.max(0,Math.min(G-1,i+di)), jj=Math.max(0,Math.min(G-1,j+dj));
      s += H[jj*G+ii];
    }
    HS[j*G+i] = s/25;
  }
  const hsAt = (i,j)=>{ const ii=Math.max(-1,Math.min(N+1,i)), jj=Math.max(-1,Math.min(N+1,j));
                        return HS[(jj+1)*G + (ii+1)]; };
  const pos = [], col = [];
  const c = new THREE.Color();
  const ox = x0+CH/2, oz = z0+CH/2;                   // the mesh sits at the chunk centre
  function quad(ax,ay,az, bx,by,bz, qx,qy,qz, dx,dy,dz, cc){
    pos.push(ax,ay,az, bx,by,bz, qx,qy,qz,  ax,ay,az, qx,qy,qz, dx,dy,dz);
    for(let k=0;k<6;k++) col.push(cc[0], cc[1], cc[2]);
  }
  // the same quad with a colour per corner: this is what carries the ambient occlusion. Two
  // triangles a-b-q and a-q-d, so the colours run ca, cb, cq, ca, cq, cd.
  function quadC(ax,ay,az, bx,by,bz, qx,qy,qz, dx,dy,dz, ca,cb,cq,cd){
    pos.push(ax,ay,az, bx,by,bz, qx,qy,qz,  ax,ay,az, qx,qy,qz, dx,dy,dz);
    col.push(ca[0],ca[1],ca[2], cb[0],cb[1],cb[2], cq[0],cq[1],cq[2],
             ca[0],ca[1],ca[2], cq[0],cq[1],cq[2], cd[0],cd[1],cd[2]);
  }
  // Minecraft-style corner occlusion: a corner of a block top that has two or three taller
  // blocks around it sits in a pocket and darkens. This is the depth cue a flat-shaded voxel
  // world is missing - without it every surface is one even value and the world reads as a
  // mock-up no matter how the sun is placed.
  const AOSTEP = 0.17;
  const aoK = (o)=> 1 - AOSTEP*o;
  const hi = (i,j,hh)=> hAt(i,j) >= hh + 1 ? 1 : 0;
  for(let j=0;j<N;j++) for(let i=0;i<N;i++){
    const xa = x0+i*cell, za = z0+j*cell, xb = xa+cell, zb = za+cell;
    const h = hAt(i,j);
    const mx = x0+(i+0.5)*cell, mz = z0+(j+0.5)*cell;
    const dxs = (hsAt(i+2,j)-hsAt(i-2,j))/(4*cell), dzs = (hsAt(i,j+2)-hsAt(i,j-2))/(4*cell);
    const slope = Math.min(1, Math.sqrt(dxs*dxs+dzs*dzs)*0.72);
    terrainColorAt(mx, mz, h, slope, c);
    // MINECRAFT-BRIGHT: Garo's direction is square and BRIGHT. The naturalistic grade this world
    // was built with is the opposite of that, so the block colour is pushed up in saturation and
    // value here, at the one place the voxel surface takes its colour from.
    {
      const l = 0.2126*c.r + 0.7152*c.g + 0.0722*c.b;
      // 1.34 saturation AND value was bleaching every family toward the same mint: the dirt, the
      // dry patches and the rock all arrived looking like the grass. Less push, so the families
      // stay apart.
      c.r = Math.min(1, (c.r + (c.r-l)*0.62) * 1.14);
      c.g = Math.min(1, (c.g + (c.g-l)*0.62) * 1.14);
      c.b = Math.min(1, (c.b + (c.b-l)*0.62) * 1.14);
    }
    // two blocks of the same grass are not the same grass
    const nz = ((i*73856093) ^ (j*19349663)) & 255;
    const kk = 0.78 + (nz/255)*0.36;                 // strong enough that neighbouring blocks read
                                                     // as different blocks, not as noise
    const cc = [c.r*kk, c.g*kk, c.b*kk];
    // block side faces were tinted (0.74, 0.66, 0.56) - a strong warm bias that turned every
    // vertical face tan. Sides are the same material in shade now, with only a little warmth.
    const wall = [cc[0]*0.84, cc[1]*0.83, cc[2]*0.78];
    // top, with a corner colour each: a=corner(i,j) b=corner(i+1,j) q=corner(i+1,j+1) d=corner(i,j+1)
    const oA = aoK(hi(i-1,j,h) + hi(i,j-1,h) + hi(i-1,j-1,h));
    const oB = aoK(hi(i+1,j,h) + hi(i,j-1,h) + hi(i+1,j-1,h));
    const oC = aoK(hi(i+1,j,h) + hi(i,j+1,h) + hi(i+1,j+1,h));
    const oD = aoK(hi(i-1,j,h) + hi(i,j+1,h) + hi(i-1,j+1,h));
    quadC(xa-ox,h,zb-oz,  xb-ox,h,zb-oz,  xb-ox,h,za-oz,  xa-ox,h,za-oz,
          [cc[0]*oD, cc[1]*oD, cc[2]*oD], [cc[0]*oC, cc[1]*oC, cc[2]*oC],
          [cc[0]*oB, cc[1]*oB, cc[2]*oB], [cc[0]*oA, cc[1]*oA, cc[2]*oA]);
    // walls, only where the neighbour block stands lower. A wall darkens toward its base: that
    // vertical gradient is what makes a bank read as a bank and a valley as a valley.
    const hx0 = hAt(i-1,j), hx1 = hAt(i+1,j), hz0 = hAt(i,j-1), hz1 = hAt(i,j+1);
    const wLo = [wall[0]*0.70, wall[1]*0.70, wall[2]*0.70], wHi = wall;
    if(hx0 < h-0.01) quadC(xa-ox,hx0,za-oz,  xa-ox,hx0,zb-oz,  xa-ox,h,zb-oz,  xa-ox,h,za-oz, wLo,wLo,wHi,wHi);
    if(hx1 < h-0.01) quadC(xb-ox,hx1,zb-oz,  xb-ox,hx1,za-oz,  xb-ox,h,za-oz,  xb-ox,h,zb-oz, wLo,wLo,wHi,wHi);
    if(hz0 < h-0.01) quadC(xb-ox,hz0,za-oz,  xa-ox,hz0,za-oz,  xa-ox,h,za-oz,  xb-ox,h,za-oz, wLo,wLo,wHi,wHi);
    if(hz1 < h-0.01) quadC(xa-ox,hz1,zb-oz,  xb-ox,hz1,zb-oz,  xb-ox,h,zb-oz,  xa-ox,h,zb-oz, wLo,wLo,wHi,wHi);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, VOX_MAT);
  m.position.set(ox, 0, oz);
  m.receiveShadow = true;
  m.castShadow = true;          // hills have to shade the valleys, or nothing in the world is lit
  m.frustumCulled = true;
  m.name = 'terrain';
  // THE DRAWN TOP, AS A FUNCTION. The surface is the block top of the grid cell, not
  // terrainHeight at the point: on a steep bank those differ by metres, which is why the camera
  // could sit 1.74 m "above the ground" and still be buried in the mesh that is actually drawn.
  m.userData.groundFn = (wx, wz) => {
    const i = Math.max(0, Math.min(G-1, Math.floor((wx - x0) / cell) + 1));
    const j = Math.max(0, Math.min(G-1, Math.floor((wz - z0) / cell) + 1));
    return H[j*G + i];
  };
  return m;
}

// ---------- shared prop geometry ----------
const G_TRUNK  = new THREE.CylinderGeometry(0.72, 1.0, 1, 6, 1, true);
const G_BRANCH = new THREE.CylinderGeometry(0.42, 1.0, 1, 4, 1, true);
// a fallen log needs capped ends: the open tube shows its own unlit inside as a
// black slab on the ground
const G_LOG    = new THREE.CylinderGeometry(0.72, 1.0, 1, 8, 1, false);
const G_LEAF   = new THREE.IcosahedronGeometry(1, 0);
const G_ROCK   = new THREE.DodecahedronGeometry(1, 0);
const G_MESA   = new THREE.CylinderGeometry(1, 1, 1, 9, 1, false);   // flat-topped butte
const G_FROND  = (function(){                       // a palm frond: tapered, drooping
  const g = new THREE.BoxGeometry(0.42, 0.05, 3.0, 1, 1, 5);
  const p = g.attributes.position;
  for(let i=0;i<p.count;i++){
    const z = p.getZ(i), t = (z+1.5)/3.0;
    p.setZ(i, z+1.5);
    p.setY(i, p.getY(i) - 1.95*t*t);
    p.setX(i, p.getX(i)*(1.0-0.72*t));
  }
  g.computeVertexNormals();
  return g;
})();
const G_BLADE  = (function(){
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([
    -0.09,0,0,  0.09,0,0,  -0.04,0.62,0.02,
     0.09,0,0,  0.02,0.55,0.03, -0.04,0.62,0.02
  ],3));
  g.computeVertexNormals();
  return g;
})();

const _m4 = new THREE.Matrix4(), _q = new THREE.Quaternion(), _sc = new THREE.Vector3(),
      _tr = new THREE.Vector3(), _eu = new THREE.Euler();

const _q2 = new THREE.Quaternion();
function pushPartQ(parts, geo, px,py,pz, ry, rx, sx,sy,sz, color, jitter){
  // azimuth first, then tilt about the frond's own axis (Euler order matters here)
  _q.setFromEuler(_eu.set(0, ry, 0));
  _q2.setFromEuler(_eu.set(rx, 0, 0));
  _q.multiply(_q2);
  _m4.compose(_tr.set(px,py,pz), _q, _sc.set(sx,sy,sz));
  parts.push({geo:geo, matrix:_m4.clone(), color:_propDebugColour(geo, color), jitter:jitter});
}
// temporary: tag every prop by geometry so a bad part can be named in one frame
function _propDebugColour(geo, color){
  if(!(typeof window!=='undefined' && window.__PROP_DEBUG)) return color;
  if(geo===G_TRUNK) return 0xff2222;
  if(geo===G_BRANCH) return 0x22ff22;
  if(geo===G_ROOT) return 0x2222ff;
  if(geo===G_ROCK) return 0xffff22;
  if(geo===G_MESA) return 0xff22ff;
  if(geo===G_LEAF) return 0x22ffff;
  if(geo===G_BLADE) return 0xffffff;
  if(geo===G_FROND) return 0xff8800;
  if(geo===G_LOG) return 0x8822ff;
  if(geo===G_LIMB) return 0x00ff88;
  // any other geometry gets its own bright colour and is recorded, so an unnamed
  // part shows up as a colour that can be matched back to a geometry in one frame
  if(!window.__PROPGEO) window.__PROPGEO = {list:[], map:new Map()};
  const G = window.__PROPGEO;
  if(!G.map.has(geo)){
    const pal = [0xff00ff,0x00ffff,0xffff00,0xff8800,0x8800ff,0x00ff44,0xff0044,0x44ff00];
    const i = G.list.length;
    G.list.push((geo.type||'?')+'#'+i);
    G.map.set(geo, pal[i%pal.length]);
  }
  return G.map.get(geo);
}
function pushPart(parts, geo, px,py,pz, rx,ry,rz, sx,sy,sz, color, jitter){
  _m4.compose(_tr.set(px,py,pz), _q.setFromEuler(_eu.set(rx,ry,rz)), _sc.set(sx,sy,sz));
  parts.push({geo:geo, matrix:_m4.clone(), color:_propDebugColour(geo, color), jitter:jitter});
}


// ---------- props for one chunk ----------
const TREE_TINT = {};
function treeTintMat(key, base, mul){
  if(TREE_TINT[key]) return TREE_TINT[key];
  const m = base.clone();
  if(m.color) m.color.multiplyScalar(mul);
  TREE_TINT[key] = m;
  return m;
}

function buildChunkProps(cx, cz, dist, px, pz){
  const parts = [];
  const colliders = [];
  const cards = {broad:[], pine:[], shade:[], blade:[]};
  const bills = [], billsBroad = [], billsDead = [];   // far trees, crossed cards, by silhouette
  const imps = {};                                     // far trees, photoreal atlas quads, by species
  const scatter = {}, decals = {leaf_litter:[], forest_floor:[], moss_overlay:[]};
  const kids = [], birches = [];          // where the saplings/bushes and birches ended up
  let fullTrees = 0;
  const billAll = dist - CH*0.71 > BILL_R;   // whole chunk past the billboard line
  const rnd = mulberry32((cx*73856093 ^ cz*19349663 ^ 20261224) >>> 0);
  const x0 = cx*CH+CH_OFF, z0 = cz*CH+CH_OFF;
  const near = dist < PROP_NEAR_R;
  const detail = dist < LOD0_R ? 1 : 0;
  // the tree LOD is per TREE, not per chunk: a chunk whose centre is far away can still hold the
  // pine that fills a third of the frame, and that pine was coming out smooth
  const treeDetail = (x, z)=> (VOXEL && Math.hypot(x-px, z-pz) < 70) ? 1 : detail;
  const w = regionAt(x0+CH/2, z0+CH/2);
  let treeD = 0; for(const r of REGIONS){ if(r.name!=='coast') treeD += (w[r.name]||0)*r.treeD; }
  let kind = 'conifer';
  { let best=0; for(const r of REGIONS){ if(r.name==='coast') continue; const k=w[r.name]||0; if(k>best){best=k; kind=r.kind;} } }

  // trees: groves with clearings, not even spacing. Two noise fields: one for the
  // grove itself, one that opens clearings inside it, plus young trees and bushes
  // crowding the big ones.
  // DENSITY: 230 tries per chunk read as a field with trees dotted in it - the player could
  // see twenty metres in every direction and the work on each tree was never seen up close.
  // 520 tries, a lower grove threshold and a softer clearing rule fill the 10-30 m band.
  // VOXEL: a cube tree is a fat silhouette, so the same density reads as a wall of blocks. Fewer,
  // bigger trees read as a Minecraft forest.
  const treeTries = Math.round((VOXEL ? 240 : 520)*treeD);
  const planted = [];
  for(let i=0;i<treeTries;i++){
    const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
    if(groundAt(x,z) < SEA_Y+1.2) continue;
    if(coastInfo(x,z).d < coastInfo(x,z).sandW+2.0) continue;
    if(riverInfo(x,z).d < RIVER_HW+3.0) continue;
    if(trailDist(x,z) < 3.2) continue;
    if(Math.hypot(x-CAVE.x,z-CAVE.z) < CAVE.plateauR+6) continue;
    if(Math.hypot(x-SPAWN.x,z-SPAWN.z) < 7) continue;   // the first frame must not be the inside of a trunk
    const h = groundAt(x,z);
    const sl = Math.max(Math.abs(groundAt(x+2,z)-h), Math.abs(groundAt(x,z+2)-h));
    // SLOPE: trees were cut off above a 1.6 m rise over 2 m (about 39 degrees), which is why every
    // steep hillside was a bare green mass. A forest grows on a hillside; 2.3 m over 2 m (49 degrees)
    // keeps them off cliffs but puts them on the slopes.
    if(sl > 2.3) continue;
    const grove = fbm(x*0.010+31, z*0.010+17, 3);
    const clear = fbm(x*0.030+91, z*0.030+57, 2);
    if(grove < 0.08) continue;
    if(clear > 0.74 && grove < 0.50) continue;
    const dens = Math.min(1,(grove-0.08)/0.50);
    if(rnd() > 0.58 + dens*0.95) continue;
    if(kind==='palm' && oasisDist(x,z) > OASIS_R) continue;
    // UNDERSTORY: more of what grows between the big trunks. 0.55/0.35 gave a stand of
    // mature trees with bare ground between them; this leaves saplings and small trees in it.
    const big = rnd() < 0.34 + dens*0.30;
    const sca = big ? (1.0 + rnd()*0.40) : (0.70 + rnd()*0.30);
    // every tree here is broadleaf now: the cone stacks are gone. Close to the camera
    // a real trunk is built so he can walk up to it; past IMP_R the tree is one cell of
    // a photoreal imposter atlas, and that is what the tree line in the frame is.
    const k = rnd() < 0.52 ? 'oak' : 'birch';
    const rot = rnd()*Math.PI*2;
    const dcam = Math.hypot(x-px, z-pz);
    if(VOXEL){
      // Garo's voxel trees replace the procedural cube trees. Near trees are his 0.5 m-cube
      // models, and past 38 m his _far variants (154-260 triangles against 944-1746), which is
      // the thinning his README asks for. Per-instance variety: yaw from the same seeded stream,
      // and height within +-18% of the species' own height so nothing looks wrong beside the
      // 1.81 m hunter. Deterministic: same seed, same forest on every boot.
      // species mix: pine only where the region is conifer, and there as one tree in four.
      // Making every conifer-region tree a pine put 2,753 pine silhouettes in one frame (716k
      // triangles on their own) because the conifer region reaches past the spawn.
      const r0 = rnd();
      const sp0 = (kind === 'conifer' && r0 < 0.27) ? 'pine' : (r0 < 0.52 ? 'oak' : 'birch');
      // THINNING: past 30 m a tree is his _far model (154-260 tris against 944-1746) and past
      // 30 m it is also thinned by half - the silhouette band does not need every tree.
      if(dcam > 30 && (dcam > 88 || rnd() < 0.45)) continue;
      const key = 'tree_' + sp0 + (dcam > 30 ? '_far' : '');
      const baseH = sp0 === 'pine' ? 11.5 : sp0 === 'birch' ? 10.5 : 8.5;
      const hgt = baseH * (0.82 + rnd()*0.36);
      // TWO OR THREE GREENS PER SPECIES, not one. Each species has its own base hue and every
      // tree shifts value and hue from the seeded stream, so a stand reads as a forest instead
      // of one repeated texture. Instance colour multiplies his vertex colours, so the model is
      // untouched and it costs nothing: same geometry, same draw call.
      const vv = 0.84 + rnd()*0.30;
      const sp = sp0 === 'pine' ? [0.80, 0.96, 0.98]      // pine: darker and bluer
               : sp0 === 'birch' ? [1.10, 1.10, 0.92]     // birch: lighter and yellower
               : [1.02, 1.00, 0.88];                      // oak: warmer, deeper
      (scatter[key] = scatter[key] || []).push({x:x, y:h, z:z, s:hgt, ry:rot,
        c:[sp[0]*vv, sp[1]*vv, sp[2]*vv],
        rx:(rnd()-0.5)*0.03, rz:(rnd()-0.5)*0.03});
      colliders.push({x:x, z:z, r:(sp0==='pine'?0.34:0.44)*(hgt/baseH)});
    } else if(billAll || dcam > IMP_R){
      const sp = big ? pickTreeSpecies(kind, treeRng(x,z,7)) : (rnd()<0.5 ? 'pine_sap' : 'fir_sap');
      const sz = impSize(sp, sca, treeRng(x,z,1));
      (imps[sz.key] = imps[sz.key] || []).push({x:x, y:h, z:z, w:sz.w, h:sz.h, yaw:rot, tint:sz.tint});
      colliders.push({x:x, z:z, r:sz.r});
    } else {
      const r = addTree(parts, cards, x, h, z, sca, rot, k, treeDetail(x,z), treeRng(x,z,1));
      fullTrees++;
      if(k === 'birch') birches.push({x:x, z:z, sca:sca});
      // a canopy casts nothing (leaf cards stay out of the shadow pass), so a soft
      // patch of shade goes under every near tree, offset away from the sun
      if(Math.hypot(x-px, z-pz) < 60){
        const cr = k==='pine' ? 1.9*sca : k==='birch' ? 1.6*sca : k==='dead' ? 0.9*sca : 2.2*sca;
        cards.shade.push({x:x - SUN_DIR.x*cr*0.45, y:h+0.06, z:z - SUN_DIR.z*cr*0.45, r:cr, rot:rot});
      }
      colliders.push({x:x, z:z, r:r*0.95});
    }
    planted.push({x:x, z:z, h:h, sca:sca, big:big});
  }
  // young trees and undergrowth hugging the big ones
  for(const p of planted){
    if(!p.big) continue;
    const nKids = detail ? 2 : 1;
    for(let i=0;i<nKids;i++){
      const a = rnd()*Math.PI*2, d = 1.4 + rnd()*2.6;
      const x = p.x + Math.cos(a)*d, z = p.z + Math.sin(a)*d;
      const coin = rnd() < 0.45;
      if(Math.hypot(x-px, z-pz) > KID_R) continue;
      const h = groundAt(x,z);
      if(h < SEA_Y+1.2) continue;
      if(riverInfo(x,z).d < RIVER_HW+2.0) continue;
      if(trailDist(x,z) < 2.6) continue;
      if(coin){
        const sk = rnd()<0.55 ? 'pine' : 'oak';
        addSapling(parts, cards, x, h, z, 0.90+rnd()*0.45, rnd()*6.28, treeRng(x,z,2), sk);
        kids.push({x:x, z:z, kind:'sapling', sp:sk});
      } else if(detail){
        addBush(parts, cards, x, h, z, 0.55+rnd()*0.55, rnd()*6.28, treeRng(x,z,5));
        kids.push({x:x, z:z, kind:'bush'});
      }
    }
  }
  // stumps and fallen logs, scattered through the wood
  if(detail){
    const extra = 2 + Math.floor(rnd()*3);
    for(let i=0;i<extra;i++){
      const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
      const h = groundAt(x,z);
      if(h < SEA_Y+1.5) continue;
      if(riverInfo(x,z).d < RIVER_HW+2.5) continue;
      if(trailDist(x,z) < 3.0) continue;
      if(fbm(x*0.010+31, z*0.010+17, 3) < 0.34) continue;
      if(rnd() < 0.5){
        addTree(parts, cards, x, h, z, 0.8+rnd()*0.5, rnd()*6.28, 'stump', detail, treeRng(x,z,3));
      } else {
        const lr = addTree(parts, cards, x, h, z, 0.8+rnd()*0.6, rnd()*6.28, 'log', detail, treeRng(x,z,4));
        colliders.push({x:x, z:z, r:lr*0.8});
      }
    }
  }

  // rocks
  const rockN = Math.round(7*(0.6+0.8*fbm(x0*0.01+3,z0*0.01+9,2)));
  for(let i=0;i<rockN;i++){
    const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
    // a stone whose base is under the water plane reads as a bug, not as scenery: keep the
    // whole body above the waterline, not just its centre
    const h = groundAt(x,z);
    const s0 = 0.35+rnd()*1.25;
    if(h < SEA_Y + 0.6 + s0*0.75) continue;
    const s = s0;
    // forest stone, not chalk: dark warm grey with a green cast, and a wide value
    // spread so a field of rocks is not one flat tone
    const g = 0.26+rnd()*0.18;
    const mossy = rnd()<0.35;
    pushPart(parts, G_ROCK, x, h+s*0.30, z, rnd()*3, rnd()*3, rnd()*3,
             s*(0.8+rnd()*0.6), s*(0.55+rnd()*0.4), s*(0.8+rnd()*0.6),
             new THREE.Color(g*(mossy?0.92:1.10), g*(mossy?1.06:1.06), g*(mossy?0.80:0.94)).getHex(), 0.26);
    if(s>0.9) colliders.push({x:x, z:z, r:s*0.7});
  }

  // mountain: crag stacks on the face and scree fans at the foot
  if((w.mountain||0) > 0.30){
    const stacks = 2 + Math.floor(rnd()*4);
    for(let i=0;i<stacks;i++){
      const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
      const h0 = groundAt(x,z);
      if(h0 < SEA_Y+2) continue;
      const s = 2.2 + rnd()*2.6;
      const g = 0.34+rnd()*0.14;
      const col = new THREE.Color(g*1.10, g*1.08, g*1.02).getHex();
      const n = 2 + Math.floor(rnd()*3);
      let yy = h0 - s*0.35;
      for(let k=0;k<n;k++){
        const f = k/n;
        const rr = s*(1-0.34*f)*(0.8+rnd()*0.4);
        pushPart(parts, G_ROCK, x+(rnd()-0.5)*s*0.5, yy+s*0.35, z+(rnd()-0.5)*s*0.5,
                 (rnd()-0.5)*0.5, rnd()*3, (rnd()-0.5)*0.5,
                 rr, s*(0.45+rnd()*0.35), rr*(0.8+rnd()*0.4), col, 0.13);
        yy += s*(0.36+rnd()*0.16);
      }
      colliders.push({x:x, z:z, r: s*0.8});
    }
    // scree: small broken rock at the foot of the slopes
    const scree = 8 + Math.floor(rnd()*10);
    for(let i=0;i<scree;i++){
      const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
      const h0 = groundAt(x,z);
      if(h0 < SEA_Y+2) continue;
      const s = 0.25 + rnd()*0.7;
      const g = 0.21+rnd()*0.10;
      pushPart(parts, G_ROCK, x, h0+s*0.18, z, rnd()*0.6, rnd()*3, rnd()*0.6,
               s*(1.1+rnd()*0.5), s*0.45, s*(1.1+rnd()*0.5),
               new THREE.Color(g*1.08,g*1.07,g*1.02).getHex(), 0.15);
    }
  }

  // the landmark butte: one big flat-topped mass, always in the same place
  {
    const dxb = LANDMARK_BUTTE.x - (x0+CH/2), dzb = LANDMARK_BUTTE.z - (z0+CH/2);
    if(Math.abs(dxb) < CH*0.5 && Math.abs(dzb) < CH*0.5){   // one chunk only, or it is built twice
      const bx = LANDMARK_BUTTE.x, bz = LANDMARK_BUTTE.z, h0 = groundAt(bx,bz);
      const rad = LANDMARK_BUTTE.r, hh = LANDMARK_BUTTE.h;
      // a mesa: broad base, sheer wall, flat cap, scree apron
      // one sheer mass with two ledges and a wide flat cap: the outline has to read
      // as a butte before any surface detail does
      pushPart(parts, G_MESA, bx, h0+hh*0.31, bz, 0, 0.4, 0, rad*1.22, hh*0.62, rad*1.14, 0x9a6a3d, 0.04);
      pushPart(parts, G_MESA, bx, h0+hh*0.75, bz, 0, 0.9, 0, rad*1.06, hh*0.26, rad*1.00, 0x9a6a3d, 0.04);
      pushPart(parts, G_MESA, bx, h0+hh*0.94, bz, 0, 1.3, 0, rad*0.98, hh*0.12, rad*0.92, 0x9a6a3d, 0.04);
      for(let k=0;k<3;k++){
        const a=k*2.1+0.6, rr2=rad*(1.22+(k%2)*0.14);
        pushPart(parts, G_ROCK, bx+Math.cos(a)*rr2, h0+0.4, bz+Math.sin(a)*rr2, 0.2, a, 0.1,
                 1.0, 0.5, 1.0, 0x8a6039, 0.12);
      }
      colliders.push({x:bx, z:bz, r:rad*0.9});
    }
  }

  // desert: sandstone buttes standing out of the sand
  if((w.desert||0) > 0.45 && rnd() < 0.28){
    const n = 1 + Math.floor(rnd()*2);
    for(let i=0;i<n;i++){
      const x = x0 + 14 + rnd()*(CH-28), z = z0 + 14 + rnd()*(CH-28);
      const h0 = groundAt(x,z);
      if(h0 < SEA_Y+2) continue;
      const rad = 4.0+rnd()*4.0, hh = 5+rnd()*7, layers = 2;
      for(let L=0;L<layers;L++){
        const f = L/layers;
        const rr = rad*(1-0.30*f)*(0.85+rnd()*0.25);
        pushPart(parts, G_ROCK, x, h0+hh*f+hh/layers*0.5, z, 0.05, rnd()*3, 0.05,
                 rr, hh/layers*0.70, rr*(0.85+rnd()*0.3), L===0?0xa07b52:0xb28c60, 0.13);
      }
      colliders.push({x:x, z:z, r:rad*0.8});
    }
  }

  // grass: only right around the player, dense and cheap
  if(dist < GRASS_R*1.25){
    // dense near the camera, thinner further out: a graded ring, not one band that
    // stops dead
    const blades = 0;   // grass now lives in the player-centred field (03c-grass.js)
    for(let i=0;i<blades;i++){
      const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
      const h = groundAt(x,z);
      if(h < SEA_Y+1.0) continue;
      if(coastInfo(x,z).d < coastInfo(x,z).sandW+0.6) continue;
      if(riverInfo(x,z).d < RIVER_HW+0.8) continue;
      const ww = regionAt(x,z);
      const desert = ww.desert||0;
      if(desert>0.55 && rnd()<0.85) continue;
      if((ww.mountain||0)>0.45 && h>22) continue;
      const sh = 0.62+rnd()*0.42;
      const green = desert>0.55? 0x8a8a3a : 0x5c8a38;
      const sc2 = 0.55 + rnd()*0.55;
      cards.blade.push({x:x, y:h, z:z, rot:rnd()*Math.PI*2,
                        w:sc2*(0.85+rnd()*0.4), h:sc2*(0.75+rnd()*0.45),
                        tint:new THREE.Color(green).multiplyScalar(sh).getHex()});
    }
  }

  // ground cover: ferns, flowers, mushrooms and pebbles, only right around the player
  if(dist < GRASS_R){
    const cover = (n, fn)=>{ for(let i=0;i<n;i++){
      const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
      const h = groundAt(x,z);
      if(h < SEA_Y+1.0) return;
      if(riverInfo(x,z).d < RIVER_HW+0.8) return;
      if(trailDist(x,z) < 2.0) return;
      fn(x,h,z);
    }};
    // ferns: a rosette of narrow leaf cards held up and out
    cover(24, (x,h,z)=>{
      const s = 0.55 + rnd()*0.50;
      for(let k=0;k<6;k++){
        const a = k*(Math.PI*2/6) + rnd()*0.4, tilt = 0.60 + rnd()*0.35;
        pushCard(cards.broad,
                 x + Math.cos(a)*0.30*s*Math.sin(tilt), h + 0.40*s*Math.cos(tilt),
                 z + Math.sin(a)*0.30*s*Math.sin(tilt),
                 tilt, -a + Math.PI*0.5, (rnd()-0.5)*0.30,
                 0.60*s, 0.26*s,
                 leafColor(0x2c5a2a, 0.92, 0.45, 0.95, rnd));
      }
    });
    // flowers: small bright cards on the ground, a few colours
    cover(38, (x,h,z)=>{
      const c = [0xf2e6a8, 0xece4f0, 0xe8b4c6, 0xf0d060][Math.floor(rnd()*4)];
      const s = 0.15 + rnd()*0.11;
      pushCard(cards.broad, x, h + 0.15 + rnd()*0.13, z,
               (rnd()-0.5)*0.7, rnd()*6.28, (rnd()-0.5)*0.4, s, s, c);
    });
    // mushrooms: a pale stem and a red-brown cap
    cover(7, (x,h,z)=>{
      const s = 0.10 + rnd()*0.10;
      pushPart(parts, G_TRUNK, x, h + s*1.1, z, 0, rnd()*6.28, 0, s*0.45, s*2.3, s*0.45, 0xd9d2c0, 0.06);
      pushPart(parts, G_ROCK, x, h + s*2.5, z, 0, rnd()*6.28, 0, s*1.7, s*0.85, s*1.7, 0xa2452c, 0.10);
    });
    // pebbles
    cover(34, (x,h,z)=>{
      const s = 0.08 + rnd()*0.16, g = 0.26 + rnd()*0.16;
      pushPart(parts, G_ROCK, x, h + s*0.28, z, rnd()*3, rnd()*3, rnd()*3,
               s*(1.0+rnd()*0.5), s*0.55, s*(1.0+rnd()*0.5),
               new THREE.Color(g*1.10, g*1.07, g*1.00).getHex(), 0.18);
    });
  }

  // ---- real rocks, dead wood and floor decals: CC0 photoscan meshes ----
  // #noscatter builds the frame with trees only, so a scatter regression cannot be
  // blamed on the tree swap
  if(dist < SCATTER_R && location.hash.indexOf('noscatter') < 0){
    const put = (key, n, s0, s1, opts)=>{
      opts = opts || {};
      for(let i=0;i<n;i++){
        const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
        const h = groundAt(x,z);
        if(h < SEA_Y+0.8) continue;
        // the chunk's ground function is only valid inside its own chunk; a prop that read a stale
        // grid got a height hundreds of metres out and its instance was drawn in the sky. Compare
        // against the analytic surface and drop anything that disagrees by more than a step.
        if(!isFinite(h) || Math.abs(h - terrainHeight(x,z)) > 3) continue;
        if(riverInfo(x,z).d < RIVER_HW+1.0) continue;
        if(trailDist(x,z) < 2.2) continue;
        if(opts.slope && Math.abs(groundAt(x+2,z)-h) + Math.abs(groundAt(x,z+2)-h) < opts.slope) continue;
        const s = s0 + rnd()*(s1-s0);
        (scatter[key] = scatter[key] || []).push({
          x:x, y:h - s*0.04, z:z, s:s,
          ry:rnd()*6.283, rx:(rnd()-0.5)*(opts.tilt||0.06), rz:(rnd()-0.5)*(opts.tilt||0.06)});
        if(s > (opts.coll||99)) colliders.push({x:x, z:z, r:s*(opts.collR||0.45)});
      }
    };
    // boulders through the meadow and the wood - Garo's voxel rock set now: rock_s 54,
    // rock_m 150, rock_l 302, rock_xl 424 triangles, against the 4,200-8,200 the old scans cost
    put('rock_m', 2, 0.9, 2.6, {coll:1.2, collR:0.55, tilt:0.10});
    put('rock_l', 2, 0.8, 2.0, {coll:1.1, collR:0.50, tilt:0.10});
    put('rock_s', 4, 0.35, 1.0, {tilt:0.14});
    // cliff faces only on ground steep enough to carry them
    if((w.mountain||0) > 0.25 || (w.caves||0) > 0.4) put('rock_xl', 1, 2.0, 5.0, {coll:2.0, collR:0.5, slope:0.8, tilt:0.05});
    // dead wood
    put('dead_tree_trunk', 2, 2.2, 5.0, {coll:1.6, collR:0.35, tilt:0.24});
    put('dead_tree_trunk_02', 1, 2.0, 4.4, {coll:1.6, collR:0.35, tilt:0.24});
    put('tree_stump_01', 2, 0.5, 1.1, {tilt:0.05});
    put('tree_stump_02', 2, 0.45, 1.0, {tilt:0.05});
    put('pine_roots', 2, 1.2, 2.6, {coll:1.0, collR:0.5, tilt:0.10});
    put('dry_branches_medium_01', 3, 0.8, 1.8, {tilt:0.12});
    // undergrowth - Garo's voxel plants: 330/356/184/224/162 triangles against the 2,900-6,200
    // the scanned props cost, same densities. Chunks drop out with distance, which is the thinning.: ferns and nettles as real meshes, bushes and grass clumps as atlas
    // billboards so a whole field of them is one draw call per species
    // DENSITY: the floor was a lawn because the scatter was one or two of each per chunk.
    // Ferns and shrubs are what fill the middle distance at eye level, so they carry the
    // biggest increase; the cost of this is measured, not assumed.
    // plants moved out of the chunk scatter entirely: GroundCover (03d) keeps a dense ring of them
    // around the player. One fern per 500 m2 of a 96 m chunk was a lawn, and a chunk that built
    // while the player was far away never got them at all.
    const putBill = (sp, n, s0, s1)=>{
      for(let i=0;i<n;i++){
        const x = x0 + rnd()*CH, z = z0 + rnd()*CH;
        const h = groundAt(x,z);
        if(h < SEA_Y+0.8) continue;
        if(riverInfo(x,z).d < RIVER_HW+0.8) continue;
        if(trailDist(x,z) < 1.6) continue;
        const sca2 = s0 + rnd()*(s1-s0);
        const sz = impSize(sp, sca2, rnd);
        (imps[sz.key] = imps[sz.key] || []).push({x:x, y:h, z:z, w:sz.w, h:sz.h, yaw:rnd()*6.283, tint:sz.tint});
      }
    };
    putBill('bush', 2, 0.7, 1.5);
    putBill('grass1', 6, 0.7, 1.4);
    // floor decals under the tree line: this is what stops the floor reading as a plane
    for(const p of planted){
      if(rnd() > 0.55) continue;
      const n = 1 + Math.floor(rnd()*3);
      for(let i=0;i<n;i++){
        const a = rnd()*6.283, d = 1.0 + rnd()*4.0;
        const x = p.x + Math.cos(a)*d, z = p.z + Math.sin(a)*d;
        const h = groundAt(x,z);
        if(h < SEA_Y+0.8) continue;
        if(riverInfo(x,z).d < RIVER_HW+0.8) continue;
        const kind2 = rnd() < 0.55 ? 'leaf_litter' : (rnd() < 0.6 ? 'forest_floor' : 'moss_overlay');
        decals[kind2].push({x:x, y:h + 0.05, z:z, w:2.4 + rnd()*3.4, ry:rnd()*6.283});
      }
    }
  }

  if(!parts.length && !bills.length && !billsBroad.length && !billsDead.length && !Object.keys(imps).length && !Object.keys(scatter).length) return {mesh:null, barkMesh:null, colliders:colliders, cards:cards, bills:bills, billsBroad:billsBroad, billsDead:billsDead, imps:imps, scatter:scatter, decals:decals, trees:planted.length, fullTrees:fullTrees, kids:kids, birches:birches};
  let mesh = null, barkMesh = null;
  if(parts.length){
    // two meshes: bark parts carry the bark atlas, everything else stays flat colour.
    // One atlas for both meant every non-bark prop sampled bark texels, and any texel
    // that was empty rendered black.
    const barkParts = [], plainParts = [];
    for(const p of parts){
      const g = p.geo;
      if(g===G_TRUNK || g===G_BRANCH || g===G_LIMB || g===G_ROOT || g===G_LOG) barkParts.push(p);
      else plainParts.push(p);
    }
    if(plainParts.length){
      mesh = new THREE.Mesh(mergeParts(plainParts), PROP_PLAIN_MAT);
      mesh.castShadow = detail===1;
      mesh.receiveShadow = false;
    }
    if(barkParts.length){
      barkMesh = new THREE.Mesh(mergePartsUV(barkParts), PROP_MAT);
      barkMesh.castShadow = detail===1;
      barkMesh.receiveShadow = false;
    }
  }
  return {mesh:mesh, barkMesh:barkMesh, colliders:colliders, cards:cards, bills:bills, billsBroad:billsBroad, billsDead:billsDead, imps:imps, scatter:scatter, decals:decals, trees:planted.length, fullTrees:fullTrees, kids:kids, birches:birches, parts:parts};
}

// ---------- props on the DRAWN surface, not the analytic one ----------
// The chunk mesh samples terrainHeight on a 24 / 10 / 4 grid and interpolates between those
// samples. On a curved slope the analytic surface bulges above the drawn one, so every prop
// placed at terrainHeight(x,z) hung in the air above the hillside with its shadow downhill -
// the floating logs and rocks. Everything placed inside a chunk is snapped to that chunk's own
// mesh by raycast.
let GY = null;
function groundAt(x, z){ return GY ? GY(x, z) : terrainHeight(x, z); }
const _gyRay = new THREE.Raycaster(); _gyRay.far = 900;
const _gyDown = new THREE.Vector3(0, -1, 0), _gyUp = new THREE.Vector3(0, 1, 0);
// The same surface, computed instead of raycast. meshGroundFn() raycast every single placement against
// the chunk mesh - a thousand-odd triangle tests per prop, which is where the boot time went. The grid
// the mesh is built from is already known, so interpolate that instead: same surface, O(1) per lookup.
function gridGroundFn(x0, z0, segs){
  const N = segs+1, step = CH/segs;
  const H = new Float32Array(N*N);
  for(let j=0;j<N;j++) for(let i=0;i<N;i++) H[j*N+i] = terrainHeight(x0+i*step, z0+j*step);
  return (x, z) => {
    const fx = (x-x0)/step, fz = (z-z0)/step;
    const i = Math.floor(fx), j = Math.floor(fz);
    const u = fx-i, v = fz-j;
    const ci = Math.max(0, Math.min(segs-1, i)), cj = Math.max(0, Math.min(segs-1, j));
    const h00 = H[cj*N+ci], h10 = H[cj*N+ci+1], h01 = H[(cj+1)*N+ci], h11 = H[(cj+1)*N+ci+1];
    const hh = (h00*(1-u)+h10*u)*(1-v) + (h01*(1-u)+h11*u)*v;
    // on the voxel surface everything stands on a block top: a tree placed on the smooth field
    // would hang in the air above the cubes, which is the whole class of bug this removes
    return VOXEL ? Math.floor(hh/VOX_H)*VOX_H : hh;
  };
}
function meshGroundFn(mesh){
  mesh.updateMatrixWorld(true);
  return (x, z) => {
    _gyRay.set(new THREE.Vector3(x, 500, z), _gyDown);
    let hits = _gyRay.intersectObject(mesh, false);
    if(hits.length) return hits[0].point.y;
    _gyRay.set(new THREE.Vector3(x, 500, z), _gyUp);
    hits = _gyRay.intersectObject(mesh, false);
    return hits.length ? hits[0].point.y : terrainHeight(x, z);
  };
}

// ---------- chunk manager ----------
const World = {
  group: new THREE.Group(),
  chunks: new Map(),
  queue: [],
  built: 0,
  lastPx: 1e9, lastPz: 1e9,
  treeCount: 0,

  key(cx,cz){ return cx+','+cz; },

  lodFor(dist){
    if(dist < LOD0_R) return 0;
    if(dist < LOD1_R) return 1;
    if(dist < LOD2_R) return 2;
    return -1;
  },

  makeChunk(cx,cz,dist){
    const g = new THREE.Group();
    const lod = this.lodFor(dist);
    const segs = VOXEL ? (lod===0? 96 : lod===1? 40 : 16) : (lod===0? 24 : lod===1? 10 : 4);   // finer near the player: flat-shaded face edges were reading as hairlines on the grass
    const _terMesh = buildChunkTerrainMesh(cx,cz,segs);
    g.add(_terMesh);
    // standing water in the swamp: a flat sheet at the water table, hidden by any land above it
    const wc = regionAt(cx*CH+CH_OFF+CH/2, cz*CH+CH_OFF+CH/2);
    if((wc.swamp||0) > 0.28){
      let mn = 1e9;
      for(let i=0;i<=4;i++) for(let j=0;j<=4;j++){
        const hh = terrainHeight(cx*CH+CH_OFF+i*CH/4, cz*CH+CH_OFF+j*CH/4);
        if(hh<mn) mn=hh;
      }
      if(mn < POND_Y-0.15){
        // overlap the neighbouring chunks so the sheet has no straight seams across a basin
        const pg = new THREE.PlaneGeometry(CH*2, CH*2, 1, 1); pg.rotateX(-Math.PI/2);
        const pm = new THREE.Mesh(pg, POND_MAT);
        pm.position.set(cx*CH+CH_OFF+CH/2, POND_Y + (((cx*7+cz*13)%5)*0.004), cz*CH+CH_OFF+CH/2);
        g.add(pm);
        // reeds and roots along the shoreline
        const rr = mulberry32((cx*2654435761 ^ cz*40503 ^ 7717) >>> 0);
        const reeds = [];
        for(let i=0;i<420;i++){
          const x = cx*CH+CH_OFF+rr()*CH, z = cz*CH+CH_OFF+rr()*CH;
          const h = terrainHeight(x,z);
          if(h > POND_Y-0.10 && h < POND_Y+1.7){
            const n = 4+Math.floor(rr()*6);
            for(let k=0;k<n;k++){
              pushPart(reeds, G_BLADE, x+(rr()-0.5)*0.9, h, z+(rr()-0.5)*0.9,
                       (rr()-0.5)*0.45, rr()*6.28, (rr()-0.5)*0.45,
                       1.0+rr()*0.6, 1.5+rr()*1.3, 1.0+rr()*0.6,
                       rr()<0.35?0x8d8a55:0x6f8443, 0.20);
            }
          }
        }
        // reeds get their own plain material: on the prop material they sample the
        // bark atlas through UVs they do not have, and every clump renders black
        if(reeds.length) g.add(new THREE.Mesh(mergeParts(reeds), REED_MAT));
      }
    }
    let impKeys = [];
    if(dist < PROP_R){
      GY = gridGroundFn(cx*CH+CH_OFF, cz*CH+CH_OFF, segs);
      let pr;
      try{ pr = buildChunkProps(cx,cz,dist,this.lastPx,this.lastPz); }
      finally { GY = null; }
      impKeys = pr.imps ? Object.keys(pr.imps) : [];
      if(pr.mesh){ g.add(pr.mesh); g.userData.parts = pr.parts; }
      if(pr.barkMesh){ g.add(pr.barkMesh); }
      if(pr.cards){
        const mb = buildCardMesh(pr.cards.broad, LEAF_MAT_BROAD);
        const mp = buildCardMesh(pr.cards.pine, LEAF_MAT_PINE);
        const ms = buildContactMesh(pr.cards.shade);
        const mg = buildTuftMesh(pr.cards.blade);
        if(mb) g.add(mb);
        if(mp) g.add(mp);
        if(ms) g.add(ms);
        if(mg) g.add(mg);
        g.userData.cards = (pr.cards.broad.length||0) + (pr.cards.pine.length||0);
      }
      if(pr.imps){
        // one batch per species for the whole island, filled from this chunk's block
        for(const key in pr.imps) impBatchSet(this.key(cx,cz), pr.imps[key], key);
      }
      if(pr.scatter){
        for(const key in pr.scatter){
          const arr = scatterMesh(key, pr.scatter[key]);
          if(arr) for(const m of arr){
            // far trees are 154-260 triangles of silhouette; they do not earn a shadow pass
            if(key.indexOf('_far') > 0) m.castShadow = false;
            // Garo's foliage is a pale mint; on this olive floor it read as lit-up. Pull it into
            // the world's green without touching his model.
            if(key.indexOf('tree_') === 0) m.material = treeTintMat(key, m.material, key.indexOf('_far')>0 ? 0.66 : 0.80);
            g.add(m);
          }
        }
      }
      if(pr.decals){
        for(const name in pr.decals){
          const md = decalMesh(name, pr.decals[name]);
          if(md) g.add(md);
        }
      }
      if(pr.bills){
        const mbf = buildBillMesh(pr.bills, BILL_MAT);
        if(mbf) g.add(mbf);
        const mbd = buildBillMesh(pr.billsDead, BILL_MAT_DEAD);
        if(mbd) g.add(mbd);
        g.userData.bills = pr.bills.length + pr.billsDead.length;
        g.userData.trees = pr.trees;
        g.userData.fullTrees = pr.fullTrees;
        g.userData.kids = pr.kids || [];
        g.userData.birches = pr.birches || [];
      }
      for(const c of pr.colliders) COLLIDERS.push(c);
      g.userData.colliders = pr.colliders;
    } else {
      g.userData.colliders = [];
    }
    g.userData.lod = lod;
    g.userData.cx = cx; g.userData.cz = cz;
    g.userData.impKeys = impKeys;
    ensureVertexColour(g);
    return g;
  },

  dropChunk(key){
    const g = this.chunks.get(key);
    if(!g) return;
    // its imposter blocks belong to the global batches, not to this group
    if(g.userData.impKeys) for(const k of g.userData.impKeys) impBatchFree(key, k);
    const cols = g.userData.colliders || [];
    for(const c of cols){ const i=COLLIDERS.indexOf(c); if(i>=0) COLLIDERS.splice(i,1); }
    g.traverse(o=>{ if(o.isMesh){
      if(o.geometry && o.geometry !== G_CARD) o.geometry.dispose();
      if(o.isInstancedMesh) o.dispose();
    } });
    this.group.remove(g);
    this.chunks.delete(key);
  },

  update(px,pz,force){
    // rebuild when the player has moved a chunk or a half
    const moved = Math.abs(px-this.lastPx) + Math.abs(pz-this.lastPz);
    if(!force && moved < CH*0.5) { this.drain(); return; }
    this.lastPx = px; this.lastPz = pz;

    const ccx = Math.floor((px-CH_OFF)/CH), ccz = Math.floor((pz-CH_OFF)/CH);
    const rChunks = Math.ceil(LOD2_R/CH)+1;
    const want = new Map();
    for(let dz=-rChunks; dz<=rChunks; dz++){
      for(let dx=-rChunks; dx<=rChunks; dx++){
        const cx=ccx+dx, cz=ccz+dz;
        if(cx<0||cz<0||cx>=CHUNKS_PER_SIDE||cz>=CHUNKS_PER_SIDE) continue;
        const d = Math.hypot((cx+0.5)*CH+CH_OFF-px, (cz+0.5)*CH+CH_OFF-pz);
        if(d > LOD2_R+CH) continue;
        want.set(this.key(cx,cz), {cx:cx, cz:cz, d:d});
      }
    }
    // drop chunks we no longer want
    for(const k of Array.from(this.chunks.keys())){
      if(!want.has(k)) this.dropChunk(k);
    }
    // queue new or wrong-LOD chunks, nearest first
    const todo = [];
    for(const [k,v] of want){
      const have = this.chunks.get(k);
      const lod = this.lodFor(v.d);
      if(have && have.userData.lod===lod && Math.abs((have.userData.dist||0)-v.d) < 40) continue;
      if(have && have.userData.lod===lod) continue;
      todo.push(v);
    }
    todo.sort((a,b)=>a.d-b.d);
    const inQ = new Set(this.queue.map(q=>this.key(q.cx,q.cz)));
    for(const v of todo){ const kk=this.key(v.cx,v.cz); if(!inQ.has(kk)){ inQ.add(kk); this.queue.push(v); } }
    if(this.queue.length > 60) this.queue.length = 60;
    this.drain();
  },

  drain(){
    // build against a TIME budget, not a count. Five chunks a frame measured 9.5-15 ms each
    // in the test browser, so one frame could spend 75 ms building and the player feels it as
    // a hitch every time he crosses a boundary. 4 ms a frame keeps streaming invisible and
    // only delays the far ring by a few frames.
    const t0 = (typeof performance!=='undefined') ? performance.now() : 0;
    const budgetMs = 4.0;
    let built = 0;
    while(this.queue.length && (built === 0 || (performance.now() - t0) < budgetMs)){
      built++;
      const v = this.queue.shift();
      const k = this.key(v.cx, v.cz);
      try{
        if(this.chunks.has(k)) this.dropChunk(k);
        const g = this.makeChunk(v.cx, v.cz, v.d);
        g.userData.dist = v.d;
        this.group.add(g);
        this.chunks.set(k, g);
        this.built++;
      }catch(err){
        this.errors = this.errors || [];
        if(this.errors.length < 20) this.errors.push(v.cx+','+v.cz+': '+err.message);
      }
    }
  },

  stats(){
    let trees=0;
    for(const g of this.chunks.values()) trees += (g.userData.colliders||[]).length;
    return {chunks:this.chunks.size, queued:this.queue.length, colliders:trees, errors:(this.errors||[]).length};
  }
};


// ---------- trees: procedural species, alpha-tested leaf cards, instanced ----------
// No external models and no image files: the leaf silhouettes are drawn into a
// canvas at boot and the trunks are built from tapered cylinders. Leaf cards are
// alpha *tested* (cut out, never blended) so they write depth, need no sorting and
// cost one instanced draw call per chunk.

const LEAF_U = { value: 0 };                       // shared wind clock
const LEAF_PLAYER = { value: new THREE.Vector3() };  // camera-vs-player clip for leaf cards
// the sun sits at a fixed offset from the player, so its direction is a constant
const SUN_DIR = SUN_OFFSET.clone().normalize();

// one leaf card's colour. A tree gets its own tone, cards low in the canopy and
// close to the trunk go dark (that is the canopy meeting the trunk), and cards at
// the top go pale and warm where the sun catches them. One flat green is what made
// the foliage read as painted cardboard.
const _lc = new THREE.Color();
function leafColor(base, tv, hf, out, rnd){
  // the crown used to gain 32% brightness and 11% green over the base tint, which put the near
  // cards at a chartreuse that no tree at 20 m shares. The far canopy is a deep green, so the
  // near leaves have to land on the same green or walking towards a tree changes its colour.
  const shade = tv * (0.84 + 0.18*hf) * (0.86 + 0.18*out) * (0.94 + rnd()*0.12);
  _lc.set(base).multiplyScalar(shade);
  _lc.r *= 0.96 + 0.06*hf;
  _lc.g *= 0.98 + 0.06*hf;
  return _lc.getHex();
}

// light through the leaves: a card between the eye and the sun glows, which is the
// one thing that stops foliage looking like flat painted cardboard
function addBacklight(m, amount, power){
  const prev = m.onBeforeCompile;
  m.onBeforeCompile = (sh, r)=>{
    if(prev) prev(sh, r);
    sh.uniforms.uSunDir = { value: SUN_DIR };
    sh.uniforms.uBack = { value: amount };
    sh.uniforms.uPow = { value: power || 2.2 };
    sh.vertexShader = 'varying vec3 vLeafW;\nvarying vec3 vLeafN;\n' + sh.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
       vec4 _lw = vec4(transformed, 1.0);
       #ifdef USE_INSTANCING
         _lw = instanceMatrix * _lw;
         vLeafN = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
       #else
         vLeafN = normalize(mat3(modelMatrix) * normal);
       #endif
       vLeafW = (modelMatrix * _lw).xyz;`);
    // vLeafN is USED in the fragment shader below, so it has to be declared there too: the
    // vertex stage declaring it is not enough, and the whole leaf material failed to compile
    // (silently - the cards simply did not draw, which left only the far imposters).
    sh.fragmentShader = 'uniform vec3 uSunDir;\nuniform float uBack;\nuniform float uPow;\nvarying vec3 vLeafW;\nvarying vec3 vLeafN;\n' + sh.fragmentShader.replace(
      '#include <dithering_fragment>',
      `#include <dithering_fragment>
       vec3 _lv = normalize(vLeafW - cameraPosition);
       float _lb = pow(max(dot(_lv, uSunDir), 0.0), uPow);
       gl_FragColor.rgb += diffuseColor.rgb * uBack * _lb;
       // cards facing the sun read brighter than cards edge on: without this every clump in
       // the canopy is the same dark green and the tree is a flat silhouette
       float _nl = abs(dot(normalize(vLeafN), uSunDir));
       gl_FragColor.rgb *= 0.70 + 0.62 * _nl;`);
  };
  return m;
}


// ---------- mip chains that keep their alpha ----------
// The default box filter averages alpha with everything else, so at small mip levels a thin
// leaf's alpha averages down to about 0.4 and the alpha test then keeps whichever random
// pixels happened to land above the line: the canopy dissolves into speckle with distance.
// This builds the chain by hand, taking the MAX alpha of each 2x2 block (coverage survives)
// and an alpha-weighted colour average.
function coverageMips(src){
  const levels = [src];
  let cur = src, w = src.width, h = src.height;
  while(w > 1 || h > 1){
    const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1);
    const cv = document.createElement('canvas'); cv.width = nw; cv.height = nh;
    const cx = cv.getContext('2d', {willReadFrequently:true});
    const scx = cur.getContext('2d', {willReadFrequently:true});
    const sd = scx.getImageData(0, 0, w, h).data;
    const out = cx.createImageData(nw, nh);
    const a = out.data;
    for(let y=0;y<nh;y++) for(let x=0;x<nw;x++){
      let m = 0, r = 0, g = 0, b = 0, ws = 0;
      for(let oy=0;oy<2;oy++) for(let ox=0;ox<2;ox++){
        const sx = Math.min(w-1, x*2+ox), sy = Math.min(h-1, y*2+oy);
        const i = (sy*w + sx)*4;
        const al = sd[i+3]/255;
        if(al > m) m = al;
        r += sd[i]*al; g += sd[i+1]*al; b += sd[i+2]*al; ws += al;
      }
      const j = (y*nw + x)*4;
      a[j]   = ws > 0 ? Math.round(r/ws) : 0;
      a[j+1] = ws > 0 ? Math.round(g/ws) : 0;
      a[j+2] = ws > 0 ? Math.round(b/ws) : 0;
      a[j+3] = Math.round(m*255);
    }
    cx.putImageData(out, 0, 0);
    levels.push(cv);
    cur = cv; w = nw; h = nh;
  }
  return levels;
}
function foliageTexture(cv){
  const t = new THREE.CanvasTexture(cv);
  t.encoding = THREE.sRGBEncoding;        // leaf colour, not a mask
  t.mipmaps = coverageMips(cv);
  t.generateMipmaps = false;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.anisotropy = 2;
  t.needsUpdate = true;
  return t;
}

function makeLeafTexture(kind){
  // 128 was far too coarse for how close the camera gets: one card covered two metres with
  // 128 pixels, so every leaf edge was a stair step and the canopy read as flat stickers.
  // The shapes are still drawn in a 128-unit space, then scaled up four times.
  const S = 512, cv = document.createElement('canvas');
  cv.width = cv.height = S;
  const c = cv.getContext('2d');
  c.clearRect(0, 0, S, S);
  c.scale(S/128, S/128);
  try{ c.filter = 'blur(0.30px)'; }catch(e){}
  const rnd = mulberry32(kind === 'pine' ? 991 : 733);
  if(kind === 'pine'){
    // a dense needle spray: thick fan of needles off a spine, so the quad stays
    // mostly opaque even in the small mip levels (alpha test would erase it otherwise)
    c.strokeStyle = '#eef4e6';
    c.lineCap = 'round';
    for(let i=0;i<70;i++){
      const t = i/69, y = 4 + t*120, len = 52*(1-0.30*t) + rnd()*12;
      const a = 0.28 + rnd()*0.36;
      c.lineWidth = 3.0 + rnd()*2.4;
      for(const s2 of [-1,1]){
        c.beginPath();
        c.moveTo(64, y);
        c.lineTo(64 + s2*len*Math.cos(a), y + len*Math.sin(a)*0.9);
        c.stroke();
      }
    }
    c.fillStyle = '#eef4e6';
    c.fillRect(58, 2, 12, 124);
  } else {
    // Real leaves, drawn as leaves. The first version was a pile of blobs: raising the
    // texture to 512 only made the blobs sharper, and a sharp blob is still a blob, which is
    // why the canopy went from "stickers" to "static". This draws a pointed leaf with a stem
    // and a midrib, hangs them alternately along a curved stem, and puts sprigs on the card
    // with real transparent gaps between them, so the pixels have a shape to resolve.
    c.lineCap = 'round';
    const leafShape = (L, W, alpha)=>{
      c.fillStyle = 'rgba(244,250,236,'+alpha.toFixed(3)+')';
      c.beginPath();
      c.moveTo(0, 0);
      c.bezierCurveTo(W, -L*0.26, W*0.80, -L*0.76, 0, -L);
      c.bezierCurveTo(-W*0.80, -L*0.76, -W, -L*0.26, 0, 0);
      c.closePath();
      c.fill();
      c.strokeStyle = 'rgba(226,238,210,'+(alpha*0.55).toFixed(3)+')';
      c.lineWidth = Math.max(0.8, W*0.14);
      c.beginPath(); c.moveTo(0, 0); c.lineTo(0, -L*0.92); c.stroke();
    };
    const sprig = (x, y, ang, len, n)=>{
      c.save(); c.translate(x, y); c.rotate(ang);
      c.strokeStyle = 'rgba(232,242,216,0.92)';
      c.lineWidth = 2.6;
      c.beginPath(); c.moveTo(0, 0); c.quadraticCurveTo(len*0.10, -len*0.55, 0, -len); c.stroke();
      for(let i=0;i<n;i++){
        const t = (i + 0.75) / n;
        const px = len*0.10*2*t*(1-t);
        const py = -len*t;
        const side = (i % 2) ? 1 : -1;
        c.save(); c.translate(px, py); c.rotate(side*(0.60 + rnd()*0.40));
        leafShape(35 + rnd()*17, 10 + rnd()*4.5, 0.90 + rnd()*0.10);
        c.restore();
      }
      c.save(); c.translate(0, -len); c.rotate((rnd()-0.5)*0.35);
      leafShape(30 + rnd()*10, 8 + rnd()*3, 0.92 + rnd()*0.08);
      c.restore();
      c.restore();
    };
    // FOUR VARIANTS IN ONE ATLAS. One card shape repeated across a canopy is a visible repeat at
    // 4 m, and a card that is mostly holes reads as confetti however many you stack. So this one
    // 512 texture holds four 256 cells - dense, mid, open, wide open - and the leaf shader picks a
    // cell per instance from a hash of its position, on top of the per-instance rotation and
    // scale. Same texture memory as a single 512 card, which matters: he loads this on mobile data.
    // TWO cells, not four. Four looked better but cost 2.3x the boot time in the browser -
    // measured: 38.7 s to ready before the atlas, 90.4 s with four cells, and the only work added
    // was canvas drawing. Two variants kill the visible repeat, which is the point, at roughly the
    // old cost. A card is drawn once either way; this is a fill-rate bill, not a memory bill.
    const VARS = [
      { a:13, b:6, c2:10, d:7 },   // dense
      { a:9,  b:3, c2:6,  d:3 },   // open
      { a:10, b:5, c2:8, d:6 }     // solid clump: the big leaves below do the filling
    ];
    const CELLS = [[0,0],[256,0],[0,256]];
    for(let v=0; v<VARS.length; v++){
      const V = VARS[v], ox = CELLS[v][0], oy = CELLS[v][1];
      c.save();
      c.setTransform(0.5, 0, 0, 0.5, ox, oy);   // the drawing below is written in 512-space
      for(let i=0;i<V.a;i++){
        const a = (i/V.a)*Math.PI*2 + (rnd()-0.5)*0.30;
        const r = 26 + rnd()*46;
        const x = 256 + Math.cos(a)*r, y = 256 + Math.sin(a)*r*0.94;
        const out = a + Math.PI*0.5 + (rnd()-0.5)*0.7;
        sprig(x, y, out, 62 + rnd()*44, 4 + Math.floor(rnd()*3));
      }
      for(let i=0;i<V.b;i++){
        const a = rnd()*Math.PI*2, r = Math.sqrt(rnd())*58;
        sprig(256 + Math.cos(a)*r, 256 + Math.sin(a)*r, rnd()*Math.PI*2, 54 + rnd()*36, 4 + Math.floor(rnd()*2));
      }
      for(let i=0;i<V.c2;i++){
        const a = rnd()*Math.PI*2, r = Math.sqrt(rnd())*66;
        sprig(256 + Math.cos(a)*r, 256 + Math.sin(a)*r, rnd()*Math.PI*2, 60 + rnd()*40, 5 + Math.floor(rnd()*2));
      }
      for(let i=0;i<V.d;i++){
        const a = rnd()*Math.PI*2, r = 40 + Math.sqrt(rnd())*52;
        sprig(256 + Math.cos(a)*r, 256 + Math.sin(a)*r, rnd()*Math.PI*2, 66 + rnd()*34, 5 + Math.floor(rnd()*2));
      }
      if(v === 2){
        // the solid cell: big leaves packed through the middle so two overlapping cards leave no
        // hole. The sprigs above still fray the outline, so a card of this cell on a silhouette
        // does not read as a green paddle.
        for(let i=0;i<11;i++){
          const a = rnd()*Math.PI*2, r = Math.sqrt(rnd())*118;
          c.save(); c.translate(256 + Math.cos(a)*r, 256 + Math.sin(a)*r); c.rotate(rnd()*Math.PI*2);
          leafShape(52 + rnd()*26, 14 + rnd()*7, 0.95 + rnd()*0.05);
          c.restore();
        }
      }
      c.restore();
    }

  }

  return foliageTexture(cv);
}

const LEAF_TEX_BROAD = makeLeafTexture('broad');
const LEAF_TEX_PINE  = makeLeafTexture('pine');

function makeLeafMaterial(tex, atlas){
  const m = new THREE.MeshLambertMaterial({
    map: tex, alphaTest: 0.26, transparent: false,
    side: THREE.DoubleSide, depthWrite: true,
    // a backlit card has no sun on its face and used to go to pure black in front of
    // the camera: a small self-lit floor keeps foliage green in silhouette
    emissive: 0x161d12, emissiveIntensity: 1.0
  });
  m.onBeforeCompile = (sh)=>{
    sh.fragmentShader = sh.fragmentShader.replace('#include <alphatest_fragment>', `
      float _leafD = length(vLeafW - cameraPosition);
      float _leafThr = alphaTest + smoothstep(30.0, 130.0, _leafD) * 0.30;
      if (diffuseColor.a < _leafThr) discard;
    `);
    sh.uniforms.uTime = LEAF_U;
    sh.uniforms.uPlayer = LEAF_PLAYER;
    // uPlayer has to be declared here or the shader fails to compile and every card
    // disappears, leaving a forest of bare poles
    // vCell is declared in BOTH stages: a varying the fragment uses must be declared there too,
    // and a shader that fails to compile takes the whole leaf material with it, silently.
    sh.vertexShader = 'uniform float uTime;\nuniform vec3 uPlayer;\nvarying vec3 vWorldP;\nvarying vec2 vCell;\n' + sh.vertexShader.replace(
      '#include <project_vertex>',
      `#include <project_vertex>
       #ifdef USE_INSTANCING
         vWorldP = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
         vec3 _cardC = (modelMatrix * instanceMatrix * vec4(0.0,0.0,0.0,1.0)).xyz;
         // a whole card is dropped when it hangs close over the camera: a 5 m canopy
         // card whose corner reaches the lens cannot be fixed per fragment
         // cull by the card's own size, not a fixed radius: a canopy card 5 m across
         // reaches the lens from far further out than a bush card does
         float _cardR = max(length(instanceMatrix[0].xyz), length(instanceMatrix[1].xyz));
         if(distance(_cardC, cameraPosition) < max(2.2, _cardR*0.95)){
           transformed = vec3(0.0);
         }
         // and drop any card that sits in the corridor between the lens and the player,
         // however big it is: that is the polygon that keeps hanging in the top of frame
         vec3 _seg = uPlayer - cameraPosition;
         float _t = clamp(dot(_cardC - cameraPosition, _seg) / max(dot(_seg,_seg), 0.001), 0.0, 1.0);
         vec3 _near = cameraPosition + _seg*_t;
         if(distance(_cardC, _near) < 1.7 && distance(_cardC, cameraPosition) < 10.0){
           transformed = vec3(0.0);
         }
         // and anything hanging over the lens from above: a canopy card overhead fills
         // the top of the frame with one dark polygon however far its centre is
         float _horiz = distance(_cardC.xz, cameraPosition.xz);
         // 7.5 m stripped the canopy off every near tree - cards above the camera within 7.5 m were
         // dropped wholesale, which is why near trunks read as bare poles with a few sprigs at the top.
         // 2.6 m keeps the overhead-polygon fix and gives the trees their crowns back.
         if(_cardC.y > cameraPosition.y + 0.6 && _horiz < 2.6){
           transformed = vec3(0.0);
         }
       #else
         vWorldP = (modelMatrix * vec4(transformed, 1.0)).xyz;
       #endif`);
    sh.fragmentShader = 'uniform vec3 uPlayer;\nvarying vec3 vWorldP;\nvarying vec2 vCell;\n' + sh.fragmentShader.replace(
      'void main() {',
      `void main() {
       // a leaf card right on the lens, or one hanging between the camera and the
       // player, is the ugliest thing in the frame: cut it out
       {
         vec3 toC = vWorldP - cameraPosition;
         float dC = length(toC);
         if(dC < 3.0) discard;
         // merged canopy geometry (full trees are one mesh, so no per-instance rule can
         // reach it) hanging above the lens: cut it out to a much larger radius
         if(vWorldP.y > cameraPosition.y + 0.35 && dC < 9.0) discard;
         vec3 toP = uPlayer - cameraPosition;
         float dP = length(toP);
         if(dP > 0.5 && dC < dP - 0.25){
           float t = dot(toC, toP)/(dP*dP);
           if(t > 0.0 && t < 1.0 && length(toC - toP*t) < 0.62) discard;
         }
       }`);
    sh.vertexShader = sh.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
       #ifdef USE_INSTANCING
         vec3 iph = instanceMatrix[3].xyz;
         // which atlas cell this card shows: a hash of its own position, so a clump of cards is
         // not four copies of the same shape. Free - no extra attribute, no extra texture.
         // A card inside the crown takes the solid cell; a card on the silhouette takes one of
         // the two frayed cells. Which one it is rides on the sign of the instance's X scale, set
         // when the tree is built: no extra attribute, no second material, no extra draw call.
         // A negative X scale mirrors the card, which for a leaf cluster is invisible.
         float _inner = step(instanceMatrix[0].x, 0.0);
         float _ha = fract(sin(dot(iph.xz, vec2(12.9898, 78.233))) * 43758.5453);
         vCell = mix(vec2(step(0.5, _ha) * 0.5, 0.0), vec2(0.0, 0.5), _inner);
       #else
         vec3 iph = vec3(0.0);
         vCell = vec2(0.0);
       #endif
       float ph = iph.x*0.42 + iph.z*0.31;
       float sway = sin(uTime*1.5 + ph)*0.10 + sin(uTime*2.6 + ph*1.9)*0.04;
       transformed.x += sway;
       transformed.z += sway*0.6;`);
    if(atlas){
      // one 512 texture, four 256 cells: map the card's 0..1 uv into the cell this instance picked
      sh.fragmentShader = sh.fragmentShader.replace('texture2D( map, vUv )',
        'texture2D( map, vUv*0.5 + vCell )');
    }
  };
  return addBacklight(m, 0.34);
}
// grass blades: the same wind clock as the leaves, weighted so the tips move and the
// roots stay planted. Instanced, one draw call per near chunk.
const GRASS_MAT = (()=>{
  const m = new THREE.MeshLambertMaterial({ side:THREE.DoubleSide });
  m.onBeforeCompile = (sh)=>{
    sh.uniforms.uTime = LEAF_U;
    sh.vertexShader = 'uniform float uTime;\n' + sh.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
       #ifdef USE_INSTANCING
         vec3 _gph = instanceMatrix[3].xyz;
       #else
         vec3 _gph = vec3(0.0);
       #endif
       float _gw = clamp(transformed.y/0.62, 0.0, 1.0);
       float _gp = _gph.x*0.85 + _gph.z*0.63;
       float _gs = (sin(uTime*2.1 + _gp)*0.055 + sin(uTime*3.7 + _gp*1.7)*0.025) * _gw;
       transformed.x += _gs; transformed.z += _gs*0.55;`);
    // UP-FACING NORMALS. A grass card is a near-vertical plane, so its true normal points sideways
    // and the blade goes black whenever the sun is not square on to it: at eye level the whole field
    // read as dark scrub, and from above as dark specks on pale ground. Bending the normal toward
    // the sky - mostly up at the tip, nearer the card's own normal at the root - makes grass light
    // like the ground it grows out of, without flickering dark as the camera turns.
    sh.vertexShader = 'varying float vGN;\n' + sh.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
       vGN = clamp(transformed.y / 0.62, 0.0, 1.0);`);
    sh.fragmentShader = 'varying float vGN;\n' + sh.fragmentShader.replace(
      '#include <normal_fragment_begin>',
      `#include <normal_fragment_begin>
       {
         vec3 _upW = vec3(0.0, 1.0, 0.0);
         vec3 _nW = normalize((vec4(normal, 0.0) * viewMatrix).xyz);
         float _k = mix(0.55, 0.95, vGN);
         normal = normalize((viewMatrix * vec4(normalize(mix(_nW, _upW, _k)), 0.0)).xyz);
         geometryNormal = normal;
       }`);
  };
  return m;
})();

// a grass tuft drawn once into a texture: a fan of blades on a transparent card.
// One quad per tuft costs two triangles and reads as a dozen blades, which is the only
// way grass gets dense enough to see on a phone.
function makeGrassTuftTexture(){
  const S=128, cv=document.createElement('canvas'); cv.width=cv.height=S;
  const c=cv.getContext('2d');
  c.clearRect(0,0,S,S);
  const rnd=mulberry32(9182);
  // a fan of tapered blades: wide at the base, a point at the tip, with real gaps
  // between them so the card silhouette is spiky, not a solid block
  for(let i=0;i<20;i++){
    const x0=16+rnd()*96;
    const h=42+rnd()*84;
    const bend=(rnd()-0.5)*34;
    const w=2.0+rnd()*3.2;
    const g=150+Math.floor(rnd()*95);
    const tipx=x0+bend, tipy=S-1-h;
    // the blades carry most of the frame's green: at 0.80/0.50 against the green the
    // tuft also gets from its instance colour, the product was the saturated carpet
    c.fillStyle='rgba('+Math.floor(g*0.94)+','+g+','+Math.floor(g*0.80)+',1)';
    c.beginPath();
    c.moveTo(x0-w, S);
    c.quadraticCurveTo(x0-w*0.5+bend*0.35, S-1-h*0.55, tipx, tipy);
    c.quadraticCurveTo(x0+w*0.5+bend*0.35, S-1-h*0.55, x0+w, S);
    c.closePath();
    c.fill();
  }
  // darken the roots and light the tips: without this every tuft is one flat value
  // and the field reads as a painted carpet instead of depth
  c.globalCompositeOperation='source-atop';
  const gr=c.createLinearGradient(0,S,0,S*0.18);
  gr.addColorStop(0,'rgba(14,20,12,0.40)');
  gr.addColorStop(0.45,'rgba(18,24,14,0.14)');
  gr.addColorStop(1,'rgba(255,255,255,0.10)');
  c.fillStyle=gr; c.fillRect(0,0,S,S);
  c.globalCompositeOperation='source-over';
  return foliageTexture(cv);
}
// ── wind: a lattice noise field on a plain float hash (no GLSL3 needed) ──────
// Ported from boona13/threejs-grass-water-shaders (MIT), src/grass/windNoise.glsl.ts.
// The original uses uintBitsToFloat under THREE.GLSL3; this is the same lattice
// sampled with a fract-based hash so it runs in the GLSL1 materials we already use.
const WIND_GLSL = `
float windHash(vec2 p){
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float windNoise(vec2 xz, float t){
  vec2 uv = xz * 0.1 + vec2(t * 1.2, 0.0);
  vec2 i = floor(uv), f = fract(uv);
  vec2 s = f * f * (3.0 - 2.0 * f);
  float n00 = windHash(i);
  float n10 = windHash(i + vec2(1.0, 0.0));
  float n01 = windHash(i + vec2(0.0, 1.0));
  float n11 = windHash(i + vec2(1.0, 1.0));
  return mix(mix(n00, n10, s.x), mix(n01, n11, s.x), s.y);
}
`;
// push field: grass lies away from two moving points - his legs, and whatever
// bolts through the field (a hare, a deer). Same idea as pushCenter/pushRadius/
// pushStrength in the source GrassField.ts, doubled so an animal also parts it.
const GRASS_PUSH = {
  c0: { value: new THREE.Vector2(0, 0) }, r0: { value: 1.15 }, s0: { value: 0.30 },
  c1: { value: new THREE.Vector2(0, 0) }, r1: { value: 0.00 }, s1: { value: 0.00 },
};

const GRASS_CARD_MAT = (()=>{
  const m = new THREE.MeshLambertMaterial({
    map: makeGrassTuftTexture(), alphaTest: 0.40, transparent: false,
    side: THREE.DoubleSide, depthWrite: true
  });
  m.onBeforeCompile = (sh)=>{
    sh.uniforms.uTime = LEAF_U;
    sh.uniforms.uPush0 = GRASS_PUSH.c0; sh.uniforms.uPushR0 = GRASS_PUSH.r0; sh.uniforms.uPushS0 = GRASS_PUSH.s0;
    sh.uniforms.uPush1 = GRASS_PUSH.c1; sh.uniforms.uPushR1 = GRASS_PUSH.r1; sh.uniforms.uPushS1 = GRASS_PUSH.s1;
    sh.vertexShader = `
      uniform float uTime;
      uniform vec2 uPush0; uniform float uPushR0; uniform float uPushS0;
      uniform vec2 uPush1; uniform float uPushR1; uniform float uPushS1;
      ${WIND_GLSL}
      varying float vGN;
    ` + sh.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
       #ifdef USE_INSTANCING
         vec3 _tph = instanceMatrix[3].xyz;
         vec3 _isc = vec3(length(instanceMatrix[0].xyz), length(instanceMatrix[1].xyz), length(instanceMatrix[2].xyz));
       #else
         vec3 _tph = vec3(0.0); vec3 _isc = vec3(1.0);
       #endif
       // near field: a card within a couple of metres of the lens is a flat triangle pasted
       // on the camera. Collapse it and let the ground texture carry the first two metres.
       {
         vec4 _mv = modelViewMatrix * vec4(_tph, 1.0);
         float _cd = length(_mv.xyz);
         transformed *= smoothstep(0.35, 1.55, _cd);
       }
       float _tip = clamp(transformed.y + 0.5, 0.0, 1.0);
       _tip *= _tip;                                   // tips move, roots stay planted
       // two octaves of the wind lattice, sampled in world space so a gust
       // travels across the field instead of every card shivering on its own
       float _n1 = windNoise(_tph.xz, uTime * 1.10);
       float _n2 = windNoise(_tph.xz + vec2(13.7, -9.1), uTime * 1.02);
       float _amp = _isc.y * (0.13 + (_n1 * 0.72 + _n2 * 0.42) * 0.48);
       float _flut = sin(uTime * 3.4 + _tph.x * 1.9 + _tph.z * 1.4) * _isc.y * 0.030;
       transformed.x += (0.82 * _amp + _flut) * _tip / max(_isc.x, 1e-3);
       transformed.z += (0.57 * _amp + _flut * 0.6) * _tip / max(_isc.z, 1e-3);
       // push field
       vec2 _pm = vec2(0.0); float _flat = 0.0;
       if(uPushR0 > 1e-3){
         vec2 _d0 = _tph.xz - uPush0;
         float _f0 = 1.0 - smoothstep(0.0, uPushR0, length(_d0)); _f0 *= _f0;
         _pm += normalize(_d0 + vec2(1e-4, 0.0)) * (uPushS0 * _f0);
         _flat = max(_flat, _f0);
       }
       if(uPushR1 > 1e-3){
         vec2 _d1 = _tph.xz - uPush1;
         float _f1 = 1.0 - smoothstep(0.0, uPushR1, length(_d1)); _f1 *= _f1;
         _pm += normalize(_d1 + vec2(1e-4, 0.0)) * (uPushS1 * _f1);
         _flat = max(_flat, _f1);
       }
       transformed.x += _pm.x * _tip / max(_isc.x, 1e-3);
       transformed.z += _pm.y * _tip / max(_isc.z, 1e-3);
       transformed.y *= 1.0 - _flat * 0.30 * _tip;
       // 0 at the root, 1 at the tip: how far this vertex has left the ground
       vGN = clamp(transformed.y + 0.5, 0.0, 1.0);`);
    // a tuft is dark where the light cannot reach and bright at the tip, and its top
    // edge has to thin out instead of ending on a hard rectangular cutout
    sh.fragmentShader = 'varying float vGN;\n' + sh.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
      {
        float _h = clamp(vUv.y, 0.0, 1.0);
        // the mass read near black: a card standing in a random direction has no useful
        // geometric normal, so half the field faces away from the sun. The base is lifted
        // (0.40 -> 0.56) and the tip ramp kept, so a tuft is still dark at the root.
        diffuseColor.rgb *= mix(0.56, 0.92, smoothstep(0.0, 0.88, _h));
        diffuseColor.a *= 1.0 - 0.58 * smoothstep(0.78, 1.0, _h);
      }`).replace('#include <normal_fragment_begin>', `#include <normal_fragment_begin>
      {
        // UP-FACING NORMALS: blend the card's own normal toward straight up, weighted by
        // height. The root keeps its orientation so the tuft stays planted in the ground;
        // the tip leans skyward and catches the sky, which is how a field of blades
        // actually reads at a distance.
        vec3 _upV = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
        float _k = mix(0.45, 0.92, vGN);
        normal = normalize(mix(normal, _upV, _k));
        geometryNormal = normal;
      }`);
  };
  return m;
})();

function buildTuftMesh(list){
  if(!list || !list.length) return null;
  const m = new THREE.InstancedMesh(G_CARD, GRASS_CARD_MAT, list.length);
  const col = new THREE.Color();
  for(let i=0;i<list.length;i++){
    const b = list[i];
    _m4.compose(_tr.set(b.x,b.y,b.z), _q.setFromEuler(_eu.set(0,b.rot,0)), _sc.set(b.w, b.h, 1));
    m.setMatrixAt(i,_m4);
    col.set(b.tint);
    m.setColorAt(i,col);
  }
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  m.castShadow = false; m.receiveShadow = false; m.frustumCulled = false;
  return m;
}

function buildBladeMesh(list){
  if(!list || !list.length) return null;
  const m = new THREE.InstancedMesh(G_BLADE, GRASS_MAT, list.length);
  const col = new THREE.Color();
  for(let i=0;i<list.length;i++){
    const b = list[i];
    _m4.compose(_tr.set(b.x,b.y,b.z), _q.setFromEuler(_eu.set(0,b.rot,0)), _sc.set(b.sx,b.sy,b.sz));
    m.setMatrixAt(i,_m4);
    col.set(b.tint);
    m.setColorAt(i,col);
  }
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  m.castShadow = false; m.receiveShadow = false; m.frustumCulled = false;
  return m;
}

const LEAF_MAT_BROAD = makeLeafMaterial(LEAF_TEX_BROAD, true);   // 4-cell atlas
const LEAF_MAT_PINE  = makeLeafMaterial(LEAF_TEX_PINE, false);  // one card, own uv
const G_CARD = new THREE.PlaneGeometry(1, 1);
const G_ROOT = new THREE.ConeGeometry(1, 1, 4, 1, false);
const G_LIMB = new THREE.CylinderGeometry(0.04, 1.0, 1, 9, 1, true);  // tapers to a point

// one leaf card: position, euler, size, tint
function pushCard(list, x,y,z, rx,ry,rz, sx,sy, tint){
  list.push({x,y,z, rx,ry,rz, sx,sy, tint});
}


// a limb whose base sits on the trunk axis and runs up and out along its own length,
// so it never pokes out the far side of the trunk and reads as a stick lying across it
function pushLimb(parts, x, y, z, a, tilt, len, rad, color, jitter){
  const st = Math.sin(tilt), ct = Math.cos(tilt);
  pushPartQ(parts, G_LIMB, x + Math.sin(a)*st*len*0.5, y + ct*len*0.5, z + Math.cos(a)*st*len*0.5,
            a, tilt, rad, len, rad, color, jitter);
}

// ---------- species ----------
// every builder takes (parts, cards, x, y, z, sca, rotY, detail, rnd) and returns the collider radius

function buildPine(parts, cards, x, y, z, sca, rotY, detail, rnd){
  const H = (7.0 + rnd()*3.0) * sca;              // tall and narrow
  const r0 = 0.30*sca, r1 = 0.07*sca;
  const bark = new THREE.Color(0x6a452c).multiplyScalar(0.86 + rnd()*0.28).getHex();  // pine: dark red-brown
  const lean = (rnd()-0.5)*0.06;
  const segs = detail ? 3 : 1;
  let bx = x, by = y, bz = z;
  for(let s=0;s<segs;s++){
    const f = s/segs, segH = H/segs;
    const rr = r0*(1-f*0.65);
    pushPart(parts, G_TRUNK, bx, by+segH*0.5, bz, lean*(s+1), rotY, lean*0.5*(s+1),
             rr, segH*1.02, rr, bark, 0.16);
    bx += Math.sin(rotY)*lean*segH*0.5; bz += Math.cos(rotY)*lean*segH*0.5;
    by += segH*0.99;
  }
  // a few short stubs: tapered to a point, angled up and out, never long enough to
  // read as a stick across the sky
  const nb = detail ? 5 : 2;
  for(let i=0;i<nb;i++){
    const a = rotY + i*1.9 + rnd()*0.7;
    const hh = H*(0.26 + 0.15*i);
    pushLimb(parts, x, y+hh, z, a, 1.02 + rnd()*0.16, (0.45 + rnd()*0.30)*sca, 0.070*sca, 0x413327, 0.15);
  }
  // foliage: drooping tiers of needle cards
  // seven tiers of many small cards instead of six of ten big ones: a one-metre needle card
  // is a green sheet at arm's length, and the tiers start lower so the bare pole is not the
  // first thing he sees when he walks up to a pine
  const tiers = detail ? 7 : 3;
  const tint = 0x22421f;
  const tv = 0.84 + rnd()*0.32;                    // this tree's own green
  for(let t=0;t<tiers;t++){
    const f = t/(tiers-1 || 1);
    const ty = y + H*(0.16 + 0.78*f);
    const rad = (1.95 - 1.50*f)*sca;
    const n = detail ? (t < 2 ? 24 : 20) : 6;
    for(let i=0;i<n;i++){
      const a = rotY + i*(Math.PI*2/n) + rnd()*0.5 + t*0.6;
      const cx = x + Math.cos(a)*rad*(0.55+rnd()*0.5);
      const cz = z + Math.sin(a)*rad*(0.55+rnd()*0.5);
      const cy = ty + (rnd()-0.5)*0.28*sca;
      const s = (0.52 - 0.22*f)*sca*(0.80+rnd()*0.45);
      const hf = Math.min(1, Math.max(0, (cy-y)/H));
      const out = Math.min(1, Math.hypot(cx-x, cz-z)/(1.9*sca));
      pushCard(cards.pine, cx, cy, cz,
               0.35 + rnd()*0.55, -a + Math.PI*0.5, (rnd()-0.5)*0.5,
               s*1.15, s*0.62,
               leafColor(tint, tv, hf, out, rnd));
    }
  }
  for(let i=0;i<3;i++){
    pushCard(cards.pine, x + (rnd()-0.5)*0.22*sca, y+H*(0.99+0.02*i), z + (rnd()-0.5)*0.22*sca,
             0.1, rotY + i, 0, 0.40*sca, 0.38*sca, leafColor(tint, tv, 1.0, 1.0, rnd));
  }
  return 0.42*sca;
}

function buildOak(parts, cards, x, y, z, sca, rotY, detail, rnd){
  const H = (4.2 + rnd()*1.8) * sca;
  const r0 = 0.34*sca;
  const bark = new THREE.Color(0x6e6450).multiplyScalar(0.86 + rnd()*0.28).getHex();  // oak: grey-brown
  const lean = (rnd()-0.5)*0.07;
  // A tree at arm's length is a trunk that FORKS. The old build ran one unbroken column to the
  // crown and pinned the cards straight to it, which is why it read as a pole with green sheets.
  const forkH = H*(detail ? 0.42 : 0.62);
  const segs = detail ? 2 : 1;
  for(let sgi=0; sgi<segs; sgi++){
    const segH = forkH/segs, rr = r0*(1 - sgi*0.24);
    pushPart(parts, G_TRUNK, x, y+segH*0.5 + sgi*segH, z, lean*(sgi+1), rotY, lean*0.4*(sgi+1),
             rr, segH*1.02, rr, bark, 0.16);
  }
  // two or three limbs out of the fork, each carrying its own share of the canopy
  const limbs = [];
  const nb = detail ? 3 : 2;
  for(let i=0;i<nb;i++){
    const a = rotY + i*(Math.PI*2/nb) + rnd()*0.55;
    const tilt = 0.46 + rnd()*0.26;                 // radians from vertical
    const len = (1.7 + rnd()*1.1)*sca;
    pushLimb(parts, x, y+forkH*0.94, z, a, tilt, len, 0.115*sca, 0x4a3a26, 0.15);
    limbs.push({ x: x + Math.sin(a)*Math.sin(tilt)*len,
                 y: y+forkH*0.94 + Math.cos(tilt)*len,
                 z: z + Math.cos(a)*Math.sin(tilt)*len,
                 a: a, len: len });
  }
  // canopy: many small cards around the limb tips. Ten small cards read as foliage; one big
  // one reads as a painted board, and a card is one instance either way.
  const tint = 0x24401c;
  const tv = 0.84 + rnd()*0.32;
  // foliage ALONG the limbs, not only at their tips. The trunk showing through the bottom of the
  // crown is what makes the tree read as a pole with leaves on top; a real oak carries leaves down
  // its branches. Two clumps per limb, at 45% and 75% of its length, close to the wood.
  for(const L of limbs){
    for(const f of [0.45, 0.75]){
      const bx = x + (L.x-x)*f, by2 = y + forkH*0.94 + (L.y - (y+forkH*0.94))*f, bz = z + (L.z-z)*f;
      for(let k=0;k<5;k++){
        const px = bx + (rnd()-0.5)*0.46*sca;
        const py = by2 + (rnd()-0.5)*0.40*sca;
        const pz = bz + (rnd()-0.5)*0.46*sca;
        const s = (0.30 + rnd()*0.20)*sca;
        const hf = Math.min(1, Math.max(0, (py-y)/H));
        const out = Math.min(1, Math.hypot(px-x, pz-z)/(2.0*sca));
        pushCard(cards.broad, px, py, pz,
                 (rnd()-0.5)*1.4, rnd()*6.28, (rnd()-0.5)*1.2,
                 s, s*0.92, leafColor(tint, tv, hf, out, rnd));
      }
    }
  }
  // clumps: a canopy is a mass of leaves, not a scatter of single cards. Each clump is a
  // centre on a squashed shell around the crown with eight overlapping cards inside it, so
  // the silhouette is solid where the foliage is and open between clumps.
  const cyC = y + H*0.46, Rx = 2.15*sca, Ry = 1.55*sca;
  const ncl = detail ? 18 : 4;
  for(let ci=0; ci<ncl; ci++){
    let bx, by2, bz;
    if(ci < ncl*0.34){
      // low clumps, by construction: whatever the shell maths does, the trunk is not bare
      const a2 = rnd()*6.283, rr2 = (0.35 + rnd()*0.85)*sca;
      bx = x + Math.cos(a2)*rr2;
      by2 = y + H*(0.24 + rnd()*0.20);
      bz = z + Math.sin(a2)*rr2;
    } else if(ci < ncl*0.7 && limbs.length){
      const L = limbs[ci % limbs.length];
      bx = L.x + (rnd()-0.5)*0.9*sca;
      by2 = L.y + (rnd()-0.3)*1.0*sca;
      bz = L.z + (rnd()-0.5)*0.9*sca;
    } else {
      const th = rnd()*6.283, ph = Math.acos(1 - 2*rnd());
      const rr = Math.pow(rnd(), 0.45);
      bx = x + Math.sin(ph)*Math.cos(th)*Rx*rr;
      by2 = cyC + Math.cos(ph)*Ry*rr*0.85;
      bz = z + Math.sin(ph)*Math.sin(th)*Rx*rr;
    }
    const nIn = detail ? 9 : 5;
    for(let k=0;k<nIn;k++){
      const px = bx + (rnd()-0.5)*0.62*sca;
      const py = by2 + (rnd()-0.5)*0.52*sca;
      const pz = bz + (rnd()-0.5)*0.62*sca;
      const s = (0.38 + rnd()*0.26)*sca;
      const hf = Math.min(1, Math.max(0, (py-y)/H));
      const out = Math.min(1, Math.hypot(px-x, pz-z)/(2.4*sca));
      // negative X scale marks this card as inside the crown, so the shader gives it the solid
      // atlas cell; the outer shell keeps the frayed cells that make the silhouette read as leaves
      const inner = Math.hypot(px-x, pz-z) < Rx*0.66;
      pushCard(cards.broad, px, py, pz,
               (rnd()-0.5)*1.4, rnd()*6.28, (rnd()-0.5)*1.2,
               inner ? -s : s, s*0.92, leafColor(tint, tv, hf, out, rnd));
    }
  }
  return 0.46*sca;
}

function buildBirch(parts, cards, x, y, z, sca, rotY, detail, rnd){
  const H = (6.0 + rnd()*2.4) * sca;
  const r0 = 0.23*sca;                             // slender, but not a pole
  const birchBark = new THREE.Color(0xe8e6de).multiplyScalar(0.92 + rnd()*0.14).getHex();
  const lean = (rnd()-0.5)*0.09;
  const segs = detail ? 3 : 1;
  let by = y;
  for(let s=0;s<segs;s++){
    const f0 = s/segs, segH = H/segs;
    const rr = r0*(1 - f0*0.50);                   // tapers the whole way up, segment to segment
    pushPart(parts, G_TRUNK, x, by+segH*0.5, z, lean*(s+1), rotY, lean*0.6*(s+1),
             rr, segH*1.02, rr, birchBark, 0.10);
    if(detail && s < 2){                            // dark bands, the birch tell
      pushPart(parts, G_TRUNK, x, by+segH*0.30, z, lean*(s+1), rotY, lean*0.6*(s+1),
               rr*1.04, segH*0.05, rr*1.04, 0x4a463e, 0.05);
      pushPart(parts, G_TRUNK, x, by+segH*0.72, z, lean*(s+1), rotY, lean*0.6*(s+1),
               rr*1.03, segH*0.03, rr*1.03, 0x565048, 0.05);
    }
    by += segH*0.99;
  }
  // limbs low enough to run into the crown, so the leaves hang on something
  const nb = detail ? 4 : 2;
  for(let i=0;i<nb;i++){
    const a = rotY + i*1.7 + rnd()*0.6;
    pushLimb(parts, x, y+H*(0.34 + 0.11*i), z, a, 0.72 + rnd()*0.22,
             (0.80+rnd()*0.45)*sca, 0.078*sca, 0x8d8578, 0.12);
  }
  // crown: from about half height to the tip, plus a column of cards hugging the
  // trunk so no bare white pole shows between the leaves
  const tint = 0x35501f;
  const tv = 0.84 + rnd()*0.32;
  // many small cards, crown starting lower: a metre-wide card at arm's length is a green
  // sheet, and a crown that starts at half height leaves a bare pole at eye level
  const ncl = detail ? 16 : 4;
  for(let ci=0; ci<ncl; ci++){
    const f = ci/ncl;
    const a = rotY + ci*2.399 + rnd()*0.6;
    const rr = (0.35 + Math.pow(rnd(),0.6)*1.75)*sca;
    const cy = (ci < ncl*0.34) ? y + H*(0.20 + rnd()*0.18)
                               : y + H*(0.30 + f*0.62) + (rnd()-0.5)*0.3*sca;
    const bx = x + Math.cos(a)*rr, bz = z + Math.sin(a)*rr;
    const nIn = detail ? 7 : 5;
    for(let k=0;k<nIn;k++){
      const px = bx + (rnd()-0.5)*0.58*sca;
      const py = cy + (rnd()-0.5)*0.55*sca;
      const pz = bz + (rnd()-0.5)*0.58*sca;
      const s = (0.36 + rnd()*0.24)*sca;
      const hf = Math.min(1, Math.max(0, (py-y)/H));
      const out = Math.min(1, Math.hypot(px-x, pz-z)/(2.0*sca));
      const inner = Math.hypot(px-x, pz-z) < 0.85*sca;
      pushCard(cards.broad, px, py, pz,
               (rnd()-0.5)*1.2, rnd()*6.28, (rnd()-0.5)*1.0,
               inner ? -s : s, s*0.9, leafColor(tint, tv, hf, out, rnd));
    }
  }
  {
    const ncol = detail ? 8 : 3;
    for(let i=0;i<ncol;i++){
      const cy = y + H*(0.32 + i*0.075), a = rotY + i*1.7;
      pushCard(cards.broad, x+Math.cos(a)*0.13*sca, cy, z+Math.sin(a)*0.13*sca,
               (rnd()-0.5)*0.5, rnd()*6.28, (rnd()-0.5)*0.5,
               0.34*sca, 0.32*sca,
               leafColor(tint, tv, Math.min(1,(cy-y)/H), 0.0, rnd));
    }
    for(let i=0;i<3;i++){
      pushCard(cards.broad, x + (rnd()-0.5)*0.2*sca, y+H*(0.99+0.015*i), z + (rnd()-0.5)*0.2*sca,
               0.1, rotY+i, 0, 0.40*sca, 0.38*sca, leafColor(tint, tv, 1.0, 1.0, rnd));
    }
  }
  return 0.30*sca;
}

// ---------- young trees and undergrowth ----------
// a sapling is the real generator at small scale: a thin tapered stem with a few
// tiers of the same needle cards (young pine) or a small crown (young oak). Nothing
// in the wood is a bare green cone.
function buildSapling(parts, cards, x, y, z, sca, rotY, rnd, kind){
  const pine = kind === 'pine';
  const H = (pine ? (2.6 + rnd()*1.1) : (2.0 + rnd()*0.8)) * sca;
  const r0 = (pine ? 0.085 : 0.105) * sca;
  const bark = pine ? 0x4a3a2a : 0x4d3a27;
  const lean = (rnd()-0.5)*0.10;
  const segs = 2;
  let by = y;
  for(let s=0;s<segs;s++){
    const segH = H/segs, rr = r0*(1 - (s/segs)*0.45);
    pushPart(parts, G_TRUNK, x, by+segH*0.5, z, lean*(s+1), rotY, lean*0.5*(s+1),
             rr, segH*1.02, rr, bark, 0.16);
    by += segH*0.99;
  }
  if(pine){
    const tint = 0x22421f;
    const tv = 0.86 + rnd()*0.28;
    for(let t=0;t<4;t++){
      const f = t/3;
      const ty = y + H*(0.24 + 0.68*f);
      const rad = (0.78 - 0.55*f)*sca;
      const n = t===0 ? 6 : 5;
      for(let i=0;i<n;i++){
        const a = rotY + i*(Math.PI*2/n) + rnd()*0.5 + t*0.7;
        const s2 = (0.52 - 0.16*f)*sca*(0.85+rnd()*0.30);
        pushCard(cards.pine, x+Math.cos(a)*rad*(0.6+rnd()*0.5), ty+(rnd()-0.5)*0.10*sca,
                 z+Math.sin(a)*rad*(0.6+rnd()*0.5),
                 0.35 + rnd()*0.5, -a + Math.PI*0.5, (rnd()-0.5)*0.5,
                 s2*1.10, s2*0.62,
                 leafColor(tint, tv, Math.min(1,0.24+0.68*f), 1.0, rnd));
      }
    }
    pushCard(cards.pine, x, y+H*1.0, z, 0.1, rotY, 0, 0.42*sca, 0.38*sca,
             leafColor(tint, tv, 1.0, 1.0, rnd));
  } else {
    const tint = 0x24401c;
    const tv = 0.86 + rnd()*0.28;
    for(let i=0;i<3;i++){
      const a = rotY + i*2.1 + rnd()*0.6;
      pushLimb(parts, x, y+H*(0.70+0.09*i), z, a, 0.80 + rnd()*0.25,
               0.46*sca, 0.045*sca, 0x40301f, 0.15);
    }
    // the crown has to sit ON the stem, not hover over it
    const cy0 = y + H - 0.06*sca;
    for(let i=0;i<11;i++){
      const a = rotY + i*2.399 + rnd()*0.6;
      const rr = (i===0 ? 0 : (0.18 + rnd()*0.50))*sca;
      const s2 = (i===0 ? 0.62 : 0.40+rnd()*0.26)*sca;
      pushCard(cards.broad, x+Math.cos(a)*rr, cy0 + (rnd()-0.55)*0.62*sca, z+Math.sin(a)*rr,
               (rnd()-0.5)*1.1, rnd()*6.28, (rnd()-0.5)*0.9,
               s2, s2*0.92,
               leafColor(tint, tv, 1.0, Math.min(1, rr/(0.6*sca)), rnd));
    }
  }
  return 0.10*sca;
}

// a bush: a few short woody stems carrying a cluster of the same leaf cards.
// Undergrowth has to have a ragged edge to break a silhouette - a solid shape reads
// as a cone and gives the wood away.
function buildBush(parts, cards, x, y, z, sca, rotY, rnd){
  for(let i=0;i<3;i++){
    const a = rotY + i*2.1 + rnd()*0.7, tilt = 0.22 + rnd()*0.30;
    pushLimb(parts, x, y, z, a, tilt, (0.55+rnd()*0.40)*sca, 0.035*sca, 0x3f3a26, 0.16);
  }
  const tint = 0x38622c;
  const tv = 0.86 + rnd()*0.28;
  for(let i=0;i<10;i++){
    const a = rotY + i*2.399 + rnd()*0.8;
    const rr = Math.sqrt(rnd())*(0.30+rnd()*0.34)*sca;
    const s2 = (0.34+rnd()*0.30)*sca;
    const cy = y + (0.42 + rnd()*0.60)*sca;
    pushCard(cards.broad, x+Math.cos(a)*rr, cy, z+Math.sin(a)*rr,
             (rnd()-0.5)*1.2, rnd()*6.28, (rnd()-0.5)*1.1,
             s2, s2*0.92,
             leafColor(tint, tv, 0.35 + 0.65*Math.min(1,(cy-y)/(1.1*sca)), Math.min(1, rr/(0.5*sca)), rnd));
  }
  return 0.30*sca;
}

function buildDead(parts, cards, x, y, z, sca, rotY, detail, rnd){
  const H = (4.2 + rnd()*2.4) * sca;
  const r0 = 0.34*sca;                             // thick enough to read as a tree, not a pole
  const bark = new THREE.Color(0xb0a99c).multiplyScalar(0.88 + rnd()*0.22).getHex();  // dead: pale grey
  const lean = (rnd()-0.5)*0.16;
  const segs = detail ? 3 : 1;
  let bx = x, by = y, bz = z;
  for(let s=0;s<segs;s++){
    const f = s/segs, segH = H/segs;
    const rr = r0*(1 - f*0.55);                    // real taper down the length
    pushPart(parts, G_TRUNK, bx, by+segH*0.5, bz, lean*0.6, rotY, lean*0.5,
             rr, segH*1.02, rr, bark, 0.14);
    bx += Math.sin(rotY)*lean*segH*0.35; bz += Math.cos(rotY)*lean*segH*0.35;
    by += segH*0.99;
  }
  // broken top: a ragged collar and splinters of different heights, never a clean cut
  const topR = r0*0.45;
  pushPart(parts, G_TRUNK, bx, by+0.09*sca, bz, 0, rotY, 0,
           topR*1.10, 0.18*sca, topR*1.10, 0x6a6152, 0.12);
  const nsp = detail ? 4 : 2;
  for(let i=0;i<nsp;i++){
    const a = rotY + i*1.9 + rnd()*0.9;
    pushLimb(parts, bx, by+0.14*sca, bz, a, 0.10 + rnd()*0.26,
             (0.28 + rnd()*0.50)*sca, topR*(0.42+rnd()*0.30), 0x6a6152, 0.10);
  }
  // a couple of short thick limbs, angled up and out
  const nb = detail ? 2 : 1;
  for(let i=0;i<nb;i++){
    const a = rotY + i*2.5 + rnd()*1.1;
    pushLimb(parts, bx, y+H*(0.52 + 0.20*i), bz, a, 0.95 + rnd()*0.22,
             (0.55+rnd()*0.30)*sca, 0.100*sca, 0x4c463a, 0.16);
  }
  return 0.42*sca;
}

function buildStump(parts, cards, x, y, z, sca, rotY, detail, rnd){
  const H = (0.55 + rnd()*0.45)*sca;
  pushPart(parts, G_TRUNK, x, y+H*0.5, z, 0, rotY, 0, 0.34*sca, H, 0.30*sca, 0x6b5238, 0.16);
  pushPart(parts, G_TRUNK, x, y+H+0.02, z, 0, rotY, 0, 0.30*sca, 0.06, 0.30*sca, 0x8a7355, 0.10);
  // stump root flares removed: under the grass they never showed except as a dark
  // flat cap lying on the ground, which read as a black slab in the frame
  return 0.36*sca;
}

function buildLog(parts, cards, x, y, z, sca, rotY, detail, rnd){
  const L = (2.6 + rnd()*2.2)*sca, R = 0.26*sca;
  pushPart(parts, G_LOG, x, y+R*0.85, z, Math.PI*0.5, rotY, 0,
           R, L, R, 0x6a5238, 0.18);
  if(detail){
    const nb = 1 + Math.floor(rnd()*2);
    for(let i=0;i<nb;i++){
      const a = rotY + (rnd()-0.5)*1.6, off = (rnd()-0.5)*L*0.5;
      pushPart(parts, G_BRANCH, x+Math.cos(a)*off, y+R*1.4, z+Math.sin(a)*off,
               0.7, -a, 0, 0.06*sca, 0.7*sca, 0.06*sca, 0x63503a, 0.14);
    }
  }
  return Math.max(R*1.2, L*0.28);
}


// ---------- far LOD: one crossed card per tree ----------
// Past BILL_R a tree is two quads instead of a trunk plus leaf cards. The silhouette
// is drawn once at boot; per-tree colour comes from the instance colour, so a whole
// chunk of far trees is one draw call per species group.
function makeTreeBillTexture(kind){
  const bare = kind === 'bare';
  const W = 64, H = 128, cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const c = cv.getContext('2d');
  c.clearRect(0,0,W,H);
  const rnd = mulberry32(bare ? 517 : kind === 'conifer' ? 311 : 449);
  // the texture carries its own light: dark at the base of the crown, pale at the
  // top, blotchy in between. Painted white it would be one flat colour once the
  // instance tint multiplies it, which is exactly what made the far ring look
  // like painted cardboard.
  const shade = (t, extra)=>{
    const v = Math.max(0.28, Math.min(1, (0.52 + 0.52*t) * (0.88 + rnd()*0.24) * (extra||1)));
    const n = Math.round(v*255);
    return 'rgb(' + n + ',' + n + ',' + n + ')';
  };
  // trunk: narrow at the top, flared at the base, kept clear of the canvas edge
  const tw = bare ? 4.5 : 5.0;
  c.fillStyle = bare ? 'rgb(74,66,54)' : shade(0.10, 0.9);
  c.beginPath();
  c.moveTo(32-tw*0.6, H-1); c.lineTo(32-tw*1.7, H-4);
  c.lineTo(32-tw*0.9, 2); c.lineTo(32+tw*0.9, 2);
  c.lineTo(32+tw*1.7, H-4); c.lineTo(32+tw*0.6, H-1);
  c.fill();
  const blob = (x,y,r,t)=>{
    c.fillStyle = shade(t);
    c.beginPath(); c.ellipse(x, y, r, r*0.82, rnd()*3, 0, Math.PI*2); c.fill();
  };
  if(bare){
    c.strokeStyle = 'rgb(74,66,54)'; c.lineWidth = 3; c.lineCap = 'round';
    for(let i=0;i<4;i++){
      const y = H*(0.20 + i*0.17), s2 = i%2 ? 1 : -1;
      c.beginPath(); c.moveTo(32,y); c.lineTo(32+s2*(8+rnd()*8), y-11-rnd()*8); c.stroke();
    }
  } else if(kind === 'conifer'){
    // a spruce: widest just above the trunk line, tapering to a point, ragged the
    // whole way so the edge is never a straight slope
    for(let i=0;i<230;i++){
      const t = Math.pow(rnd(), 0.70);
      const y = 5 + t*(H*0.76);
      const half = (24 * (1 - 0.93*t) + 2) * (0.66 + rnd()*0.50);
      blob(32 + (rnd()-0.5)*2*half, y, 2.2 + rnd()*3.4, 1 - t*0.9);
    }
  } else {
    // a broadleaf crown: rounded, sitting on the top third of the trunk, with two
    // limbs drawn out into it and a ragged, blotchy edge
    c.strokeStyle = shade(0.16, 0.85); c.lineWidth = 3.5; c.lineCap = 'round';
    for(const s2 of [-1,1]){
      c.beginPath(); c.moveTo(32, H*0.64);
      c.lineTo(32 + s2*(12+rnd()*8), H*0.44 - rnd()*10); c.stroke();
    }
    for(let i=0;i<300;i++){
      const a = rnd()*Math.PI*2, rr = Math.pow(rnd(), 0.42);
      const y = H*0.33 + Math.sin(a)*rr*(H*0.31);
      const half = Math.sqrt(Math.max(0, 1 - rr*rr)) * 26;
      const t = 1 - (y/H);
      blob(32 + Math.cos(a)*rr*half, y, 2.2 + rnd()*3.6, 1 - t*0.9);
    }
  }
  return foliageTexture(cv);
}

// two crossed quads, 1 x 1, standing on the origin
const G_BILL = (()=>{
  const g = new THREE.BufferGeometry();
  const pos = [
    -0.5,0,0,  0.5,0,0,  0.5,1,0,  -0.5,1,0,
     0,0,-0.5, 0,0,0.5,  0,1,0.5,   0,1,-0.5
  ];
  const uv = [0,0, 1,0, 1,1, 0,1,  0,0, 1,0, 1,1, 0,1];
  const nrm = [0,0,1, 0,0,1, 0,0,1, 0,0,1,  1,0,0, 1,0,0, 1,0,0, 1,0,0];
  const idx = [0,1,2, 0,2,3, 4,5,6, 4,6,7];
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv,2));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm,3));
  g.setIndex(idx);
  return g;
})();
function makeBillMaterial(kind){
  const m = new THREE.MeshLambertMaterial({
    map: makeTreeBillTexture(kind), alphaTest: 0.42, transparent: false,
    side: THREE.DoubleSide, depthWrite: true
  });
  // a billboard is only meant to stand in for a tree at range. Up close it is one huge
  // flat card, which is the polygon that kept hanging in the top of the frame.
  m.onBeforeCompile = (sh)=>{
    sh.vertexShader = sh.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
      #ifdef USE_INSTANCING
        vec3 _bC = (modelMatrix * instanceMatrix * vec4(0.0,0.0,0.0,1.0)).xyz;
        if(distance(_bC, cameraPosition) < 13.0){ transformed = vec3(0.0); }
      #endif`);
  };
  return addBacklight(m, 0.16, 3.0);
}
const BILL_MAT = makeBillMaterial('conifer');
const BILL_MAT_BROAD = makeBillMaterial('broad');
const BILL_MAT_DEAD = makeBillMaterial('bare');

// height, width, tint and collider radius for a tree drawn as a billboard.
// Derived from the same sca the full builder uses, so the swap keeps the tree's size.
function billSize(kind, sca, rnd){
  if(kind === 'dead')  return {h:(4.6+rnd()*1.8)*sca, w:2.1*sca, tint:0x4e4a40, r:0.42*sca};
  if(kind === 'pine')  return {h:(8.6+rnd()*1.6)*sca, w:4.6*sca, tint:0x2f4a24, r:0.30*sca};
  if(kind === 'birch') return {h:(7.0+rnd()*1.6)*sca, w:4.2*sca, tint:0x4a6b2e, r:0.26*sca};
  return {h:(5.0+rnd()*1.2)*sca, w:5.6*sca, tint:0x3b5a2a, r:0.34*sca};
}

function buildBillMesh(list, mat){
  if(!list || !list.length) return null;
  const m = new THREE.InstancedMesh(G_BILL, mat, list.length);
  const col = new THREE.Color();
  for(let i=0;i<list.length;i++){
    const b = list[i];
    _m4.compose(_tr.set(b.x, b.y, b.z), _q.setFromEuler(_eu.set(0, b.rot, 0)), _sc.set(b.w, b.h, b.w));
    m.setMatrixAt(i, _m4);
    col.set(b.tint);
    m.setColorAt(i, col);
  }
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  m.castShadow = true;          // canopies throw real shadow on the ground
  m.receiveShadow = true;
  m.frustumCulled = false;
  return m;
}

// a per-tree random stream, derived from the tree's own position: a tree's shape and
// the chunk's placement sequence then never depend on how much detail the tree is
// drawn at, so switching LOD cannot move a tree
function treeRng(x, z, salt){
  return mulberry32(((Math.round(x*97) * 73856093) ^ (Math.round(z*97) * 19349663) ^ ((salt||0)*2654435761)) >>> 0);
}

// ---------- blocky trees ----------
// A smooth pine filling three quarters of the frame is what stops a voxel world reading as
// voxel, so when VOXEL is on every tree is built from cubes: a square trunk of blocks and a
// crown of leaf blocks on a lattice. Flat colour per block, no cards, no billboards up close.
const G_CUBE = new THREE.BoxGeometry(1, 1, 1);
const VOX_BLK = 1.35;                                  // leaf block edge, metres, before tree scale

function voxCube(parts, x, y, z, s, color, jitter, rotY){
  pushPart(parts, G_CUBE, x, y, z, 0, rotY || 0, 0, s, s, s, color, jitter === undefined ? 0.15 : jitter);
}

function buildVoxTree(parts, cards, x, y, z, sca, rotY, detail, rnd, kind){
  const BLK = VOX_BLK*sca;
  // detail 2 = a cheap cube tree for the middle distance: a few big blocks, no cards. Every tree in
  // the world is blocks now, so there is no smooth or billboard path left to show debris.
  if(detail === 2){
    const Hc = (kind==='pine'||kind==='conifer') ? (7.5+rnd()*2.0)*sca : (5.0+rnd()*1.6)*sca;
    const bc = (kind==='pine'||kind==='conifer') ? 0x5c3a20 : (kind==='birch' ? 0x9a9682 : 0x584a34);
    const lc = (kind==='pine'||kind==='conifer') ? 0x2b5c22 : (kind==='birch' ? 0x447a24 : 0x3a6f20);
    voxCube(parts, x, y + Hc*0.30, z, BLK*1.1, bc, 0.14, rotY);
    voxCube(parts, x, y + Hc*0.80, z, BLK*0.9, bc, 0.14, rotY);
    voxCube(parts, x, y + Hc*0.95, z, BLK*1.5, lc, 0.18);
    voxCube(parts, x + BLK*0.8, y + Hc*0.80, z, BLK*1.1, lc, 0.18);
    voxCube(parts, x - BLK*0.8, y + Hc*0.84, z, BLK*1.1, lc, 0.18);
    voxCube(parts, x, y + Hc*0.80, z + BLK*0.8, BLK*1.1, lc, 0.18);
    voxCube(parts, x, y + Hc*0.80, z - BLK*0.8, BLK*1.1, lc, 0.18);
    return 0.42*sca;
  }
  const pine = (kind === 'pine' || kind === 'conifer');
  const dead = (kind === 'dead');
  const birch = (kind === 'birch');
  const H = (pine ? (7.6 + rnd()*2.4) : birch ? (6.6 + rnd()*1.4) : (4.6 + rnd()*1.8)) * sca;
  const barkCol = pine ? 0x5c3a20 : birch ? 0x9a9682 : 0x584a34;   // darker wood: pale bark read as white cubes   // birch was near-white and read as a white cube
  const leafCol = pine ? 0x2b5c22 : birch ? 0x447a24 : 0x3a6f20;   // vivid but not neon: the last pass was lime
  // trunk: a square column of blocks, one block wide, snapped to the block grid
  const trunkW = BLK*0.92;                              // one block wide, like a Minecraft trunk
  let yy = y, ti = 0;
  while(yy < y + H*(dead ? 0.9 : 0.62)){
    voxCube(parts, x, yy + BLK*0.5, z, Math.max(BLK*0.55, trunkW), barkCol, 0.14, rotY);
    yy += BLK; ti++;
    if(ti > 14) break;
  }
  if(dead){
    // a bare trunk with two stub limbs: still cubes, still grey wood
    for(let i=0;i<2;i++){
      const a = rotY + i*2.4 + rnd();
      const ly = y + H*(0.45 + 0.25*i);
      for(let k=1;k<=2;k++){
        voxCube(parts, x + Math.sin(a)*BLK*k*0.8, ly + BLK*0.25*k, z + Math.cos(a)*BLK*k*0.8,
                BLK*0.5, barkCol, 0.14, a);
      }
    }
    return 0.42*sca;
  }
  // crown: tiers of leaf blocks on a lattice, ragged at the edge
  const tiers = pine ? 4 : 2;
  const topF = pine ? 1.0 : 0.86;
  for(let t=0;t<tiers;t++){
    const f = t/(tiers-1);
    const ty = y + H*(pine ? (0.24 + 0.74*f) : (0.55 + 0.34*f));
    const rad = (pine ? (2.5 - 2.05*f) : (2.2 - 1.35*f))*sca;
    const n = Math.max(1, Math.round(rad/(BLK*1.15)));
    for(let i=-n;i<=n;i++) for(let j=-n;j<=n;j++){
      const px = x + i*BLK, pz = z + j*BLK;
      const d = Math.hypot(px - x, pz - z);
      if(d > rad) continue;
      if(d > rad - BLK*0.55 && rnd() < 0.45) continue;   // ragged edge, not a disc
      if(!pine && f > 0.8 && Math.abs(i) === n && Math.abs(j) === n) continue;
      const yy2 = ty + (rnd()-0.5)*0.10*sca;
      voxCube(parts, px, yy2, pz, BLK*0.94, leafCol, 0.20);
    }
  }
  // a cap block so the top is a block, not a hole
  if(!pine) voxCube(parts, x, y + H*(0.55 + 0.34*topF) + BLK*0.5, z, BLK*0.9, leafCol, 0.18);
  return (pine ? 0.34 : 0.44)*sca;
}

// kept as the one entry point the chunk builder calls
function addTree(parts, cards, x, y, z, sca, rotY, kind, detail, rnd){
  // only the near trees are cube-built: the far ones keep the cheap builder (and their billboards),
  // or a chunk spends a second building blocks nobody can resolve
  if(typeof VOXEL !== 'undefined' && VOXEL && detail && kind !== 'stump' && kind !== 'log')
    return buildVoxTree(parts, cards, x, y, z, sca, rotY, detail, rnd, kind);
  if(kind === 'pine' || kind === 'conifer') return buildPine(parts, cards, x, y, z, sca, rotY, detail, rnd);
  if(kind === 'birch') return buildBirch(parts, cards, x, y, z, sca, rotY, detail, rnd);
  if(kind === 'dead')  return buildDead(parts, cards, x, y, z, sca, rotY, detail, rnd);
  if(kind === 'stump') return buildStump(parts, cards, x, y, z, sca, rotY, detail, rnd);
  if(kind === 'log')   return buildLog(parts, cards, x, y, z, sca, rotY, detail, rnd);
  return buildOak(parts, cards, x, y, z, sca, rotY, detail, rnd);
}

// the two small-scale builders the chunk placement calls
function addSapling(parts, cards, x, y, z, sca, rotY, rnd, kind){
  return buildSapling(parts, cards, x, y, z, sca, rotY, rnd, kind);
}
function addBush(parts, cards, x, y, z, sca, rotY, rnd){
  return buildBush(parts, cards, x, y, z, sca, rotY, rnd);
}

// build the instanced card mesh for one chunk
function buildCardMesh(cards, mat){
  if(!cards || !cards.length) return null;
  const m = new THREE.InstancedMesh(G_CARD, mat, cards.length);
  const col = new THREE.Color();
  for(let i=0;i<cards.length;i++){
    const c = cards[i];
    _m4.compose(_tr.set(c.x,c.y,c.z),
      _q.setFromEuler(_eu.set(c.rx,c.ry,c.rz)),
      _sc.set(c.sx,c.sy,1));
    m.setMatrixAt(i, _m4);
    col.set(c.tint);
    m.setColorAt(i, col);
  }
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  m.castShadow = true;          // alpha-tested cards cast through the depth material
  m.receiveShadow = true;
  m.frustumCulled = false;      // the chunk itself is culled
  return m;
}


// ---------- tree imposters: photoreal atlas billboards ----------
// A tree past the near ring is two crossed quads showing one cell of a 3x3 atlas:
// eight yaw views at 45 degree steps, baked from a Poly Haven photoscan (CC0). The
// cell is chosen in the vertex shader from the camera-to-tree bearing, so one
// instanced draw call per species covers every view of every tree of that species.
//
// The atlases are 1536x1536 with 512px cells, and the tree inside a cell does not
// touch the cell edges, so the quad maps to the cell's CONTENT box, not the whole
// cell: without that every tree floats a fifth of its height above the ground.
const ATLASSRC = {}, ATLAS = {};
function registerAtlas(row){ ATLASSRC[row.key] = row; }

function buildAtlasTextures(){
  for(const k in ATLASSRC){
    const r = ATLASSRC[k];
    const t = new THREE.Texture();
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.generateMipmaps = true;
    t.anisotropy = 4;
    t.encoding = THREE.sRGBEncoding;
    // reuse the atlas the page loader already decoded, so it is fetched once
    const pre = (window.__IMG && window.__IMG[r.url]) || null;
    const im = pre || new Image();
    if(pre){ t.image = pre; t.needsUpdate = true; window.__atlasN = (window.__atlasN||0)+1; }
    else {
      im.onload = () => { t.image = im; t.needsUpdate = true; window.__atlasN = (window.__atlasN||0)+1; };
      im.onerror = () => { window.__atlasErr = k; };
      im.src = r.url;
    }
    ATLAS[k] = { tex: t, x0: r.x0, x1: r.x1, y0: r.y0, y1: r.y1, h: r.h || 8, key: k };
  }
}

// crossed quads, 1 x 1, standing on the origin, with a duplicate uv stream under our
// own attribute name so the patch never depends on three declaring `uv` for us
const G_IMP = (()=>{
  const g = new THREE.BufferGeometry();
  const pos = [ -0.5,0,0, 0.5,0,0, 0.5,1,0, -0.5,1,0,
                 0,0,-0.5, 0,0,0.5, 0,1,0.5, 0,1,-0.5 ];
  const uv  = [ 0,0, 1,0, 1,1, 0,1,  0,0, 1,0, 1,1, 0,1 ];
  const nrm = [ 0,0,1, 0,0,1, 0,0,1, 0,0,1,  1,0,0, 1,0,0, 1,0,0, 1,0,0 ];
  const idx = [0,1,2, 0,2,3, 4,5,6, 4,6,7];
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  g.setAttribute('uv',  new THREE.Float32BufferAttribute(uv,2));
  g.setAttribute('aUV', new THREE.Float32BufferAttribute(uv,2));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm,3));
  g.setIndex(idx);
  return g;
})();

// the atlas cell picker + uv remap, shared by the colour pass and the shadow pass
function impVertPatch(sh, A){
  sh.uniforms.uAX0 = { value: A.x0 }; sh.uniforms.uAX1 = { value: A.x1 };
  sh.uniforms.uAY0 = { value: A.y0 }; sh.uniforms.uAY1 = { value: A.y1 };
  sh.vertexShader = 'attribute vec2 aUV;\nattribute float aYaw;\nvarying vec2 vAtlas;\nvarying float vH;\nvarying vec3 vWN;\n' +
    'uniform float uAX0;\nuniform float uAX1;\nuniform float uAY0;\nuniform float uAY1;\n' +
    sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
    {
      vec3 _c = (modelMatrix * vec4(0.0,0.0,0.0,1.0)).xyz;
      #ifdef USE_INSTANCING
        _c = (modelMatrix * instanceMatrix * vec4(0.0,0.0,0.0,1.0)).xyz;
      #endif
      vec3 _d = cameraPosition - _c;
      // bearing from the tree to the camera, minus the tree's own yaw, quantised to
      // 45 degrees: that is which of the eight baked views the camera is looking at
      float _i = mod(floor((atan(_d.x, _d.z) - aYaw) * 1.2732395 + 0.5), 8.0);
      float _col = mod(_i, 3.0);
      float _row = floor(_i / 3.0);
      float _cu = mix(uAX0, uAX1, aUV.x);
      float _cv = mix(uAY0, uAY1, 1.0 - aUV.y);
      vAtlas = vec2((_col + _cu) / 3.0, 1.0 - (_row + _cv) / 3.0);
      vH = aUV.y;
      // one normal for the whole tree, leaning toward the camera and mostly up, so the
      // two quads of the cross shade the same and there is no seam down the middle
      // the trunk sits in the bottom third of the billboard and must NOT be lit like a lawn:
      // a normal that points up lights the dark bark with the full sky and sun, which is what
      // turned every far trunk into a pale khaki pole. Low vertices face the camera, high
      // vertices face up, and the interpolation does the blend.
      float _upness = 0.15 + 0.85 * smoothstep(0.30, 0.78, aUV.y);
      vWN = normalize(vec3(_d.x * 0.35, _upness, _d.z * 0.35));
    }`);
}

const IMP_MAT = {}, IMP_DEPTH = {};
function impMaterial(key){
  if(IMP_MAT[key]) return IMP_MAT[key];
  const A = ATLAS[key];
  const m = new THREE.MeshLambertMaterial({
    map: A ? A.tex : null, alphaTest: 0.42, transparent: false,
    side: THREE.DoubleSide, depthWrite: true
  });
  // the scans bake a very dark tree: the trunk lands near black and the canopy is almost
  // a silhouette, so the atlas gets lifted here rather than at the texture. Colour above 1
  // is legal and this is the one place it should be used.
  m.color.setRGB(1.0, 1.0, 1.0);
  m.onBeforeCompile = (sh)=>{
    impVertPatch(sh, A);
    sh.fragmentShader = 'uniform sampler2D uUnused;\nvarying vec2 vAtlas;\nvarying float vH;\nvarying vec3 vWN;\n' +
      sh.fragmentShader
        .replace('#include <map_fragment>', `
        {
          vec4 _tx = texture2D(map, vAtlas);
          // 0 = bark, 1 = leaf: green above both other channels
          float _g = clamp((_tx.g - max(_tx.r, _tx.b)) * 7.0, 0.0, 1.0);
          // bark is lifted DOWN and warmed: the fir scan's trunk is a neutral grey (measured
          // 91,90,83), and lifting a grey at all turns it into a pale khaki pole. Leaves are
          // lifted up and pulled toward the near foliage's green, which measured B 50 against
          // the far canopy's B 76.
          vec3 _c = _tx.rgb * mix(0.86, 1.95, _g);
          _c = mix(_c * vec3(1.04, 0.93, 0.80), _c * vec3(0.74, 1.06, 0.64), _g);
          diffuseColor.rgb *= _c;
          diffuseColor.a *= _tx.a;
          // foliage is darker where the canopy meets the trunk and pale at the crown:
          // without this a billboard is one flat green rectangle of leaves
          diffuseColor.rgb *= mix(0.86, 1.30, smoothstep(0.02, 0.92, vH));
        }`)
        .replace('#include <normal_fragment_begin>', `#include <normal_fragment_begin>
        normal = normalize((viewMatrix * vec4(vWN, 0.0)).xyz);
        geometryNormal = normal;`)
        // foliage keeps its own green in shade: a canopy that collapses to black has no
        // leaf structure, and the shaded side of a tree is most of what you see
        .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
        reflectedLight.indirectDiffuse += diffuseColor.rgb * 0.34;`);
  };
  IMP_MAT[key] = m;
  return m;
}
function impDepthMaterial(key){
  if(IMP_DEPTH[key]) return IMP_DEPTH[key];
  const A = ATLAS[key];
  const d = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking, map: A ? A.tex : null, alphaTest: 0.5
  });
  d.onBeforeCompile = (sh)=>{
    impVertPatch(sh, A);
    sh.fragmentShader = 'varying vec2 vAtlas;\nvarying float vH;\nvarying vec3 vWN;\n' +
      sh.fragmentShader.replace('#include <map_fragment>', `
        { vec4 _tx = texture2D(map, vAtlas); diffuseColor.a *= _tx.a; }`);
  };
  IMP_DEPTH[key] = d;
  return d;
}

// species -> atlas, and the size a tree of that species should be
// One palette for the island. The scans bake a yellow-green leaf that reads autumnal next
// to the deep green of the near trees and the grass, and on the cliffs - where every tree
// in frame is an imposter - it made the last stretch of the map look like a different
// season. The tint is the only lever that survives the bake, so red comes down and green
// and blue stay up: the canopy lands on the same green as the tree line in the meadow.
const IMP_SPECIES = {
  // The tint multiplies the WHOLE billboard, trunk included: a saturated green tint is what
  // turned the trunk mossy-green instead of bark. These are near-neutral, lifted just enough
  // to pull the scan's autumn yellow toward the meadow's green.
  fir:       { key:'fir',       h:15.0, w:0.42, tint:0x8fa080, r:0.42 },
  island1:   { key:'island1',   h: 8.0, w:0.95, tint:0xc6d4b2, r:0.38 },
  jacaranda: { key:'jacaranda', h: 9.0, w:1.15, tint:0xc0d2ae, r:0.40 },
  pine_sap:  { key:'pine_sap',  h: 1.9, w:0.62, tint:0xc4d2b0, r:0.22 },
  fir_sap:   { key:'fir_sap',   h: 1.4, w:0.80, tint:0xc6d2b6, r:0.20 },
  bush:      { key:'bush',      h: 1.4, w:0.85, tint:0xb8c49a, r:0.30 },
  grass1:    { key:'grass1',    h: 1.0, w:0.90, tint:0xbcc694, r:0.18 },
  grass2:    { key:'grass2',    h: 0.75, w:0.95, tint:0xd8e2bc, r:0.16 }
};
function pickTreeSpecies(kind, rnd){
  // the fir scan is a neutral grey conifer with a thin canopy: at the horizon a field of them
  // reads as pale poles standing shoulder to shoulder, not as a treeline. Fewer firs, more of
  // the two full-crowned species, so the distant band is mostly canopy with trunks through it.
  const r = rnd();
  if(kind === 'conifer' || kind === 'pine') return r < 0.24 ? 'fir' : (r < 0.66 ? 'island1' : 'jacaranda');
  return r < 0.46 ? 'jacaranda' : (r < 0.86 ? 'island1' : 'fir');
}
function impSize(sp, sca, rnd){
  const S = IMP_SPECIES[sp] || IMP_SPECIES.island1;
  const A = ATLAS[S.key];
  const h = S.h * sca * (0.88 + rnd()*0.26);
  // width follows the content box so the tree is not stretched
  const asp = A ? ((A.x1-A.x0)/(A.y1-A.y0)) : 1.0;
  const w = h * asp * S.w;
  const t = new THREE.Color(S.tint).multiplyScalar(0.86 + rnd()*0.30);
  return { key:S.key, h:h, w:w, tint:t.getHex(), r:S.r*sca };
}

function buildImposterMesh(list, key){
  if(!list || !list.length || !ATLAS[key]) return null;
  const geo = G_IMP.clone();
  const n = list.length;
  const yaw = new Float32Array(n);
  const m = new THREE.InstancedMesh(geo, impMaterial(key), n);
  const col = new THREE.Color();
  for(let i=0;i<n;i++){
    const b = list[i];
    _m4.compose(_tr.set(b.x, b.y, b.z), _q.setFromEuler(_eu.set(0, b.yaw, 0)), _sc.set(b.w, b.h, b.w));
    m.setMatrixAt(i, _m4);
    yaw[i] = b.yaw;
    col.set(b.tint); m.setColorAt(i, col);
  }
  geo.setAttribute('aYaw', new THREE.InstancedBufferAttribute(yaw, 1));
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  m.customDepthMaterial = impDepthMaterial(key);
  m.castShadow = true;
  // a leaf card that receives its own shadow is black: at a raking sun the canopy
  // shadows itself through the alpha cutout and the whole tree goes to silhouette
  m.receiveShadow = false;
  // cull the batch by the bounds of its own instances: frustumCulled was off, so every
  // chunk's imposters drew even with the whole batch behind the camera. The geometry's
  // own bounds are meaningless for an instanced mesh, so compute them from the matrices.
  impComputeBounds(m);
  m.name = 'imp_'+key;
  return m;
}


// ---------- one imposter batch per species for the whole island ----------
// Each chunk used to build its own InstancedMesh per species, so five species over 35
// live chunks were 175 draw calls for geometry that never changes. The instances are
// static, so they all belong in one buffer per species. Chunks keep their own placements
// and hand them to a fixed slot, which is why a chunk streaming in does not rebuild the
// island: it fills its own block and nothing else moves.
const IMP_GROUP = new THREE.Group();
IMP_GROUP.name = 'imposters';
const IMP_BATCH = {};       // species key -> batch
const _bZero = new THREE.Matrix4().makeScale(0,0,0);


// three r144's InstancedMesh has NO computeBoundingSphere - checked in the page:
// typeof THREE.InstancedMesh.prototype.computeBoundingSphere === 'undefined'. Every
// try{ m.computeBoundingSphere() }catch{ m.frustumCulled = false } in this file was
// therefore silently turning culling OFF, which is why the canopy was submitted every
// frame. Build the sphere by hand from the instance matrices.
function impComputeBounds(m){
  const g = m.geometry;
  if(!g.boundingSphere) g.computeBoundingSphere();
  const gr = (g.boundingSphere && g.boundingSphere.radius) || 1;
  const mat = new THREE.Matrix4(), pos = new THREE.Vector3(), sca = new THREE.Vector3(), q = new THREE.Quaternion();
  const bb = new THREE.Box3(); const v = new THREE.Vector3();
  let n = 0;
  for(let i=0;i<m.count;i++){
    m.getMatrixAt(i, mat);
    mat.decompose(pos, q, sca);
    const r = gr * Math.max(sca.x, sca.y, sca.z);
    if(r < 1e-4) continue;                     // a collapsed slot draws nothing
    bb.expandByPoint(v.set(pos.x-r, pos.y-r, pos.z-r));
    bb.expandByPoint(v.set(pos.x+r, pos.y+r, pos.z+r));
    n++;
  }
  if(!n){ m.boundingSphere = new THREE.Sphere(new THREE.Vector3(0,0,0), 0); m.frustumCulled = true; return; }
  const c = bb.getCenter(new THREE.Vector3());
  m.boundingSphere = new THREE.Sphere(c, bb.getSize(new THREE.Vector3()).length()*0.5);
  m.frustumCulled = true;
}

function impBatchMake(key, cap){
  const geo = G_IMP.clone();
  geo.setAttribute('aYaw', new THREE.InstancedBufferAttribute(new Float32Array(cap), 1));
  const m = new THREE.InstancedMesh(geo, impMaterial(key), cap);
  m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap*3), 3);
  m.instanceColor.setUsage(THREE.DynamicDrawUsage);
  m.customDepthMaterial = impDepthMaterial(key);
  m.castShadow = true;
  m.receiveShadow = false;
  // one batch per species, but cullable: the sphere covers the island, so this is all-or-
  // nothing per frame - when the canopy is behind the camera the whole batch is skipped.
  // The old comment here said "it is never off screen", which was only true because the
  // cull test that would have decided that never ran (the API does not exist in r144).
  m.frustumCulled = true;
  m.name = 'imp_'+key;
  // every slot starts collapsed, so an empty block draws nothing
  for(let i=0;i<cap;i++) m.instanceMatrix.setXYZW ? m.setMatrixAt(i, _bZero) : m.setMatrixAt(i, _bZero);
  return m;
}
function impBatch(key, cap){
  if(IMP_BATCH[key]) return IMP_BATCH[key];
  const b = { key:key, cap:cap||512, mesh:impBatchMake(key, cap||512), blocks:new Map(), high:0 };
  IMP_BATCH[key] = b;
  IMP_GROUP.add(b.mesh);
  if(!IMP_GROUP.parent && typeof scene !== 'undefined' && scene) scene.add(IMP_GROUP);
  return b;
}
function impBatchGrow(b, need){
  let cap = b.cap;
  while(cap < need) cap *= 2;
  const old = b.mesh;
  const m = impBatchMake(b.key, cap);
  const oi = old.instanceMatrix.array, ni = m.instanceMatrix.array;
  ni.set(oi.subarray(0, Math.min(oi.length, ni.length)));
  if(old.instanceColor && m.instanceColor){
    const oc = old.instanceColor.array, nc = m.instanceColor.array;
    nc.set(oc.subarray(0, Math.min(oc.length, nc.length)));
  }
  const oy = old.geometry.getAttribute('aYaw').array, ny = m.geometry.getAttribute('aYaw').array;
  ny.set(oy.subarray(0, Math.min(oy.length, ny.length)));
  IMP_GROUP.remove(old);
  old.geometry.dispose();
  old.dispose();
  b.mesh = m; b.cap = cap;
  IMP_GROUP.add(m);
}

// fill the block a chunk owns for this species; returns the slot it used
function impBatchSet(chunkKey, list, key){
  if(!list || !list.length || !ATLAS[key]) return;
  const b = impBatch(key, Math.max(512, list.length));
  let blk = b.blocks.get(chunkKey);
  if(blk && blk.count < list.length){ b.blocks.delete(chunkKey); blk = null; }
  if(!blk){
    if(b.high + list.length > b.cap) impBatchGrow(b, b.high + list.length);
    blk = { start:b.high, count:list.length };
    b.blocks.set(chunkKey, blk);
    b.high += list.length;
    b.mesh.count = b.high;
  }
  const m = b.mesh, yawA = m.geometry.getAttribute('aYaw');
  const col = new THREE.Color();
  for(let i=0;i<blk.count;i++){
    const q = list[i] || null;
    if(!q){ m.setMatrixAt(blk.start+i, _bZero); yawA.setX(blk.start+i, 0); continue; }
    _m4.compose(_tr.set(q.x, q.y, q.z), _q.setFromEuler(_eu.set(0, q.yaw, 0)), _sc.set(q.w, q.h, q.w));
    m.setMatrixAt(blk.start+i, _m4);
    yawA.setX(blk.start+i, q.yaw);
    col.set(q.tint); m.setColorAt(blk.start+i, col);
  }
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  yawA.needsUpdate = true;
  impComputeBounds(m);
}
function impBatchFree(chunkKey, key){
  const b = IMP_BATCH[key];
  if(!b) return;
  const blk = b.blocks.get(chunkKey);
  if(!blk) return;
  b.blocks.delete(chunkKey);
  impBatchCompact(b);
}
// close the hole a freed block leaves. Without this, blocks are only ever appended: every
// chunk crossed pushed the high-water mark up, and after one teleport across the island the
// fir batch had grown from 1024 slots to 4096 with 2605 of them alive at spawn.
function impBatchCompact(b){
  const m = b.mesh, im = m.instanceMatrix.array;
  const ic = m.instanceColor ? m.instanceColor.array : null;
  const ya = m.geometry.getAttribute('aYaw').array;
  let off = 0;
  for(const [, blk] of b.blocks){
    if(blk.start !== off){
      im.copyWithin(off*16, blk.start*16, (blk.start+blk.count)*16);
      if(ic) ic.copyWithin(off*3, blk.start*3, (blk.start+blk.count)*3);
      ya.copyWithin(off, blk.start, blk.start+blk.count);
      blk.start = off;
    }
    off += blk.count;
  }
  for(let i=off;i<b.high;i++) m.setMatrixAt(i, _bZero);
  b.high = off;
  m.count = off;
  m.instanceMatrix.needsUpdate = true;
  if(m.instanceColor) m.instanceColor.needsUpdate = true;
  m.geometry.getAttribute('aYaw').needsUpdate = true;
}
window.__impBatchStats = function(){
  const out = {};
  for(const k in IMP_BATCH) out[k] = { cap:IMP_BATCH[k].cap, high:IMP_BATCH[k].high, blocks:IMP_BATCH[k].blocks.size };
  return out;
};

// ---------- scattered furniture: real rocks, dead wood, floor decals ----------
// One instanced draw call per asset type per chunk, so a hundred boulders cost the
// same as one. Placement comes from the chunk builder; this only draws.
const SCATTER_GEO = {};
// NEAR FADE: a scatter prop at arm's length fills a third of the frame - a fern frond or a trunk
// right on the lens looks like a bug, not like undergrowth. Collapse the prop toward its own origin
// as the camera enters it, the same trick the grass cards use, so walking into a fern reads as
// walking through it. No transparency, no sorting, no per-frame CPU cost.
function nearFadePatch(mat){
  if(!mat || mat.userData._nearFade) return mat;
  mat.userData._nearFade = true;
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = function(sh, r){
    if(prev) prev.call(this, sh, r);
    sh.vertexShader = sh.vertexShader.replace('#include <begin_vertex>',
      `#include <begin_vertex>
       {
         vec3 _ip = transformed;
         #ifdef USE_INSTANCING
           _ip = (instanceMatrix * vec4(transformed, 1.0)).xyz;
         #endif
         float _nd = length((modelViewMatrix * vec4(_ip, 1.0)).xyz);
         transformed *= smoothstep(0.55, 2.1, _nd);
       }`);
  };
  mat.needsUpdate = true;
  return mat;
}
// the tree leaf cards are the other thing that fills the lens when the camera is inside a canopy
try{
  if(typeof LEAF_MAT_BROAD!=='undefined') nearFadePatch(LEAF_MAT_BROAD);
  if(typeof LEAF_MAT_PINE!=='undefined') nearFadePatch(LEAF_MAT_PINE);
}catch(e){ window.__nearFadeErr = String(e).slice(0,80); }

// ROCK MATERIAL FOR SCATTER PROPS. ROCK_MAT carries vertexColors: true and the photoscan rock
// exports have no colour attribute, so WebGL feeds the shader a default white - which is why the
// rock clusters on the hillside read as styrofoam blobs and win every frame they are in. This clone
// drops vertex colours, sets a grey-brown stone tone that sits in the ground rather than on it, and
// keeps the scan's own map and normal map.
let _scatterRock = null;
function scatterRockMat(){
  if(_scatterRock) return _scatterRock;
  if(typeof ROCK_MAT === 'undefined' || !ROCK_MAT) return null;
  _scatterRock = ROCK_MAT.clone();
  _scatterRock.vertexColors = false;
  _scatterRock.color = new THREE.Color(0.44, 0.43, 0.39);
  _scatterRock.roughness = 0.95; _scatterRock.metalness = 0.0;
  _scatterRock.needsUpdate = true;
  syncScatterRock();
  return _scatterRock;
}
// The clone is made the first time a chunk builds, which is BEFORE applySurfaces() binds the rock
// textures - so every scatter rock shipped with hasMap false and hasNormalMap false. A flat grey
// with no albedo and no normal under a bright sun reads as a pale plate at a hundred metres, which
// is why the white blobs never went away. This copies the maps across once they exist.
function syncScatterRock(){
  if(!_scatterRock || typeof ROCK_MAT === 'undefined' || !ROCK_MAT) return;
  _scatterRock.map = ROCK_MAT.map || null;
  _scatterRock.normalMap = ROCK_MAT.normalMap || null;
  _scatterRock.roughnessMap = ROCK_MAT.roughnessMap || null;
  if(ROCK_MAT.normalScale) _scatterRock.normalScale.copy(ROCK_MAT.normalScale);
  _scatterRock.envMapIntensity = ROCK_MAT.envMapIntensity;
  _scatterRock.needsUpdate = true;
  window.__scatterRockSync = { map: !!_scatterRock.map, nor: !!_scatterRock.normalMap };
}

// the same reasoning as VOX_MAT: a standard material with an env map flattens the sun out of
// every prop. Props take a lambert built from whatever the asset arrived with.
function toLambert(mat){
  if(!mat || mat.isMeshLambertMaterial) return mat;
  if(!mat.isMeshStandardMaterial && !mat.isMeshPhongMaterial) return mat;
  const m = new THREE.MeshLambertMaterial({
    color: mat.color ? mat.color.clone() : new THREE.Color(0xffffff),
    map: mat.map || null,
    vertexColors: !!mat.vertexColors,
    flatShading: !!mat.flatShading,
    side: mat.side,
    transparent: !!mat.transparent,
    alphaTest: mat.alphaTest || 0
  });
  return m;
}

function scatterMesh(key, list){
  if(!list || !list.length) return null;
  // belt and braces: an instance whose placement is not on the island, or whose height is not a
  // height, is dropped. A stray instance projects into the sky and reads as debris in a still frame.
  // A placement whose height is not the ground height at that spot is not a prop, it is a bad read
  // from a chunk grid that did not cover the point. Those drew as slabs hanging in the sky.
  list = list.filter(b=>{
    if(!b || !isFinite(b.x) || !isFinite(b.y) || !isFinite(b.z)) return false;
    if(Math.abs(b.x) > 900 || Math.abs(b.z) > 900) return false;
    const g = terrainHeight(b.x, b.z);
    return isFinite(g) && Math.abs(b.y - g) <= 4;
  });
  if(!list.length) return null;
  if(!SCATTER_GEO[key]){
    const g = loadAsset(key, {fresh:true});
    mergeStaticParts(g);
    const meshes = [];
    g.traverse(o=>{ if(o.isMesh && !o.isSkinnedMesh) meshes.push(o); });
    g.updateMatrixWorld(true);
    // the mesh arrives in its own metres; normalise it so a placement's `s` means
    // "this tall in metres" for every asset, whatever the author modelled it at
    const bb = new THREE.Box3().setFromObject(g);
    // A normalisation of 1/height blows an asset up when its bounding box is degenerate: one rock
    // export measured a height of about zero, so 1/hh was in the thousands and its instances landed
    // hundreds of metres in the air, far outside the island. That is the floating-slab debris, and it
    // is also the thirty stray props from the earlier probe. Clamp the divisor, and centre the asset
    // on its own placement in x and z as well as putting its base on y=0.
    const hh = Math.max(0.25, Math.min(20, bb.max.y - bb.min.y));
    const cx0 = (bb.max.x + bb.min.x)*0.5, cz0 = (bb.max.z + bb.min.z)*0.5;
    const norm = new THREE.Matrix4().makeScale(1/hh, 1/hh, 1/hh)
      .multiply(new THREE.Matrix4().makeTranslation(-cx0, -bb.min.y, -cz0));
    // THEN CHECK IT. The arithmetic above is only correct if the asset's own bounding box is what
    // the exporter claimed: one rock export arrives with a box that does not contain its geometry,
    // so the "base on y=0" offset missed by hundreds of metres and its instances were drawn in the
    // sky. Measure where the normalised asset actually lands and correct for the difference.
    const bb2 = bb.clone().applyMatrix4(norm);
    norm.premultiply(new THREE.Matrix4().makeTranslation(
      -(bb2.max.x + bb2.min.x)*0.5, -bb2.min.y, -(bb2.max.z + bb2.min.z)*0.5));
    // a couple of the rock exports arrive without their albedo bound, which renders
    // them as white blobs; every rock in this world shares the scanned rock material
    const rockMat = (key.indexOf('rock') === 0 || key.indexOf('sand_rock') === 0) ? scatterRockMat() : null;
    SCATTER_GEO[key] = meshes.map(src=>{
      // Normalise from the GEOMETRY's own box, not the object's: one of these exports reports an
      // object box that does not contain its geometry, and a rock normalised against the wrong box
      // came out hundreds of metres across, sitting on the ground with its top in the sky - the
      // "floating slab" in every frame. Geometry box in, unit-height box out, base on y=0.
      src.geometry.computeBoundingBox();
      const mw0 = new THREE.Matrix4().multiplyMatrices(norm, src.matrixWorld.clone());
      const gb = src.geometry.boundingBox.clone().applyMatrix4(mw0);
      const hgt = Math.max(0.25, Math.min(20, gb.max.y - gb.min.y));
      const fix = new THREE.Matrix4().makeScale(1/hgt, 1/hgt, 1/hgt).multiply(
        new THREE.Matrix4().makeTranslation(-(gb.max.x+gb.min.x)*0.5, -gb.min.y, -(gb.max.z+gb.min.z)*0.5));
      return {
        geo:src.geometry.clone(),
        // rock-type props always take the scanned rock material: at least one of these
        // exports carries a pale, near-white albedo and reads as a white slab in a wood
        mat: nearFadePatch(rockMat || toLambert(src.material)),
        mw:fix.multiply(mw0)
      };
    });
  }
  const parts = SCATTER_GEO[key];
  const out = [];
  for(const p of parts){
    const inst = new THREE.InstancedMesh(p.geo, p.mat, list.length);
    for(let i=0;i<list.length;i++){
      const b = list[i];
      _m4.compose(_tr.set(b.x, b.y, b.z), _q.setFromEuler(_eu.set(b.rx||0, b.ry||0, b.rz||0)), _sc.setScalar(b.s));
      _m4.premultiply(p.mw);
      // The placement IS the position. Whatever offset the asset's normalisation carries, a prop is
      // drawn at the point it was placed: a bad offset here is what put rock instances hundreds of
      // metres up, which is the slab in the sky in every frame.
      _m4.elements[12] = b.x; _m4.elements[13] = b.y; _m4.elements[14] = b.z;
      inst.setMatrixAt(i, _m4);
    }
    // per-instance colour, when the placement carries one (trees: a green per tree)
    let anyCol = false;
    for(let i=0;i<list.length;i++){
      const b = list[i];
      if(!b.c) continue;
      if(!inst.instanceColor){ inst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(list.length*3).fill(1), 3); }
      inst.setColorAt(i, _c3.setRGB(b.c[0], b.c[1], b.c[2]));
      anyCol = true;
    }
    if(anyCol && inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.instanceMatrix.needsUpdate = true;
    inst.castShadow = true; inst.receiveShadow = true;
    // NEVER cull a scatter instance mesh by a bounding sphere. An InstancedMesh whose sphere is
    // the geometry's (not the instances') is culled the moment the camera or the SHADOW camera
    // looks from a different angle, which is why the trees never cast a shadow onto the ground.
    try{ if(inst.computeBoundingSphere) inst.computeBoundingSphere(); }catch(e){}
    inst.frustumCulled = false;
    inst.name = 'scatter_'+key;
    out.push(inst);
  }
  return out;
}

// floor decals: soft-edged patches that break up the plane under the tree line
const DECAL_MAT = {};
function decalMaterial(name){
  if(DECAL_MAT[name]) return DECAL_MAT[name];
  const t = TEX['decal_'+name];
  const m = new THREE.MeshLambertMaterial({
    map: t || null, alphaTest: 0.30, transparent: false, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2
  });
  // these decal textures carry pale litter/moss highlights; at a low sun a bright
  // tint turns a flat patch into a white slab on the dark floor
  m.color.setRGB(0.52, 0.60, 0.42);
  DECAL_MAT[name] = m;
  return m;
}
const G_DECAL = (()=>{ const g=new THREE.PlaneGeometry(1,1); g.rotateX(-Math.PI/2); return g; })();
function decalMesh(name, list){
  if(!list || !list.length) return null;
  const m = new THREE.InstancedMesh(G_DECAL, decalMaterial(name), list.length);
  for(let i=0;i<list.length;i++){
    const b = list[i];
    _m4.compose(_tr.set(b.x, b.y, b.z), _q.setFromEuler(_eu.set(0, b.ry||0, 0)), _sc.set(b.w, 1, b.w));
    m.setMatrixAt(i, _m4);
  }
  m.instanceMatrix.needsUpdate = true;
  m.receiveShadow = true; m.castShadow = false;
  m.name = 'scatter_decal_'+name;
  m.renderOrder = -1;
  m.frustumCulled = false;
  return m;
}

// ---------- near-field ground cover (Garo's voxel plants) ----------
// The chunk scatter placed one fern per ~500 m2 of a 96 m chunk, and only in chunks that happened
// to build while the player was close, so the floor read as a lawn and walked into a chunk built
// from a distance and found nothing at all. His plants are 162-356 triangles each and his README
// asks for InstancedMesh with thinning past 30-40 m, so the floor cover is a dense ring that
// follows the player and stops at COVER_R. Nothing outside it: at 40 m a 0.5 m plant is sub-pixel.
const COVER_R = 30;
const COVER_CELL = 2.6;
// scatterMesh normalises every asset to ONE METRE OF HEIGHT, so s is metres of height - and a wide,
// low plant normalised by height comes out metres wide. The first pass used 0.55-1.15 m of height
// on a fern whose own model is 1.32 m across by 0.48 m tall: 2.3 m wide broccoli standing over the
// hunter. s is set from each model's own width:height so a fern ends up about a metre across.
//   fern 1.32/0.48 = 2.75 wide-per-tall, nettle 0.80/1.00 = 0.80, weed 0.80/0.40 = 2.00,
//   bush 2.25/1.25 = 1.80, sapling 1.25/2.50 = 0.50
const COVER_SPECIES = [
  {key:'plant_fern',    p:0.50, s0:0.33, s1:0.55},   // 0.9-1.5 m across
  {key:'plant_nettle',  p:0.26, s0:0.50, s1:0.90},   // 0.4-0.7 m across, 0.5-0.9 m tall
  {key:'plant_weed',    p:0.34, s0:0.24, s1:0.42},   // 0.5-0.85 m across
  {key:'plant_bush',    p:0.10, s0:0.65, s1:1.20},   // 1.2-2.2 m across
  {key:'plant_sapling', p:0.05, s0:1.10, s1:2.00}    // 1.1-2.0 m tall
];
const COVER_MAT = {};
const _c3 = new THREE.Color();
function coverMat(key, base){
  if(COVER_MAT[key]) return COVER_MAT[key];
  const m = base.clone();
  // his plants are a mint green; on the olive floor they read as lit-up. Pull them down a touch so
  // they sit in the ground colour instead of floating on it.
  if(m.color) m.color.multiplyScalar(0.88);
  COVER_MAT[key] = m;
  return m;
}
function coverHash(ix, iz, k){
  let h = Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(k, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const GroundCover = { group:null, cx:1e9, cz:1e9, n:0, built:0 };
GroundCover.update = function(px, pz, force){
  const R = (typeof window!=='undefined' && window.__coverR) ? window.__coverR : COVER_R;
  if(!this.group){ this.group = new THREE.Group(); this.group.name = 'groundcover'; scene.add(this.group); }
  if(!force && Math.hypot(px-this.cx, pz-this.cz) < 4.5) return false;
  this.cx = px; this.cz = pz;
  for(const c of this.group.children.slice()){
    this.group.remove(c);
    try{ c.dispose(); }catch(e){}
  }
  let n = 0;
  for(let k=0;k<COVER_SPECIES.length;k++){
    const sp = COVER_SPECIES[k], list = [];
    const i0 = Math.floor((px-R)/COVER_CELL), i1 = Math.ceil((px+R)/COVER_CELL);
    const j0 = Math.floor((pz-R)/COVER_CELL), j1 = Math.ceil((pz+R)/COVER_CELL);
    for(let ix=i0; ix<=i1; ix++) for(let iz=j0; iz<=j1; iz++){
      if(coverHash(ix,iz,k) > sp.p) continue;
      const x = (ix + coverHash(ix,iz,k+101))*COVER_CELL;
      const z = (iz + coverHash(ix,iz,k+211))*COVER_CELL;
      const dx = x-px, dz = z-pz;
      if(dx*dx + dz*dz > R*R) continue;
      const h = terrainHeight(x,z);
      if(!isFinite(h) || h < SEA_Y+0.8) continue;
      if(riverInfo(x,z).d < RIVER_HW+0.9) continue;
      if(trailDist(x,z) < 1.8) continue;
      const s = sp.s0 + coverHash(ix,iz,k+307)*(sp.s1-sp.s0);
      list.push({x:x, y:h, z:z, s:s, ry:coverHash(ix,iz,k+401)*6.283,
        rx:(coverHash(ix,iz,k+503)-0.5)*0.07, rz:(coverHash(ix,iz,k+601)-0.5)*0.07});
    }
    if(!list.length) continue;
    const arr = scatterMesh(sp.key, list);
    if(!arr) continue;
    for(const m of arr){
      m.castShadow = false; m.receiveShadow = true;   // a 0.5 m shadow is not readable and the pass is not free
      m.material = coverMat(sp.key, m.material);
      m.name = 'cover_'+sp.key;
      this.group.add(m);
      n += m.count;
    }
  }
  this.n = n; this.built++;
  return true;
};


// ── grass field ────────────────────────────────────────────────────────────
// One instanced mesh of tuft cards centred on the player. Density falls off
// with distance as (1-r/R)^2, so the near ground reads as a lawn and the field
// thins out instead of stopping at a chunk edge. Rebuilt in slices as the
// player walks (a few thousand candidates a frame) so it never hitches.
const GF = { cap: 52000, R: 128, step: 4200, mesh: null, col: null,
             px: 1e9, pz: 1e9, cand: 0, n: 0, busy: false, rnd: null,
             treeGrid: null, treeLen: -1, cell: 7 };

function gfBuildTreeGrid(){
  const cell = GF.cell, m = new Map();
  for(let i=0;i<COLLIDERS.length;i++){
    const c = COLLIDERS[i];
    if(c.r < 0.45) continue;
    const k = Math.floor(c.x/cell)+','+Math.floor(c.z/cell);
    let a = m.get(k); if(!a){ a=[]; m.set(k,a); }
    a.push(c);
  }
  GF.treeGrid = m; GF.treeLen = COLLIDERS.length;
}

// nearest trunk within one cell ring: returns {d, r} or null
function gfNearestTree(x, z){
  const g = GF.treeGrid; if(!g) return null;
  const cx = Math.floor(x/GF.cell), cz = Math.floor(z/GF.cell);
  let best = null;
  for(let ix=cx-1; ix<=cx+1; ix++) for(let iz=cz-1; iz<=cz+1; iz++){
    const a = g.get(ix+','+iz); if(!a) continue;
    for(let i=0;i<a.length;i++){
      const c = a[i], d = Math.hypot(c.x-x, c.z-z) - c.r;
      if(!best || d < best.d) best = {d:d, r:c.r};
    }
  }
  return best;
}

function gfStart(px, pz){
  GF.px = px; GF.pz = pz; GF.cand = 0; GF.n = 0; GF.busy = true;
  GF.rnd = mulberry32(((px*1013.7)|0 ^ (pz*7919.3)|0 ^ 0x5f3a) >>> 0);
  if(COLLIDERS.length !== GF.treeLen) gfBuildTreeGrid();
}

function gfPlace(px, pz){
  const R = GF.rnd, r = GF.R;
  // radial sample with density falling off as r^-0.85: thick under his feet and
  // through the first fifteen metres, thinning into the distance. The old
  // (1-s/R)^2 form peaked at the RIM, which is why the near ground was bare and
  // the far field was clumped: the budget was being spent where it cannot be seen.
  const u = R(), rad = r*Math.pow(u, 0.87), a = R()*Math.PI*2;
  const x = px + Math.cos(a)*rad, z = pz + Math.sin(a)*rad;
  const h = (typeof voxGround === 'function') ? voxGround(x, z) : terrainHeight(x, z);
  // clear of the waterline by more than a step: grass at 0.55 m above sea level still
  // stood in the sea where the shelf is shallow, which read as a broken water plane
  if(h < SEA_Y + 1.35) return;
  const ci = coastInfo(x, z);
  if(ci.d < ci.sandW*0.92) return;                   // bare beach
  const ri = riverInfo(x, z);
  if(ri.d < RIVER_HW*0.85) return;                   // in the stream
  const td = trailDist(x, z);
  if(td < 1.45) return;                              // worn path is bare
  // nothing grows inside the cave: the rock pile stands on open terrain, so without
  // this the mouth is floored with bright grass and the inside reads as outdoors
  if(Math.hypot(x-CAVE.x, z-CAVE.z) < CAVE.rx*1.02) return;
  if(regionAt(x, z).desert > 0.55 && R() < 0.8) return;

  let tall = 1;
  if(ci.d < ci.sandW + 5) tall = 2.6;                // rank stands by the shore only
  if(ri.d < RIVER_HW + 4) tall = 2.4;
  const tr = gfNearestTree(x, z);
  let dark = 1;
  if(tr && tr.d < 5.5){
    const k = 1 - Math.max(0, tr.d)/5.5;
    if(R() < 0.30 + 0.35*k) return;                  // thinner under canopy
    tall *= 1 - 0.30*k; dark = 1 - 0.20*k;
  }
  if(td < 2.6) tall *= 0.55 + 0.30*(td-1.45)/1.15;    // short at the path edge

  // PATCHINESS. The field was sampled evenly, so the meadow read as a lawn: same density
  // everywhere, every tuft the same card. A real field has thick patches, thin patches and bare
  // ground between them. A low-frequency noise decides which, so the density follows the land
  // instead of the radius, and the budget is spent on clumps the eye can see rather than spread
  // evenly over ground that should be bare.
  const patch = fbm(x*0.045 + 11.7, z*0.045 + 3.1, 2);
  if(patch < 0.40 && R() > 0.16) return;             // bare ground in the low patches
  if(patch > 0.66) tall *= 1.12;                     // rank growth where it is thick
  else if(patch < 0.50) tall *= 0.82;

  // three height classes so the field is not one carpet of the same blade
  const cls = R();
  const clsK = cls < 0.18 ? 0.58 : (cls < 0.86 ? 0.90 : 1.06);
  // knee to mid-thigh in the open: he has to see a hare in this grass
  const sc = 0.58 + R()*0.40;   // smaller cards, more of them
  const w = sc*(0.32 + R()*0.26);
  const hh = (0.17 + R()*0.20)*tall*clsK;
  const shade = (0.74 + R()*0.26) * dark;
  const dry = R() < 0.08;
  // pulled down toward the floor's own green: a tuft that is brighter than the ground
  // it grows out of reads as a sticker laid on top of it
  const green = (regionAt(x,z).desert>0.55 || dry) ? 0x9a9a72 : 0x849566;
  // a slight lean so the cards are not all parallel planes: the field stops
  // reading as a wall of upright quads
  _m4.compose(_tr.set(x, h + hh*0.5 - 0.03, z),
              _q.setFromEuler(_eu.set((R()-0.5)*0.26, R()*Math.PI*2, (R()-0.5)*0.26)),
              _sc.set(w, hh, 1));
  GF.mesh.setMatrixAt(GF.n, _m4);
  GF.col.set(green).multiplyScalar(shade*(dry?0.92:1));
  // no two tufts the same green: a small per-instance hue wobble
  GF.col.r *= 0.90 + R()*0.22; GF.col.b *= 0.88 + R()*0.26;
  GF.mesh.setColorAt(GF.n, GF.col);
  GF.n++;
}


// ── contact darkening: the base of every trunk, rock and log goes dark ──────
// One instanced sheet of soft radial shadows, rebuilt only when he walks 6 m.
// This is the cheapest thing that makes a scene read as standing on the ground
// instead of floating over it.
const CD = { mesh:null, n:0, cap:1100, px:1e9, pz:1e9 };
function cdTexture(){
  const c=document.createElement('canvas'); c.width=c.height=64;
  const x=c.getContext('2d');
  const g=x.createRadialGradient(32,32,1,32,32,32);
  g.addColorStop(0,'rgba(8,12,6,0.34)');
  g.addColorStop(0.45,'rgba(8,12,6,0.18)');
  g.addColorStop(1,'rgba(8,12,6,0)');
  x.fillStyle=g; x.fillRect(0,0,64,64);
  const t=new THREE.CanvasTexture(c); t.minFilter=THREE.LinearFilter; return t;
}
function updateContactDark(px, pz){
  if(!CD.mesh){
    CD.mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1,1),
      new THREE.MeshBasicMaterial({map:cdTexture(), transparent:true, depthWrite:false}),
      CD.cap);
    CD.mesh.frustumCulled=false; CD.mesh.renderOrder=1; CD.mesh.count=0;
    scene.add(CD.mesh);
  }
  if(CD.n && Math.hypot(px-CD.px, pz-CD.pz) < 6) return;
  CD.px=px; CD.pz=pz;
  let n=0;
  for(let i=0;i<COLLIDERS.length && n<CD.cap;i++){
    const c=COLLIDERS[i];
    if(c.r < 0.34) continue;
    const d=Math.hypot(c.x-px, c.z-pz);
    if(d > 44) continue;
    const h=(typeof voxGround === 'function') ? voxGround(c.x, c.z) : terrainHeight(c.x, c.z);
    if(h < SEA_Y + 0.4) continue;
    const s=c.r*2.7;
    _m4.compose(_tr.set(c.x, h+0.035, c.z), _q.setFromEuler(_eu.set(-Math.PI/2, 0, 0)), _sc.set(s, s, 1));
    CD.mesh.setMatrixAt(n++, _m4);
  }
  CD.mesh.count=n; CD.n=n;
  CD.mesh.instanceMatrix.needsUpdate=true;
}

function grassFieldStep(px, pz){
  // VOXEL: the grass cards were the last smooth-3D detail pasted on a blocky floor. Minecraft's
  // grass is the block top itself, so the field is off and the ground shows its blocks.
  if(typeof VOXEL !== 'undefined' && VOXEL) return;
  if(!GF.mesh){
    GF.mesh = new THREE.InstancedMesh(G_CARD, GRASS_CARD_MAT, GF.cap);
    GF.mesh.frustumCulled = false;
    GF.mesh.castShadow = false; GF.mesh.receiveShadow = false;
    GF.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    GF.mesh.count = 0;
    GF.col = new THREE.Color();
    scene.add(GF.mesh);
  }
  if(GF.px > 1e8 || Math.hypot(px-GF.px, pz-GF.pz) > 11) gfStart(px, pz);
  // wind + push field: the grass lies away from his legs, and from whatever is
  // bolting through it. c1 follows the nearest running animal, if there is one.
  updateContactDark(px, pz);
  GRASS_PUSH.c0.value.set(px, pz);
  GRASS_PUSH.r0.value = (typeof window!=='undefined' && window.__pushR0 !== undefined) ? window.__pushR0 : 1.15;
  GRASS_PUSH.s0.value = 0.28;
  GRASS_PUSH.r1.value = 0; GRASS_PUSH.s1.value = 0;
  if(typeof ANI !== 'undefined' && ANI.list){
    let best = null, bd = 1e9;
    for(let i=0;i<ANI.list.length;i++){
      const a = ANI.list[i];
      if(a.gone) continue;
      if(a.kind === 'rabbit' && a.state !== 'flee') continue;
      if(a.kind === 'deer' && a.state !== 'flee' && a.state !== 'walk') continue;
      if(a.kind === 'bird' || a.kind === 'bear') continue;
      const d = Math.hypot(a.x-px, a.z-pz);
      if(d < bd && d < 16){ bd = d; best = a; }
    }
    if(best){
      GRASS_PUSH.c1.value.set(best.x, best.z);
      GRASS_PUSH.r1.value = best.kind === 'deer' ? 1.30 : 0.55;
      GRASS_PUSH.s1.value = 0.36;
    }
  }
  let budget = GF.step;
  while(GF.cand < GF.cap && budget-- > 0){ GF.cand++; gfPlace(GF.px, GF.pz); }
  if(GF.cand >= GF.cap) GF.busy = false;
  if(GF.mesh.instanceMatrix) GF.mesh.instanceMatrix.needsUpdate = true;
  if(GF.mesh.instanceColor) GF.mesh.instanceColor.needsUpdate = true;
  GF.mesh.count = GF.n;
  return GF.n;
}


// ---------- the character ----------
// A hunter at 1.80 m, built from real pieces: a shaped skull with a face, jointed limbs
// with rounded muscle rather than tubes, and cloth that has a texture instead of a flat
// colour. Bone lengths are fixed by the animation and the two-bone arm solve below, so
// every joint keeps its old position and only the skin changed.
const CHR = { root:null, phase:0, walk:0, t:0, freeze:null, aim:0, aimTarget:0 };

// ---- procedural cloth, leather and skin: no image files, everything drawn once ----
function _cvTex(w, h, draw){
  const cv = document.createElement('canvas'); cv.width=w; cv.height=h;
  const c = cv.getContext('2d');
  let seed = 987654321;
  const rnd = ()=>{ seed=(seed*1664525+1013904223)&0x7fffffff; return seed/0x7fffffff; };
  draw(c, w, h, rnd);
  const t = new THREE.CanvasTexture(cv);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  // the canvas holds sRGB colour, like every other texture in the game: without this the
  // renderer treats a dark olive as linear data and the whole figure comes out pale
  t.encoding = THREE.sRGBEncoding;
  t.anisotropy = 4;
  return t;
}
// woven cloth: a twill hatch, mottled dye, and soft creases so a sleeve is not one tone
function _clothTex(base, dark, light, creases){
  return _cvTex(256, 256, (c,w,h,rnd)=>{
    c.fillStyle=base; c.fillRect(0,0,w,h);
    for(let i=-h;i<w;i+=3){
      c.globalAlpha=0.09; c.strokeStyle=(i%6===0)?light:dark; c.lineWidth=1;
      c.beginPath(); c.moveTo(i,0); c.lineTo(i+h,h); c.stroke();
    }
    for(let i=0;i<320;i++){
      const x=rnd()*w, y=rnd()*h, r=0.8+rnd()*10;
      c.globalAlpha=0.04+rnd()*0.07; c.fillStyle= rnd()<0.55? dark : light;
      c.beginPath(); c.arc(x,y,r,0,7); c.fill();
    }
    for(let i=0;i<(creases||8);i++){
      const y=rnd()*h;
      c.globalAlpha=0.10+rnd()*0.12; c.strokeStyle=dark; c.lineWidth=1+rnd()*2.2;
      c.beginPath(); c.moveTo(0,y);
      for(let x=0;x<=w;x+=14) c.lineTo(x, y+Math.sin(x*0.07+i*1.7)*3.5);
      c.stroke();
    }
    c.globalAlpha=1;
  });
}
// leather: pores, scuffs, a darker edge
function _leatherTex(base, dark){
  return _cvTex(128,128,(c,w,h,rnd)=>{
    c.fillStyle=base; c.fillRect(0,0,w,h);
    for(let i=0;i<900;i++){
      const x=rnd()*w,y=rnd()*h,r=0.4+rnd()*1.6;
      c.globalAlpha=0.06+rnd()*0.14; c.fillStyle= rnd()<0.6? dark : '#ffffff';
      c.beginPath(); c.arc(x,y,r,0,7); c.fill();
    }
    for(let i=0;i<26;i++){                     // scuffs
      c.globalAlpha=0.08+rnd()*0.10; c.strokeStyle=dark; c.lineWidth=0.7+rnd();
      const x=rnd()*w, y=rnd()*h;
      c.beginPath(); c.moveTo(x,y); c.lineTo(x+(rnd()-0.5)*22, y+(rnd()-0.5)*22); c.stroke();
    }
    c.globalAlpha=1;
  });
}
// skin: warm base with a little unevenness, so the face is not a plastic ball
function _skinTex(base, shade){
  return _cvTex(128,128,(c,w,h,rnd)=>{
    c.fillStyle=base; c.fillRect(0,0,w,h);
    for(let i=0;i<420;i++){
      const x=rnd()*w,y=rnd()*h,r=1+rnd()*7;
      c.globalAlpha=0.03+rnd()*0.06; c.fillStyle= rnd()<0.5? shade : '#ffffff';
      c.beginPath(); c.arc(x,y,r,0,7); c.fill();
    }
    c.globalAlpha=1;
  });
}
// hair: strands, not a helmet
function _hairTex(base, hi){
  return _cvTex(128,128,(c,w,h,rnd)=>{
    c.fillStyle=base; c.fillRect(0,0,w,h);
    for(let i=0;i<520;i++){
      const x=rnd()*w, y=rnd()*h, len=5+rnd()*20;
      c.globalAlpha=0.10+rnd()*0.22; c.strokeStyle= rnd()<0.75? hi : '#000000';
      c.lineWidth=0.6+rnd()*0.8;
      c.beginPath(); c.moveTo(x,y); c.lineTo(x+(rnd()-0.5)*5, y+len); c.stroke();
    }
    c.globalAlpha=1;
  });
}

// ---------- the blocky hunter: hunter_voxel.glb ----------
// The procedural figure was the last rounded thing in a world built from 1 m cubes, and he is in
// the centre of every shot. The GLB replaces him whole: 384 triangles, 16 joints, four clips.
function buildVoxHunter(){
  const root = new THREE.Group();
  scene.add(root);
  const g = loadAsset('hunter_voxel', {fresh:true});
  // the asset faces +Z; this game's forward is -Z (the old rifle barrel pointed at -Z), so the
  // model is turned once here. Verified against a moving animal, not assumed.
  g.rotation.y = Math.PI;
  // HEIGHT: the asset loads 2.21 m tall, and this game's camera and collision were built around a
  // 1.81 m character, so it is scaled to 1.81 m overall. The hat is inside that number.
  {
    const bb0 = new THREE.Box3().setFromObject(g);
    const h0 = bb0.max.y - bb0.min.y;
    if(h0 > 0.1) g.scale.multiplyScalar(1.81/h0);
  }
  root.add(g);
  const anim = glbAnimator(g);
  CHR.root = root; CHR.vox = true; CHR.body = g; CHR.anim = anim; CHR.voxGroup = g;
  CHR.head = null; CHR.hips = null; CHR.chest = null; CHR.arms = null; CHR.legs = null;
  const decal = new THREE.Mesh(
    new THREE.CircleGeometry(0.46, 14),
    new THREE.MeshBasicMaterial({color:0x1d2a16, transparent:true, opacity:0.30, depthWrite:false})
  );
  decal.rotation.x = -Math.PI/2;
  decal.renderOrder = 1;
  root.add(decal);
  CHR.decal = decal;
  // the rifle is a separate asset, parented to the right hand bone. The bone carries the rig's
  // own scale, so the offset and scale are tunable at runtime rather than guessed once.
  let hand = null;
  g.traverse(o=>{ if(!hand && o.isBone && /hand[\s_-]?r$/i.test(o.name || '')) hand = o; });
  CHR.voxHand = hand;
  let rifle = null;
  try{ rifle = loadAsset('rifle', {fresh:true}); }catch(e){ rifle = null; }
  if(rifle){
    // fit the rifle to the hand instead of guessing: scale it to a real 1.05 m length from its own
    // bounding box and centre it on the bone, then tune the offset by eye in game
    const bb = new THREE.Box3().setFromObject(rifle);
    const sz = bb.getSize(new THREE.Vector3());
    const len = Math.max(sz.x, sz.y, sz.z) || 1;
    const s0 = 1.05/len;
    const c = bb.getCenter(new THREE.Vector3());
    // fitted in game, not by arithmetic: the hand bone's local axes are not aligned with the
    // world, so the offset was solved by measuring how each local axis moves the rifle in world
    // space and then solving for the offset that puts it in the hand, level, pointing forward
    const tune = CHR.rifleTune = {s:s0, x:-0.4917, y:-0.0788, z:0.0357, rx:0.40, ry:0, rz:0};
    CHR.applyRifleTune = function(){
      rifle.scale.setScalar(tune.s);
      rifle.position.set(tune.x, tune.y, tune.z);
      rifle.rotation.set(tune.rx, tune.ry, tune.rz);
    };
    CHR.applyRifleTune();
    (hand || g).add(rifle);
    CHR.rifle = rifle;
  }
  CHR._clip = null;
  anim.play('idle', {loop:true, fade:0.1});
  return root;
}

function buildCharacter(){
  // a blocky hunter replaces the whole procedural body when the asset is present
  if(typeof _assetRow === 'function' && _assetRow('hunter_voxel')) return buildVoxHunter();
  const T = {
    coat:  _clothTex('#5b6a4a', '#2f3a26', '#8a9a72', 10),
    coat2: _clothTex('#45523a', '#242d1c', '#6f7d58', 8),
    pants: _clothTex('#3b4433', '#1f2519', '#5d6a4c', 12),
    shirt: _clothTex('#7d7a63', '#46452f', '#a9a68c', 6),
    leather:_leatherTex('#3a2f24', '#15100b'),
    skin:  _skinTex('#b98d68', '#8a6244'),
    hair:  _hairTex('#241a12', '#5a4530')
  };
  const std = (o)=> new THREE.MeshStandardMaterial(Object.assign({roughness:0.88, metalness:0.0}, o));
  const M = {
    coat:  std({map:T.coat,  color:0xffffff, roughness:0.92}),
    coat2: std({map:T.coat2, color:0xffffff, roughness:0.94}),
    pants: std({map:T.pants, color:0xffffff, roughness:0.95}),
    shirt: std({map:T.shirt, color:0xffffff, roughness:0.90}),
    skin:  std({map:T.skin,  color:0xffffff, roughness:0.72}),
    hair:  std({map:T.hair,  color:0xffffff, roughness:0.85}),
    glove: std({map:T.leather, color:0x8a7a66, roughness:0.80}),
    boot:  std({map:T.leather, color:0x9a8a74, roughness:0.78}),
    strap: std({map:T.leather, color:0xb0a08a, roughness:0.82}),
    metal: std({color:0x33383c, roughness:0.55, metalness:0.55}),
    wood:  std({color:0x5a3b23, roughness:0.75}),
    eyeW:  std({color:0xe8e4dc, roughness:0.4}),
    eyeD:  std({color:0x241a12, roughness:0.3})
  };
  const mesh=(g,m,parent,x,y,z)=>{
    const o=new THREE.Mesh(g,m);
    o.position.set(x||0,y||0,z||0);
    o.castShadow=true; o.receiveShadow=true;
    parent.add(o); return o;
  };
  function box(w,h,d,mat,x,y,z,parent){ return mesh(new THREE.BoxGeometry(w,h,d), mat, parent, x,y,z); }
  // BLOCKY HUNTER: cylinders, capsules and spheres made a rounded figure standing in a world built
  // from 1 m cubes. Every one of them is a box now - square limbs, square joints - so the player
  // is the same visual language as the terrain. seg is kept in the signature so call sites do not
  // change; it is unused.
  function cyl(rt,rb,h,seg,mat,x,y,z,parent){ const w=Math.max(rt,rb)*2; return mesh(new THREE.BoxGeometry(w,h,w), mat, parent, x,y,z); }
  // a rounded limb segment whose TOP sits at the parent's origin and which runs DOWN
  function limb(r, len, mat, parent, x, y, z){
    const g=new THREE.BoxGeometry(r*2, len, r*2);
    const o=mesh(g, mat, parent, x||0, (y===undefined? -len*0.5 : y), z||0);
    return o;
  }
  function ball(r, mat, parent, x,y,z, sx,sy,sz){
    const o=mesh(new THREE.BoxGeometry(r*2, r*2, r*2), mat, parent, x,y,z);
    if(sx||sy||sz) o.scale.set(sx||1, sy||1, sz||1);
    return o;
  }

  const root = new THREE.Group();
  const body = new THREE.Group();
  root.add(body);

  const decal = new THREE.Mesh(
    new THREE.CircleGeometry(0.46, 14),
    new THREE.MeshBasicMaterial({color:0x1d2a16, transparent:true, opacity:0.30, depthWrite:false})
  );
  decal.rotation.x = -Math.PI/2;
  decal.renderOrder = 1;
  root.add(decal);
  CHR.decal = decal;

  // ---- hips and pelvis
  const hips = new THREE.Group(); hips.position.y = 0.88; body.add(hips);
  const pelvis = ball(0.155, M.pants, hips, 0, 0.01, 0, 1.0, 0.72, 0.72);
  box(0.29, 0.10, 0.20, M.pants, 0, -0.055, 0, hips);         // seat of the trousers
  box(0.30, 0.045, 0.215, M.strap, 0, 0.085, 0, hips);        // belt
  box(0.045, 0.055, 0.022, M.metal, 0, 0.085, -0.112, hips);  // buckle
  box(0.16, 0.03, 0.02, M.coat2, 0, 0.02, -0.118, hips);      // fly seam

  // ---- chest: a tapered torso with a jacket over a shirt
  const chest = new THREE.Group(); chest.position.y = 0.10; hips.add(chest);
  const waist = cyl(0.150, 0.145, 0.22, 14, M.coat, 0, 0.06, 0, chest);
  waist.scale.z = 0.68;
  const ribcage = cyl(0.225, 0.152, 0.36, 14, M.coat, 0, 0.40, 0, chest);
  ribcage.scale.z = 0.66;
  // shirt showing at the collar opening
  const shirtV = box(0.048, 0.11, 0.028, M.shirt, 0, 0.505, -0.134, chest);
  shirtV.rotation.x = -0.06;
  // deltoids
  for(const side of [-1,1]){
    ball(0.108, M.coat, chest, side*0.210, 0.495, 0, 1.0, 0.90, 1.0);
  }
  // collar and jacket front
  const collar = cyl(0.092, 0.120, 0.10, 12, M.coat2, 0, 0.605, 0, chest);
  collar.scale.z = 0.84;
  const lapelL = box(0.062, 0.215, 0.028, M.coat2, -0.048, 0.46, -0.136, chest); lapelL.rotation.z = 0.12;
  const lapelR = box(0.062, 0.215, 0.028, M.coat2,  0.048, 0.46, -0.136, chest); lapelR.rotation.z = -0.12;
  box(0.022, 0.40, 0.018, M.coat2, 0, 0.30, -0.142, chest);    // zip placket
  // chest pockets with flaps
  for(const side of [-1,1]){
    box(0.095, 0.085, 0.022, M.coat2, side*0.115, 0.17, -0.128, chest);
    box(0.100, 0.026, 0.028, M.coat2, side*0.115, 0.222, -0.128, chest);
  }
  // shoulder seams, so the sleeve is not glued on
  for(const side of [-1,1]) box(0.02, 0.30, 0.16, M.coat2, side*0.205, 0.36, 0, chest);
  // pack on the back, with a bedroll strapped across it
  const pack = box(0.255, 0.30, 0.145, M.coat2, 0, 0.34, 0.190, chest);
  box(0.235, 0.075, 0.055, M.strap, 0, 0.50, 0.20, chest);
  const roll = cyl(0.062, 0.062, 0.30, 10, M.strap, 0, 0.16, 0.215, chest);
  roll.rotation.z = Math.PI/2;
  for(const side of [-1,1]){                                  // shoulder straps
    const st = box(0.045, 0.34, 0.028, M.strap, side*0.115, 0.40, -0.128, chest);
    st.rotation.x = -0.10;
  }

  // ---- neck and head
  const neck = new THREE.Group(); neck.position.y = 0.55; chest.add(neck);
  cyl(0.056, 0.070, 0.10, 12, M.skin, 0, 0.03, 0, neck);
  const head = new THREE.Group(); head.position.y = 0.135; neck.add(head);
  // skull: a sphere, taller than wide and a little deeper than wide, with a jaw under it
  const skull = ball(0.098, M.skin, head, 0, 0.022, 0, 1.0, 1.10, 1.04);
  const jaw = ball(0.078, M.skin, head, 0, -0.055, -0.012, 0.95, 0.78, 0.98);
  const chin = ball(0.045, M.skin, head, 0, -0.082, -0.052, 1.1, 0.8, 0.9);
  // brow ridge and cheekbones
  box(0.132, 0.026, 0.030, M.skin, 0, 0.055, -0.082, head).rotation.x = -0.12;
  for(const side of [-1,1]) ball(0.030, M.skin, head, side*0.052, -0.012, -0.070, 1.0, 0.7, 0.8);
  // eyes: socket shadow, white, iris
  for(const side of [-1,1]){
    ball(0.017, M.skin, head, side*0.037, 0.022, -0.082, 1.0, 0.72, 0.45);     // socket
    const w = ball(0.0115, M.eyeW, head, side*0.037, 0.022, -0.092, 1.0, 0.80, 0.55);
    ball(0.0060, M.eyeD, head, side*0.037, 0.022, -0.099, 1.0, 1.0, 0.55);
    // brow hair
    const br = box(0.042, 0.010, 0.013, M.hair, side*0.042, 0.046, -0.090, head);
    br.rotation.z = side*0.12;
  }
  // nose: bridge and tip
  const bridge = box(0.026, 0.058, 0.030, M.skin, 0, 0.008, -0.088, head); bridge.rotation.x = 0.10;
  ball(0.021, M.skin, head, 0, -0.020, -0.100, 1.0, 0.9, 1.0);
  // mouth and a little stubble shadow
  box(0.046, 0.010, 0.012, new THREE.MeshStandardMaterial({color:0x6b4436, roughness:0.85}), 0, -0.048, -0.093, head);
  box(0.062, 0.030, 0.016, new THREE.MeshStandardMaterial({color:0x8a6244, roughness:0.95, transparent:true, opacity:0.55}), 0, -0.070, -0.086, head);
  // ears
  for(const side of [-1,1]) ball(0.026, M.skin, head, side*0.098, 0.010, 0.004, 0.55, 1.0, 0.85);
  // hair over the back and sides of the skull
  const hair = mesh(new THREE.SphereGeometry(0.104, 16, 12, 0, Math.PI*2, 0, Math.PI*0.62), M.hair, head, 0, 0.020, 0.006);
  hair.scale.set(1.02, 1.12, 1.06);
  const hairBack = ball(0.092, M.hair, head, 0, 0.010, 0.030, 1.0, 1.0, 0.9);
  // cap: crown and brim
  const crown = mesh(new THREE.SphereGeometry(0.101, 16, 10, 0, Math.PI*2, 0, Math.PI*0.50), M.coat2, head, 0, 0.058, 0.004);
  crown.scale.set(1.03, 0.86, 1.06);
  const brim = box(0.176, 0.016, 0.072, M.coat2, 0, 0.068, -0.112, head);
  brim.rotation.x = -0.16;

  // ---- arms: shoulder pivot at the top of the chest, elbow 0.30 below it
  const arms = {};
  for(const side of [-1, 1]){
    const sh = new THREE.Group();
    sh.position.set(side*0.240, 0.45, 0);
    chest.add(sh);
    // the sleeve runs UP into the deltoid and DOWN past the elbow: two capsules that
    // only touch read as separate pieces at gameplay distance
    limb(0.064, 0.35, M.coat, sh, 0, -0.125, 0);                // upper arm, +0.05 into the shoulder
    const el = new THREE.Group(); el.position.y = -0.30; sh.add(el);
    ball(0.058, M.coat, el, 0, 0.004, 0);                        // elbow
    limb(0.053, 0.33, M.coat, el, 0, -0.125, 0);                 // forearm, +0.04 above the joint
    cyl(0.055, 0.049, 0.050, 12, M.coat2, 0, -0.262, 0, el);     // cuff
    // hand: a rounded mitt with a thumb, not a brick
    const hand = ball(0.048, M.glove, el, 0, -0.312, -0.006, 0.85, 1.05, 1.15);
    ball(0.020, M.glove, el, side*-0.038, -0.298, -0.020, 0.9, 1.0, 0.9);
    arms[side<0?'l':'r'] = {sh:sh, el:el, hand:hand};
  }

  // ---- legs: hip pivot, knee 0.40 down, ankle 0.36 below that
  const legs = {};
  for(const side of [-1, 1]){
    const hp = new THREE.Group();
    hp.position.set(side*0.105, -0.04, 0);
    hips.add(hp);
    ball(0.104, M.pants, hp, 0, 0.01, 0);                        // hip, buried in the pelvis
    limb(0.101, 0.45, M.pants, hp, 0, -0.175, 0);                // thigh, +0.05 into the hip
    const kn = new THREE.Group(); kn.position.y = -0.40; hp.add(kn);
    ball(0.078, M.pants, kn, 0, 0.005, 0);
    box(0.09, 0.09, 0.03, M.coat2, 0, -0.02, -0.068, kn);        // knee patch
    limb(0.076, 0.41, M.pants, kn, 0, -0.155, 0);                // shin, +0.05 above the knee
    const ft = new THREE.Group(); ft.position.y = -0.36; kn.add(ft);
    // boot: shaft, foot, sole, toe cap and laces
    cyl(0.082, 0.088, 0.13, 12, M.boot, 0, 0.035, 0, ft);
    box(0.105, 0.075, 0.205, M.boot, 0, -0.030, -0.045, ft);
    box(0.112, 0.028, 0.255, new THREE.MeshStandardMaterial({color:0x241f19, roughness:0.9}), 0, -0.070, -0.055, ft);
    box(0.098, 0.048, 0.062, M.boot, 0, -0.038, -0.150, ft);
    for(let i=0;i<3;i++) box(0.070, 0.008, 0.010, M.strap, 0, -0.010+i*0.020, -0.108, ft);
    legs[side<0?'l':'r'] = {hip:hp, knee:kn, foot:ft};
  }

  // ---- the rifle
  const rifle = new THREE.Group();
  rifle.position.set(0.055, 0.09, -0.30);
  rifle.rotation.set(-0.13, 0.34, 0.10);
  chest.add(rifle);
  box(0.055, 0.085, 0.28, M.wood, 0, -0.02, 0.20, rifle);
  box(0.065, 0.10, 0.34, M.metal, 0, 0.00, -0.04, rifle);
  const barrel = cyl(0.021, 0.021, 0.56, 8, M.metal, 0, 0.02, -0.48, rifle);
  barrel.rotation.x = Math.PI/2;
  box(0.045, 0.13, 0.07, M.metal, 0, -0.09, 0.02, rifle);
  const scope = cyl(0.028, 0.028, 0.20, 8, M.metal, 0, 0.10, -0.06, rifle);
  scope.rotation.x = Math.PI/2;
  box(0.03, 0.05, 0.06, M.metal, 0, 0.06, 0.02, rifle);

  arms.r.sh.rotation.set(0,0,0); arms.r.el.rotation.set(0,0,0);
  arms.l.sh.rotation.set(0,0,0); arms.l.el.rotation.set(0,0,0);

  CHR.root = root; CHR.body = body; CHR.hips = hips; CHR.chest = chest;
  CHR.head = head; CHR.arms = arms; CHR.legs = legs; CHR.rifle = rifle;
  CHR.rest = { r:{sh:[0,0,0], el:[0,0,0]}, l:{sh:[0,0,0], el:[0,0,0]} };
  scene.add(root);
  return root;
}

// stride: one cycle is two steps, and the planted foot sweeps backwards at exactly
// the body speed, so the feet do not skate. The cycle rate is tied to speed.
const CHR_LEG = 0.76, CHR_THIGH = 0.40, CHR_SHIN = 0.36;
const CHR_AMP = 0.72;            // hip swing, radians
const CHR_STANCE = 0.5;          // fraction of the cycle one foot is planted
function charCycleOmega(spd){
  const step = 2*CHR_LEG*Math.sin(CHR_AMP);
  return Math.PI*spd/step;       // two steps per cycle
}
// +1 at heel strike, -1 at toe off. The stance half is linear, so the planted
// foot travels at a constant speed; the swing half eases the foot forward again.
function _strideShape(u){
  u -= Math.floor(u);
  if(u < CHR_STANCE) return 1 - 2*u/CHR_STANCE;
  const k = (u - CHR_STANCE)/(1 - CHR_STANCE);
  return -1 + 2*(k*k*(3-2*k));
}
function _swingLift(u){
  u -= Math.floor(u);
  if(u < CHR_STANCE) return 0;
  return Math.sin(Math.PI*(u - CHR_STANCE)/(1 - CHR_STANCE));
}

function updateCharacter(dt, moving, spd){
  if(!CHR.root) return;
  CHR.t += dt;
  CHR.aim = CHR.aimTarget;
  if(CHR.vox){
    // clips instead of a procedural cycle: idle, walk, run, and Gun_Shoot held on its last
    // frame while aiming, replayed from the top when a shot goes off
    const aimT = CHR.aim || 0;
    const rec = (typeof WPN !== 'undefined') ? WPN.recoil : 0;
    const want = CHR.freezeClip || (aimT > 0.35 ? 'shoot' : (moving ? ((spd||0) > 3.4 ? 'run' : 'walk') : 'idle'));
    if(want !== CHR._clip){
      CHR._clip = want;
      if(want === 'shoot') CHR.anim.play('shoot', {loop:false, clamp:true, time:0});
      else CHR.anim.play(want, {loop:true, fade:0.12});
    }
    if(rec > 0.05 && !(CHR._lastRec > 0.05) && CHR._clip === 'shoot'){
      CHR.anim.play('shoot', {loop:false, clamp:true, time:0});
    }
    CHR._lastRec = rec;
    if(CHR.decal){
      const yw = CHR.root.rotation.y, dx = 0.26, dz = -0.20;
      CHR.decal.position.set(dx*Math.cos(yw) - dz*Math.sin(yw), 0.035, dx*Math.sin(yw) + dz*Math.cos(yw));
    }
    return;
  }
  const targetWalk = moving? 1 : 0;
  CHR.walk += (targetWalk - CHR.walk) * Math.min(1, dt*9);
  if(moving) CHR.phase += dt * charCycleOmega(spd);
  if(CHR.freeze != null){ CHR.phase = CHR.freeze; CHR.walk = 1; }   // debug: hold a pose
  const p = CHR.phase, a = CHR.walk;
  const TWO_PI = Math.PI*2;
  const uL = p/TWO_PI, uR = uL + 0.5;
  const sL = _strideShape(uL), sR = _strideShape(uR);
  const thighL = CHR_AMP*sL*a, thighR = CHR_AMP*sR*a;
  const bendL = (0.08 + 0.85*_swingLift(uL))*a;
  const bendR = (0.08 + 0.85*_swingLift(uR))*a;

  // legs: hips swing, knees fold through the swing, soles stay flat to the ground
  CHR.legs.l.hip.rotation.x  = thighL;
  CHR.legs.r.hip.rotation.x  = thighR;
  CHR.legs.l.knee.rotation.x = -bendL;
  CHR.legs.r.knee.rotation.x = -bendR;
  CHR.legs.l.foot.rotation.x = -(thighL - bendL)*0.92;
  CHR.legs.r.foot.rotation.x = -(thighR - bendR)*0.92;

  // hips and shoulders counter-rotate
  CHR.hips.rotation.y  =  0.10*sL*a;
  CHR.chest.rotation.y = -0.15*sL*a;
  CHR.chest.rotation.x =  0.02*Math.sin(CHR.t*1.5)*(1-a);      // breathing, idle only

  // the rifle side stays planted, the other arm swings against the left leg
  const R = CHR.rest.r, L = CHR.rest.l;
  CHR.arms.r.sh.rotation.set(R.sh[0], R.sh[1], R.sh[2]);
  CHR.arms.r.el.rotation.set(R.el[0], R.el[1], R.el[2]);
  // while walking the free arm hangs and swings; it must never rise past the shoulder,
  // so it blends from the rifle rest pose to a hanging arm and stays under chest height
  const swing = -0.30 - 0.24*sL;                        // radians from vertical, always negative = forward
  CHR.arms.l.sh.rotation.set(L.sh[0]*(1-a) + swing*a, L.sh[1]*(1-a), L.sh[2]*(1-a) + (L.sh[2]*0.45)*a);
  CHR.arms.l.el.rotation.set(L.el[0]*(1-a) + (-0.38 - 0.26*Math.max(0,-sL))*a, L.el[1], L.el[2]);

  // head steadies against the shoulders
  CHR.head.rotation.y = -CHR.chest.rotation.y*0.7;

  // keep the contact decal on the ground under him, leaning the way the sun throws
  if(CHR.decal){
    const yw = CHR.root.rotation.y, dx = 0.26, dz = -0.20;
    CHR.decal.position.set(dx*Math.cos(yw) - dz*Math.sin(yw), 0.035, dx*Math.sin(yw) + dz*Math.cos(yw));
  }

  // pelvis drops as the planted leg reaches out, so the feet stay on the ground
  const stanceShape = (uL - Math.floor(uL)) < CHR_STANCE ? sL : sR;
  const bob = -CHR_LEG*(1 - Math.cos(CHR_AMP*Math.abs(stanceShape)))*a;
  CHR.body.position.y = bob + 0.006*Math.sin(CHR.t*1.5)*(1-a);

  // aiming blends over the walk pose
  CHR.aim = CHR.aimTarget;   // WPN.aim already smooths; a second lag left the pose stuck half-way
  const recNow = (typeof WPN !== 'undefined') ? WPN.recoil : 0;
  if(CHR.aim > 0.002 || recNow > 0.01) applyAimPose(CHR.aim);

}

// debug only: paint every character mesh flat black, for the 20 m silhouette test
const _silMat = new THREE.MeshBasicMaterial({color:0x000000});
function charSilhouette(on){
  if(!CHR.root) return;
  CHR.root.traverse(o=>{
    if(!o.isMesh) return;
    if(on){ if(!o.userData._mat) o.userData._mat = o.material; o.material = _silMat; }
    else if(o.userData._mat){ o.material = o.userData._mat; }
  });
}


// two-bone solve: put the hand on a chest-local target, return the shoulder euler and
// the elbow bend. l1 = upper arm, l2 = forearm (shoulder group to hand centre).
const _ikU = new THREE.Vector3(0,-1,0);
function _solveArm(S, T, l1, l2){
  const v = new THREE.Vector3().subVectors(T, S);
  let d = v.length(); const maxD = (l1+l2)*0.985;
  if(d > maxD){ v.multiplyScalar(maxD/d); d = maxD; }
  if(d < 0.02) d = 0.02;
  const dir = v.clone().normalize();
  const cosEl = (l1*l1 + l2*l2 - d*d)/(2*l1*l2);
  const beta = Math.PI - Math.acos(Math.max(-1, Math.min(1, cosEl)));
  const qEl = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0), -beta);
  const fore = _ikU.clone().applyQuaternion(qEl);
  const w = _ikU.clone().multiplyScalar(l1).add(fore.multiplyScalar(l2)).normalize();
  const qSh = new THREE.Quaternion().setFromUnitVectors(w, dir);
  const e = new THREE.Euler().setFromQuaternion(qSh, 'XYZ');
  return {sh:[e.x, e.y, e.z], el:[-beta, 0, 0]};
}

// where both hands go on the aimed rifle, in chest-local space
function _aimArmAngles(){
  const pos = new THREE.Vector3(0.17, 0.44, -0.16);
  const rot = new THREE.Euler(0.0, 0.05, 0.0);
  const q = new THREE.Quaternion().setFromEuler(rot);
  const grip = new THREE.Vector3(0, -0.05, 0.06).applyQuaternion(q).add(pos);      // rear hand
  const guard = new THREE.Vector3(0, -0.05, -0.34).applyQuaternion(q).add(pos);    // front hand
  const SR = new THREE.Vector3( 0.240, 0.45, 0), SL = new THREE.Vector3(-0.240, 0.45, 0);
  return {r:_solveArm(SR, grip, 0.30, 0.31), l:_solveArm(SL, guard, 0.30, 0.31), grip, guard};
}

// aim pose: the rifle comes up to the shoulder and both hands stay on it. Blended
// from the walking pose by CHR.aim, and the rifle kicks back with the recoil.
function _l3(o, a, b, t){
  o.set(a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t);
}
function applyAimPose(t){
  if(!CHR.rifle) return;
  if(CHR.vox) return;             // the Gun_Shoot clip owns the aim pose
  const rec = (typeof WPN !== 'undefined') ? WPN.recoil : 0;
  _l3(CHR.rifle.position, [0.04,0.26,-0.12], [0.17,0.44,-0.16], t);
  _l3(CHR.rifle.rotation, [0.10,1.06,-0.12], [0.0,0.05,0.0], t);
  CHR.rifle.position.z += 0.07*rec;
  CHR.rifle.rotation.x -= 0.30*rec;
  if(t <= 0.002) return;
  const R = CHR.rest.r, L = CHR.rest.l;
  CHR.chest.rotation.y = CHR.chest.rotation.y*(1-t) - 0.10*t;
  CHR.head.rotation.x = 0.12*t;
  CHR.head.rotation.y = CHR.head.rotation.y*(1-t) + 0.05*t;
  if(!CHR.aimArms) CHR.aimArms = _aimArmAngles();
  const A = CHR.aimArms;
  _l3(CHR.arms.r.sh.rotation, R.sh, A.r.sh, t);
  _l3(CHR.arms.r.el.rotation, R.el, A.r.el, t);
  _l3(CHR.arms.l.sh.rotation, L.sh, A.l.sh, t);
  _l3(CHR.arms.l.el.rotation, L.el, A.l.el, t);
}


// ---------- player + input ----------
const player = {
  x: SPAWN.x, z: SPAWN.z, y: 0,
  hp: 100, hpMax: 100, dead: false, deadT: 0,
  yaw: 0, pitch: -0.05,
  vy: 0, onGround: true,
  eye: 1.62, radius: 0.42,
  speed: 3.8, sprint: 6.8, bob: 0
};
// face the tree line from the spawn, not the cave: the meadow and the forest edge are
// the best thing in the world and they are what he should open his eyes on
player.yaw = 0;   // facing the meadow and the tree line, with the herd in front of him

const keys = {};
const joy = { active:false, id:-1, ox:0, oy:0, x:0, y:0 };
const look = { active:false, id:-1, lx:0, ly:0 };
let jumpPressed = false;

function setupInput(dom){
  const el = dom;
  const wid = ()=> el.clientWidth || window.innerWidth;

  // ---- TOUCH IS THE PRIMARY PATH, NOT POINTER EVENTS ----
  // On a real phone this game was dead to the touch: the hunter would not walk, would not
  // fire, and the camera swung on its own. Pointer events are the wrong base for this:
  // a mobile browser cancels the first pointer the moment a second finger lands (iOS Safari
  // in particular), a pointerId can change under a finger that never moved, and pointerleave
  // fires for a touch that is still down. Any of those leaves joy.active stuck true, and a
  // stuck walk finger makes every later left-hand touch fall through to the look branch - so
  // dragging to walk turns the camera and the hunter never moves again.
  // Touch events carry a stable identifier for the life of the finger, so they cannot get
  // stuck. Pointer events stay for a mouse on a desktop, and are ignored once a touch has
  // been seen on this page.
  const TOUCH = { seen:false, live:new Set() };
  window.__touchState = TOUCH;

  function startWalk(id, x, y){
    joy.active = true; joy.id = id; joy.ox = x; joy.oy = y; joy.x = 0; joy.y = 0;
    showJoy(true, x, y, 0, 0);
  }
  function endWalk(){ joy.active = false; joy.id = -1; joy.x = 0; joy.y = 0; showJoy(false); }
  function startLook(id, x, y){ look.active = true; look.id = id; look.lx = x; look.ly = y; look.acc = 0; }
  function endLook(){ look.active = false; look.id = -1; }

  function dragWalk(x, y){
    const R = 62;
    let dx = x - joy.ox, dy = y - joy.oy;
    const d = Math.hypot(dx, dy);
    if(d > R){ dx *= R/d; dy *= R/d; }
    joy.x = dx/R; joy.y = dy/R;
    showJoy(true, joy.ox, joy.oy, dx, dy);
  }
  function dragLook(x, y){
    const dx = x - look.lx, dy = y - look.ly;
    look.lx = x; look.ly = y;
    // a tap or a jitter must not move the view: this is the "camera swings on its own"
    look.acc = (look.acc || 0) + Math.abs(dx) + Math.abs(dy);
    if(look.acc < 3) return;
    const sens = 0.0042;
    player.yaw   -= dx*sens;
    player.pitch -= dy*sens;
    player.pitch = Math.max(-1.2, Math.min(1.2, player.pitch));
  }

  function tStart(e){
    TOUCH.seen = true;
    for(const t of e.changedTouches){
      TOUCH.live.add(t.identifier);
      if(t.clientX < wid()*0.45){ if(!joy.active) startWalk(t.identifier, t.clientX, t.clientY); }
      else if(!look.active) startLook(t.identifier, t.clientX, t.clientY);
    }
    if(e.cancelable) e.preventDefault();
  }
  function tMove(e){
    for(const t of e.changedTouches){
      if(joy.active && t.identifier === joy.id) dragWalk(t.clientX, t.clientY);
      else if(look.active && t.identifier === look.id) dragLook(t.clientX, t.clientY);
    }
    if(e.cancelable) e.preventDefault();
  }
  function tEnd(e){
    for(const t of e.changedTouches){
      TOUCH.live.delete(t.identifier);
      if(joy.active && t.identifier === joy.id) endWalk();
      if(look.active && t.identifier === look.id) endLook();
    }
    if(e.cancelable) e.preventDefault();
  }
  el.addEventListener('touchstart',  tStart, {passive:false});
  el.addEventListener('touchmove',   tMove,  {passive:false});
  el.addEventListener('touchend',    tEnd,   {passive:false});
  el.addEventListener('touchcancel', tEnd,   {passive:false});

  // ---- pointer path: a mouse on a desktop only ----
  function pDown(e){
    if(TOUCH.seen || e.pointerType !== 'mouse' || e.button !== 0) return;
    if(e.clientX < wid()*0.45){ if(!joy.active) startWalk(e.pointerId, e.clientX, e.clientY); }
    else if(!look.active) startLook(e.pointerId, e.clientX, e.clientY);
  }
  function pMove(e){
    if(TOUCH.seen || e.pointerType !== 'mouse') return;
    if(joy.active && e.pointerId === joy.id) dragWalk(e.clientX, e.clientY);
    else if(look.active && e.pointerId === look.id) dragLook(e.clientX, e.clientY);
  }
  function pUp(e){
    if(TOUCH.seen || e.pointerType !== 'mouse') return;
    if(joy.active && e.pointerId === joy.id) endWalk();
    if(look.active && e.pointerId === look.id) endLook();
  }
  el.addEventListener('pointerdown', pDown);
  el.addEventListener('pointermove', pMove);
  el.addEventListener('pointerup', pUp);
  el.addEventListener('pointercancel', pUp);

  // self-heal: if a finger is gone from the live set but a control still thinks it owns it,
  // release that control. One frame of bad state, never a dead game.
  window.__inputHeal = function(){
    if(!TOUCH.seen) return;
    if(joy.active && !TOUCH.live.has(joy.id)) endWalk();
    if(look.active && !TOUCH.live.has(look.id)) endLook();
  };

  window.addEventListener('keydown', e=>{ keys[e.code]=true; if(e.code==='Space') jumpPressed=true; });
  window.addEventListener('keyup', e=>{ keys[e.code]=false; });
  // a phone that loses focus (a notification, a call) must not leave a control held
  window.addEventListener('blur', ()=>{ for(const k in keys) keys[k]=false; TOUCH.live.clear(); if(window.__inputHeal) window.__inputHeal(); });
  document.addEventListener('visibilitychange', ()=>{ if(document.hidden){ for(const k in keys) keys[k]=false; TOUCH.live.clear(); if(window.__inputHeal) window.__inputHeal(); } });

  bindPress(document.getElementById('jumpBtn'), ()=>{ jumpPressed = true; });
}

// one press binding for the on-screen buttons, touch first: a button has to fire even when
// another finger is already dragging on the canvas
function bindPress(el, onDown, onUp){
  if(!el) return;
  let last = -1e9;
  function down(e){
    if(e.cancelable) e.preventDefault();
    e.stopPropagation();
    const now = (typeof performance!=='undefined') ? performance.now() : Date.now();
    if(now - last < 70) return;      // the touchstart and the pointerdown of the same tap
    last = now;
    if(onDown) onDown();
  }
  el.addEventListener('touchstart', down, {passive:false});
  el.addEventListener('pointerdown', e=>{ if(!(window.__touchState && window.__touchState.seen)) down(e); });
  if(onUp){
    function up(e){ e.stopPropagation(); onUp(); }
    el.addEventListener('touchend', up);
    el.addEventListener('touchcancel', up);
    el.addEventListener('pointerup', e=>{ if(!(window.__touchState && window.__touchState.seen)) up(e); });
    el.addEventListener('pointercancel', e=>{ if(!(window.__touchState && window.__touchState.seen)) up(e); });
  }
}

// joystick visuals
const joyEl=()=>document.getElementById('joy');
const knobEl=()=>document.getElementById('knob');
function showJoy(on, ox, oy, dx, dy){
  const j=joyEl(), k=knobEl();
  if(!j) return;
  j.style.display = on? 'block':'none';
  if(on){
    j.style.left=(ox-64)+'px'; j.style.top=(oy-64)+'px';
    k.style.left=(ox-30+dx)+'px'; k.style.top=(oy-30+dy)+'px';
  }
}

function blockedAt(x,z){
  // the sea is the edge of the world: knee-deep is as far as you go
  if(terrainHeight(x,z) < SEA_Y + 0.35) return true;
  for(let i=0;i<COLLIDERS.length;i++){
    const c=COLLIDERS[i];
    const dx=x-c.x, dz=z-c.z;
    if(dx*dx+dz*dz < (c.r+player.radius)*(c.r+player.radius)) return true;
  }
  if(caveBlocked(x,z)) return true;
  if(Math.abs(x)>HALF-2 || Math.abs(z)>HALF-2) return true;
  return false;
}

// the collider in the way at a point, nearest centre first: used only by the slide
function nearestBlocker(x, z){
  let best = null, bd = 1e9;
  for(let i=0;i<COLLIDERS.length;i++){
    const c = COLLIDERS[i];
    const dx = x-c.x, dz = z-c.z;
    const rr = c.r + player.radius;
    if(dx*dx + dz*dz < rr*rr){
      const d = dx*dx + dz*dz;
      if(d < bd){ bd = d; best = c; }
    }
  }
  return best;
}

function updatePlayer(dt){
  if(window.__inputHeal) window.__inputHeal();   // a finger that vanished must not hold a control
  // input vector
  let ix=0, iz=0;
  if(keys['KeyW']||keys['ArrowUp']) iz-=1;
  if(keys['KeyS']||keys['ArrowDown']) iz+=1;
  if(keys['KeyA']||keys['ArrowLeft']) ix-=1;
  if(keys['KeyD']||keys['ArrowRight']) ix+=1;
  if(joy.active){ ix+=joy.x; iz+=joy.y; }
  if(player.dead){ ix=0; iz=0; jumpPressed=false; }     // down means down: no walking, no jumping
  const mag=Math.hypot(ix,iz);
  if(mag>1){ ix/=mag; iz/=mag; }
  const moving = mag>0.08;

  const running = keys['ShiftLeft']||keys['ShiftRight']||(joy.active && Math.hypot(joy.x,joy.y)>0.92);
  let spd = running? player.sprint : player.speed;

  // wading slows you down
  const ri = riverInfo(player.x, player.z);
  const inWater = ri.d < ri.hw;
  if(inWater) spd *= 0.62;
  const aimK = (typeof WPN !== 'undefined') ? WPN.aim : 0;
  if(aimK > 0.01) spd *= (1 - 0.55*aimK);

  const sinY=Math.sin(player.yaw), cosY=Math.cos(player.yaw);
  const wx = ( ix*cosY - iz*sinY );
  const wz = ( ix*sinY + iz*cosY ) * -1;
  // note: forward (-z in local) mapped through yaw
  const fx = -Math.sin(player.yaw), fz = -Math.cos(player.yaw);
  const rx =  Math.cos(player.yaw), rz = -Math.sin(player.yaw);
  let mx = (fx*(-iz) + rx*ix);
  let mz = (fz*(-iz) + rz*ix);
  const ml=Math.hypot(mx,mz);
  if(ml>0){ mx/=ml; mz/=ml; }

  if(moving){
    const nx = player.x + mx*spd*dt;
    const nz = player.z + mz*spd*dt;
    let movedX = false, movedZ = false;
    if(!blockedAt(nx, player.z)){ player.x = nx; movedX = true; }
    if(!blockedAt(player.x, nz)){ player.z = nz; movedZ = true; }
    // NEARLY HEAD-ON AT A TRUNK. Blocking each axis on its own is right when one axis is free:
    // that is what slides him round a tree he approaches at an angle. Walk almost straight at the
    // trunk, though, and both axes are blocked on the same frame, so he stops dead and the tree
    // feels like a wall. Measured: at a 0.35 m aim offset he held 0.87 m from the trunk for five
    // seconds without moving a centimetre. So when neither axis can move, project the intended
    // movement onto the tangent of the blocker's contact normal and take that: the small sideways
    // component survives and he rounds the trunk over a second or two instead of sticking.
    if(!movedX && !movedZ){
      const c = nearestBlocker(nx, nz);
      if(c){
        const dx = player.x - c.x, dz = player.z - c.z;
        const L = Math.hypot(dx, dz) || 1;
        const tx = -dz/L, tz = dx/L;              // tangent to the contact normal
        const along = mx*tx + mz*tz;
        // 0.12, not 0: dead-on, the tangential component is only numerical noise, and a player who
        // walks straight at a trunk should stop against it rather than drift round it. The measured
        // dead-on case stops at 0.81 m, which is trunk plus player radius, and stays there.
        if(Math.abs(along) > 0.12){
          const sx = player.x + tx*along*spd*dt;
          const sz = player.z + tz*along*spd*dt;
          if(!blockedAt(sx, sz)){ player.x = sx; player.z = sz; }
        }
      }
    }
    player.bob += dt*spd*1.6;
  } else {
    player.bob += dt*2.0;
  }

  // vertical: ground follow + jump + gravity
  const ground = (typeof voxGround === 'function') ? voxGround(player.x, player.z) : terrainHeight(player.x, player.z);
  if(jumpPressed && player.onGround && !player.dead){
    player.vy = 6.4; player.onGround=false;
  }
  jumpPressed=false;
  player.vy -= 21*dt;
  player.y += player.vy*dt;
  if(player.y <= ground){
    player.y = ground; player.vy = 0; player.onGround = true;
  }
  if(player.y > ground + 0.02) player.onGround = false;

  // the body follows the player state
  if(CHR.root){
    CHR.root.position.set(player.x, player.y, player.z);
    CHR.root.rotation.y = player.yaw;
    // a downed body lies on the ground instead of standing there like a post
    CHR.root.rotation.z = player.dead ? Math.min(1.45, (player.deadT || 0)*2.4) : 0;
    updateCharacter(dt, moving, spd);
  }

  // third person: behind and above the shoulder, close enough that the body fills
  // about a third of the frame height
  if(window.__freeCam) return;
  const cp=Math.cos(player.pitch);
  const vx=-Math.sin(player.yaw)*cp, vy=Math.sin(player.pitch), vz=-Math.cos(player.yaw)*cp;
  const sx=Math.cos(player.yaw), sz=-Math.sin(player.yaw);
  const DIST=3.15 - 1.20*aimK, SHOULDER=0.56 - 0.14*aimK, HEIGHT=1.60 - 0.10*aimK;
  let cx = player.x - vx*DIST + sx*SHOULDER;
  let cz = player.z - vz*DIST + sz*SHOULDER;
  let cy = player.y + HEIGHT - vy*DIST;
  // ---- CAMERA COLLISION ----
  // The old pull-in only shortened the boom along the line from the head to the seat. When he
  // stands against a trunk that collapses the lens onto the back of his head, a few centimetres
  // from bark, and the frame fills with the inside of the wood - which is exactly what he saw
  // on his phone. It also clamped to the smooth landform height instead of the blocky voxel
  // ground, so a one-metre step could swallow the lens.
  // Now: the seat is tested against trunk cylinders and the voxel ground; if the line is not
  // clear the camera swings around him at the same distance before it ever comes closer.
  const VG = (typeof voxGround === 'function') ? voxGround : terrainHeight;
  const hx = player.x, hy = player.y + 1.45, hz = player.z;
  const LENS = 0.78;                      // a trunk's voxel corners reach 1.41x its collider radius,
                                          // and at 0.4 m of clearance bark still filled the frame
  // the terrain test is the LOCAL MAXIMUM of the voxel ground, not the height under the point:
  // the lens sitting in a notch beside a one-metre wall is still a wall across half the frame
  // the surface that is actually drawn: the block top of the nearest terrain grid node
  const _dgv = new THREE.Vector3();
  function DG(px, pz){
    if(typeof World !== 'undefined' && World.chunks && World.chunks.size){
      let best = 1e9, fn = null;
      for(const g of World.chunks.values()){
        if(!g) continue;
        g.traverse(o=>{
          if(!o.isMesh || !o.userData || !o.userData.groundFn) return;
          o.getWorldPosition(_dgv);
          const d = Math.hypot(_dgv.x-px, _dgv.z-pz);
          if(d < best){ best = d; fn = o.userData.groundFn; }
        });
      }
      if(fn){ window.__dgHits = (window.__dgHits||0) + 1; return fn(px, pz); }
    }
    window.__dgMiss = (window.__dgMiss||0) + 1;
    return VG(px, pz);
  }
  function groundMax(px, pz){
    let m = DG(px, pz);
    // the chunk meshes are built from a SAMPLED height grid, so voxGround at the point can be
    // below the drawn surface by up to a block. Sample wide and demand real clearance.
    m = Math.max(m, DG(px+1.4, pz), DG(px-1.4, pz), DG(px, pz+1.4), DG(px, pz-1.4),
                    DG(px+1.0, pz+1.0), DG(px-1.0, pz-1.0), DG(px+1.0, pz-1.0), DG(px-1.0, pz+1.0));
    return m;
  }
  // the water surface: a camera under it sees the underside of the river plane, which filled the
  // whole frame with dark water. The segment test cannot catch it when the head is under too.
  function waterTop(px, pz){
    let w = -1e9;
    if(typeof SEA_Y === 'number') w = Math.max(w, SEA_Y);
    if(typeof POND_Y === 'number') w = Math.max(w, POND_Y);
    if(typeof riverInfo === 'function' && typeof riverLevel === 'function'){
      const ri = riverInfo(px, pz);
      // the drawn water is much wider than the channel: a plane skirt spreads over the valley
      if(ri && ri.d < (ri.hw || 0) + 26) w = Math.max(w, riverLevel(ri.t));
    }
    return w;
  }
  function camBlocked(px, py, pz){
    if(py < groundMax(px, pz) + 1.10) return true;
    if(py < waterTop(px, pz) + 0.45) return true;
    for(let i=0;i<COLLIDERS.length;i++){
      const c = COLLIDERS[i];
      // a small radius is a trunk: always in the way. A big radius is a boulder or a bush, and it
      // only matters while the lens is low enough to be inside it - skipping those outright is why
      // a boulder could fill half the frame with the camera reporting clear.
      if(c.r > 0.75){
        const top = DG(c.x, c.z) + Math.max(1.4, c.r*1.5);
        if(py > top + 0.35) continue;
      }
      const dx = px-c.x, dz = pz-c.z, rr = c.r + LENS;
      if(dx*dx + dz*dz < rr*rr) return true;
    }
    return false;
  }
  function camClear(px, py, pz){
    const n = 5;
    for(let i=1;i<=n;i++){
      const t = i/n;
      if(camBlocked(hx+(px-hx)*t, hy+(py-hy)*t, hz+(pz-hz)*t)) return false;
    }
    return true;
  }
  // EXACT TEST, against the tree instances that are actually drawn. The collider circles are
  // approximations: a voxel trunk is a box, so its corners reach 1.41x its radius, and at least
  // one trunk that filled the lens had no collider the analytic test could see at all. This
  // raycasts the real instance geometry for the few batches near the lens, and is only reached
  // when the cheap test cannot rule the seat out.
  const _camRay = new THREE.Raycaster();
  const _camO = new THREE.Vector3(), _camD = new THREE.Vector3();
  function camExactClear(ax, ay, az, bx, by, bz){
    if(typeof World === 'undefined' || !World.chunks || !World.chunks.size) return true;
    _camD.set(bx-ax, by-ay, bz-az);
    const len = _camD.length();
    if(len < 0.05) return true;
    _camD.divideScalar(len);
    _camO.set(ax, ay, az);
    _camRay.set(_camO, _camD);
    _camRay.near = 0.04;
    _camRay.far = len + 0.30;
    // THE WATER IS ONE MESH AND IT FILLS THE LENS IF THE CAMERA DIPS UNDER IT. The river surface
    // runs downhill, so a camera on the bank below a bend can sit under the water plane while it
    // is well above the ground: the whole frame went dark water and I first blamed a trunk.
    const wm = scene.getObjectByName('water');
    if(wm && wm.visible && _camRay.intersectObject(wm, false).length) return false;
    // ONLY THE CHUNK THE LENS IS IN: the merged prop mesh and the terrain mesh are the two things
    // that can fill the frame from a few centimetres away, and both live in that one group.
    let near = null, best = 1e9;
    for(const g of World.chunks.values()){
      if(!g || !g.position) continue;
      const d = Math.hypot(g.position.x-bx, g.position.z-bz);
      if(d < best){ best = d; near = g; }
    }
    if(!near) return true;
    for(const o of near.children){
      if(o.isInstancedMesh){
        if(_camRay.intersectObject(o, false).length) return false;
        continue;
      }
      if(o.isMesh && o.geometry && o.geometry.attributes && o.geometry.attributes.position
         && o.geometry.attributes.position.count > 24){
        if(_camRay.intersectObject(o, false).length) return false;
      }
    }
    return true;
  }
  // THE LENS ITSELF: a boom test only covers the line behind him. What fills the frame is a
  // surface half a metre IN FRONT of the lens, which no boom test can see. So look forward from
  // the camera: if there is geometry within a metre, the shot is a wall and the seat is no good.
  function lensBlocked(px, py, pz, dx, dy, dz){
    if(typeof World === 'undefined' || !World.chunks || !World.chunks.size) return false;
    _camD.set(dx, dy, dz).normalize();
    _camO.set(px, py, pz);
    _camRay.set(_camO, _camD);
    _camRay.near = 0.02;
    _camRay.far = 1.25;
    let checked = 0;
    for(const g of World.chunks.values()){
      if(!g) continue;
      g.getWorldPosition(_dgv);
      if(Math.hypot(_dgv.x-px, _dgv.z-pz) > 20) continue;
      for(const o of g.children){
        if(o.isInstancedMesh){ if(_camRay.intersectObject(o, false).length) return true; continue; }
        if(o.isMesh && o.geometry && o.geometry.attributes && o.geometry.attributes.position
           && o.geometry.attributes.position.count > 24){
          if(_camRay.intersectObject(o, false).length) return true;
        }
      }
      if(++checked >= 2) break;
    }
    return false;
  }
  // ground clamp first, on the blocky surface
  {
    const gh = groundMax(cx, cz) + 1.10;
    if(cy < gh) cy = gh;
  }
  const vdx = vx, vdy = vy, vdz = vz;
  if(!camClear(cx, cy, cz) || !camExactClear(hx, hy, hz, cx, cy, cz)
     || lensBlocked(cx, cy, cz, vdx, vdy, vdz)){
    let done = false;
    // swing round the obstruction, keeping the boom length: the seat is never pulled into a trunk
    for(const a of [0.30,-0.30,0.60,-0.60,0.95,-0.95,1.35,-1.35,1.75,-1.75,2.15,-2.15,2.55,-2.55]){
      const dx = cx-player.x, dz = cz-player.z;
      const ca = Math.cos(a), sa = Math.sin(a);
      const nx = player.x + dx*ca - dz*sa;
      const nz = player.z + dx*sa + dz*ca;
      const ny = Math.max(cy, groundMax(nx, nz) + 1.10);
      if(camClear(nx, ny, nz) && camExactClear(hx, hy, hz, nx, ny, nz)
         && !lensBlocked(nx, ny, nz, vdx, vdy, vdz)){ cx = nx; cy = ny; cz = nz; done = true; break; }
    }
    if(!done){
      // nothing clear at full length: come in, but stop short of his back and lift the lens
      let tMin = 1;
      for(const a of [0, 0.35, -0.35, 0.7, -0.7, 1.2, -1.2, 1.7, -1.7]){
        const dx = cx-player.x, dz = cz-player.z;
        const ca = Math.cos(a), sa = Math.sin(a);
        const nx = player.x + dx*ca - dz*sa, nz = player.z + dz*sa + dz*ca;
        for(let t=1; t>=0.28; t-=0.08){
          const px = hx+(nx-hx)*t, py = hy+(cy-hy)*t, pz = hz+(nz-hz)*t;
          if(camClear(px, py, pz) && camExactClear(hx, hy, hz, px, py, pz)
             && !lensBlocked(px, py, pz, vdx, vdy, vdz)){ tMin = t; cx = px; cy = py; cz = pz; break; }
        }
        if(tMin < 1) break;
      }
    }
  }
  // last resort: the lens never ends up under the water surface
  {
    const wl = waterTop(cx, cz);
    if(cy < wl + 0.45) cy = wl + 0.55;
  }
  camera.position.set(cx, cy, cz);
  // the seat is 3.15 m behind him, but the trunk pull-in and the ground clamp can
  // bring it right up to his back. If it gets inside the body the camera sees the
  // inside of his coat and the frame fills with one flat colour (the "green wall").
  // Keep the whole dressed body at normal range; drop only the body when the lens
  // is too close for it to read as a body. The contact shadow always stays.
  if(typeof CHR !== 'undefined' && CHR.body){
    const dh = Math.hypot(cx - player.x, cz - player.z);
    CHR.body.visible = dh > 1.05;
  }
  const rec = (typeof WPN !== 'undefined') ? WPN.recoil : 0;
  camera.lookAt(cx + vx*10, cy + vy*10 - 0.72 + 0.27*aimK + 0.14*rec, cz + vz*10);
  if(rec > 0.001) camera.position.y += 0.055*rec;
  const wantFov = 72 - 13*aimK;
  if(Math.abs(camera.fov - wantFov) > 0.05){ camera.fov = wantFov; camera.updateProjectionMatrix(); }
}


// ---------- the rifle: aim, fire, marks, magazine ----------
const WPN = {
  aim: 0, aimHeld: false,
  mag: 6, magSize: 6, reloadT: 0, reloadTime: 1.8,
  cool: 0, rate: 0.55,
  recoil: 0, flash: 0,
  marks: [], markLife: 24, markFade: 5,
  shots: 0
};
const _ray = new THREE.Raycaster();
let _flash = null, _hitTargets = null, _impact = null;

// a soft round glow for the flash, generated in code - no external files
function _flashTexture(){
  const N = 32, data = new Uint8Array(N*N*4);
  for(let y=0;y<N;y++) for(let x=0;x<N;x++){
    const dx = (x+0.5)/N*2-1, dy = (y+0.5)/N*2-1;
    const d = Math.min(1, Math.hypot(dx,dy));
    const a = Math.max(0, 1-d);
    const v = Math.pow(a, 1.6);
    const i = (y*N+x)*4;
    data[i]   = 255;
    data[i+1] = 235;
    data[i+2] = 170;
    data[i+3] = Math.round(255*v);
  }
  const tex = new THREE.DataTexture(data, N, N, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

// ---------- shot feedback: puffs of fur, dust and smoke ----------
const FX = { parts:[], tex:null };
function _softTexture(){
  const N = 32, data = new Uint8Array(N*N*4);
  for(let y=0;y<N;y++) for(let x=0;x<N;x++){
    const dx=(x+0.5)/N*2-1, dy=(y+0.5)/N*2-1;
    const a=Math.max(0, 1-Math.min(1, Math.hypot(dx,dy)));
    const i=(y*N+x)*4;
    data[i]=255; data[i+1]=255; data[i+2]=255; data[i+3]=Math.round(255*Math.pow(a,1.4));
  }
  const t=new THREE.DataTexture(data,N,N,THREE.RGBAFormat); t.needsUpdate=true; return t;
}
function setupFX(){
  if(FX.tex) return;
  FX.tex = _softTexture();
  for(let i=0;i<56;i++){
    const s=new THREE.Sprite(new THREE.SpriteMaterial({map:FX.tex, transparent:true, depthWrite:false, opacity:0}));
    s.visible=false; s.renderOrder=3; scene.add(s);
    FX.parts.push({s, life:0, max:1, size:0.1, v:new THREE.Vector3(), grav:-2.4});
  }
}
// a burst of soft blobs: fur off a hit, dust off a fall, smoke off the muzzle
function puff(pos, colour, n, size, life, spread, up){
  if(!FX.tex) setupFX();
  let made=0;
  for(const q of FX.parts){
    if(q.life>0) continue;
    q.s.visible=true;
    q.s.material.color.setHex(colour);
    q.s.material.opacity=0.9;
    q.s.position.copy(pos);
    q.size=size*(0.7+Math.random()*0.7);
    q.s.scale.set(q.size, q.size, 1);
    q.v.set((Math.random()-0.5)*spread, up*(0.5+Math.random()*0.9), (Math.random()-0.5)*spread);
    q.max=q.life=life*(0.7+Math.random()*0.6);
    q.grav=-2.4;
    if(++made>=n) break;
  }
}
function updateFX(dt){
  for(const q of FX.parts){
    if(q.life<=0) continue;
    q.life-=dt;
    if(q.life<=0){ q.s.visible=false; q.s.material.opacity=0; continue; }
    q.v.y += q.grav*dt;
    q.s.position.addScaledVector(q.v, dt);
    const f=q.life/q.max;
    q.s.material.opacity=0.85*Math.min(1, f*2.4);
    const sc=q.size*(1.8-0.8*f);
    q.s.scale.set(sc, sc, 1);
  }
}

function setupWeapons(){
  if(!CHR.rifle) return;
  _flash = new THREE.Sprite(new THREE.SpriteMaterial({
    map:_flashTexture(), color:0xffffff, transparent:true,
    blending:THREE.AdditiveBlending, depthWrite:false, depthTest:false
  }));
  _flash.scale.set(1.45, 1.45, 1);
  _flash.position.set(0, 0.02, -0.90);
  _flash.visible = false;
  CHR.rifle.add(_flash);
  // a real light at the muzzle: without it the flash is a decal on a dark rifle
  const _flashLight = new THREE.PointLight(0xffd8a0, 0, 16, 2);
  _flashLight.position.set(0, 0.04, -0.95);
  CHR.rifle.add(_flashLight);
  window.__flashLight = _flashLight;
  // a brief bright burst exactly where the bullet lands, so a hit reads at range
  _impact = new THREE.Sprite(new THREE.SpriteMaterial({
    map:_flashTexture(), color:0xffe9c4, transparent:true, blending:THREE.AdditiveBlending,
    depthWrite:false, depthTest:false
  }));
  _impact.visible = false; _impact.renderOrder = 4; scene.add(_impact);
  setupFX();

  const aimBtn  = document.getElementById('aimBtn');
  const fireBtn = document.getElementById('fireBtn');
  const relBtn  = document.getElementById('relBtn');
  // buttons go through the shared touch-first binding (04-player.js): a press has to register
  // while another finger is already dragging on the canvas, and a mobile browser must not be
  // able to swallow the tap as a pointer that belongs to the drag
  function press(el, onDown, onUp){
    if(!el) return;
    if(typeof bindPress === 'function'){ bindPress(el, onDown, onUp); return; }
    el.addEventListener('pointerdown', e=>{ e.preventDefault(); e.stopPropagation(); if(onDown) onDown(); });
  }
  press(aimBtn, ()=>{ WPN.aimHeld = true; }, ()=>{ WPN.aimHeld = false; });
  press(fireBtn, ()=>{ fire(); });
  press(relBtn, ()=>{ startReload(); });
  window.addEventListener('keydown', e=>{
    if(e.code==='KeyF') WPN.aimHeld = true;
    if(e.code==='KeyE') startReload();
    if(e.code==='KeyX') fire();
  });
  window.addEventListener('keyup', e=>{ if(e.code==='KeyF') WPN.aimHeld = false; });
  updateAmmoHud();
}

function hitTargets(){
  if(_hitTargets) return _hitTargets;
  // grass and leaf cards are alpha-tested billboards: a bullet goes through them.
  // Without this a blade of grass two metres away stops a shot at a hare eight metres
  // away, and the shot registers on the grass instead of the animal.
  if(typeof GF !== 'undefined' && GF.mesh) GF.mesh.userData.nohit = true;
  World.group.traverse(o=>{
    if(o.isMesh && o.material && (o.material.alphaTest > 0.2 || o.material.transparent)) o.userData.nohit = true;
  });
  _hitTargets = [World.group];
  scene.traverse(o=>{ if(o.name==='cave') _hitTargets.push(o); });
  return _hitTargets;
}

function updateAmmoHud(){
  const el = document.getElementById('ammo');
  if(!el) return;
  if(WPN.reloadT > 0){
    el.textContent = 'RELOADING';
    el.classList.add('reloading');
  } else {
    el.textContent = WPN.mag + ' / ' + WPN.magSize;
    el.classList.toggle('reloading', false);
    el.classList.toggle('empty', WPN.mag === 0);
  }
}

function startReload(){
  if(WPN.reloadT > 0 || WPN.mag === WPN.magSize) return;
  WPN.reloadT = WPN.reloadTime;
  updateAmmoHud();
}

const _aimDir = new THREE.Vector3();
function fire(){
  if(typeof CAMP !== 'undefined' && CAMP.open) return false;      // the camp screen owns the frame
  if(typeof player !== 'undefined' && player.dead) return false;   // the dead do not shoot
  if(WPN.reloadT > 0 || WPN.cool > 0) return false;
  if(WPN.mag <= 0){ startReload(); return false; }
  WPN.mag--; WPN.shots++;
  // fire the crack on the trigger pull, not on the next frame
  if(window.game && window.game.audio && game.audio.shot) game.audio.shot();
  WPN.cool = WPN.rate;
  WPN.recoil = 1;
  WPN.flash = 0.07;
  if(_flash) _flash.visible = true;
  updateAmmoHud();

  if(typeof ANI !== 'undefined'){ ANI.shots++; if(typeof updateScoreHud==='function') updateScoreHud(); }
  _ray.setFromCamera({x:0, y:0}, camera);
  _ray.far = 420;
  // the camera sits above and behind the shoulder and looks 0.72 m low at ten metres, so its
  // axis is about 4 degrees under the direction the player is actually pointing. Firing along
  // the camera made every shot land low and left a tap at a boar missing it. The shot now
  // follows the aim.
  _aimDir.set(-Math.sin(player.yaw)*Math.cos(player.pitch), Math.sin(player.pitch),
              -Math.cos(player.yaw)*Math.cos(player.pitch)).normalize();
  _ray.set(camera.position, _aimDir);
  _ray.far = 420;
  const hits = _ray.intersectObjects(hitTargets(), true);
  let h = null;
  for(const c of hits){ if(c.object && c.object.visible && c.object.material && !c.object.userData.nohit){ h = c; break; } }
  // muzzle smoke drifts off the barrel so the shot reads from the player's camera
  if(_flash){
    const mp = new THREE.Vector3(); _flash.getWorldPosition(mp);
    puff(mp, 0xd9d3c6, 5, 0.11, 0.85, 0.55, 0.55);
  }
  if(typeof animalRayHit === 'function'){
    const _o = camera.position.clone(); const _d = _aimDir.clone();
    const ah = animalRayHit(_o, _d, 420);
    // a hare sits low, so the ground just in front of it is often a few centimetres
    // nearer than its body. Give the animal that margin, or every shot at a hare on
    // uneven ground lands on the dirt in front of it.
    if(ah && (!h || ah.t < h.distance + 0.5)){
      const killed = animalTakeHit(ah.animal, ah.point);
      // fur and dust come off the body where the shot lands
      const fur = ah.animal.kind === 'bear' ? 0x3a2a1c : 0xc9bda4;
      puff(ah.point, fur, killed ? 22 : 15, 0.10, killed ? 0.85 : 0.65, 2.1, 1.0);
      puff(ah.point, 0x8d7f66, 7, 0.06, 1.0, 1.1, 0.4);
      ah.animal.stag = killed ? 0 : 0.36;
      if(_impact){ _impact.position.copy(ah.point); _impact.visible = true; _impact.scale.set(0.55,0.55,1); WPN.impact = 0.14; }
      const hm = document.getElementById('hitmark');
      if(hm){ hm.style.opacity = '1'; WPN.hitT = killed ? 0.26 : 0.18; }
      h = null;
    }
  }
  if(typeof beastRayHit === 'function'){
    const _bo = camera.position.clone(); const _bd = _aimDir.clone();
    // a thumb is not a mouse: a shot that passes near the body counts, at every range
    const bh = beastRayHit(_bo, _bd, 420, 2.5);
    if(bh && (!h || bh.t < h.distance + 2.5)){
      const killed = beastTakeHit(bh.animal, bh.point);
      const fur = bh.animal.kind === 'bear' ? 0x3a2a1c : (bh.animal.kind === 'boar' ? 0x2e2419 : 0xb08a5e);
      puff(bh.point, fur, killed ? 26 : 18, 0.11, killed ? 0.9 : 0.7, 2.2, 1.05);
      puff(bh.point, 0x8d7f66, 8, 0.07, 1.0, 1.2, 0.45);
      if(_impact){ _impact.position.copy(bh.point); _impact.visible = true; _impact.scale.set(0.7,0.7,1); WPN.impact = 0.14; }
      const hm = document.getElementById('hitmark');
      if(hm){ hm.style.opacity = '1'; WPN.hitT = killed ? 0.26 : 0.18; }
      h = null;
    }
  }
  if(typeof animalsHearShot === 'function') animalsHearShot(player.x, player.z);
  if(typeof beastsHearShot === 'function') beastsHearShot(player.x, player.z);
  if(h){
    let n = h.face
      ? h.face.normal.clone().transformDirection(h.object.matrixWorld).normalize()
      : new THREE.Vector3(0,1,0);
    const toCam = camera.position.clone().sub(h.point).normalize();
    if(n.dot(toCam) < 0.55) n = toCam;
    addMark(h.point, n);
  }
  if(WPN.mag === 0) startReload();
  return true;
}

const _markGeo = new THREE.CircleGeometry(0.18, 10);
function addMark(point, normal){
  const mat = new THREE.MeshBasicMaterial({color:0x14100c, transparent:true, opacity:0.88, depthWrite:false,
    polygonOffset:true, polygonOffsetFactor:-6, polygonOffsetUnits:-6});
  const m = new THREE.Mesh(_markGeo, mat);
  m.position.copy(point).addScaledVector(normal, 0.06);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), normal);
  m.renderOrder = 2;
  scene.add(m);
  WPN.marks.push({mesh:m, life:WPN.markLife});
  while(WPN.marks.length > 26){
    const old = WPN.marks.shift();
    scene.remove(old.mesh); old.mesh.material.dispose();
  }
}

function updateWeapons(dt){
  WPN.aim += ((WPN.aimHeld ? 1 : 0) - WPN.aim) * Math.min(1, dt*10);
  CHR.aimTarget = WPN.aim;
  WPN.cool = Math.max(0, WPN.cool - dt);
  WPN.recoil = Math.max(0, WPN.recoil - dt*4.2);
  if(WPN.flash > 0) WPN.flash -= dt;
  if(_flash) _flash.visible = WPN.flash > 0;
  if(window.__flashLight) window.__flashLight.intensity = WPN.flash > 0 ? 3.6 : 0;
  if(WPN.impact > 0){
    WPN.impact -= dt;
    if(_impact){
      const f = Math.max(0, WPN.impact/0.14);
      _impact.scale.set(0.30+0.45*f, 0.30+0.45*f, 1);
      _impact.material.opacity = 0.95*f;
      if(WPN.impact <= 0) _impact.visible = false;
    }
  }
  if(WPN.hitT > 0){
    WPN.hitT -= dt;
    if(WPN.hitT <= 0){ const hm = document.getElementById('hitmark'); if(hm) hm.style.opacity = '0'; }
  }
  updateFX(dt);
  if(WPN.reloadT > 0){
    WPN.reloadT -= dt;
    if(WPN.reloadT <= 0){ WPN.reloadT = 0; WPN.mag = WPN.magSize; }
    updateAmmoHud();
  }
  for(let i=WPN.marks.length-1;i>=0;i--){
    const k = WPN.marks[i];
    k.life -= dt;
    if(k.life <= 0){
      scene.remove(k.mesh); k.mesh.material.dispose();
      WPN.marks.splice(i,1);
    } else if(k.life < WPN.markFade){
      k.mesh.material.opacity = 0.85 * (k.life / WPN.markFade);
    }
  }
  const ch = document.getElementById('crosshair');
  if(ch) ch.style.opacity = (WPN.aim > 0.35) ? '1' : '0';
}


// ---------- the small creatures built from primitives: the hare and the ground bird ----------
// Both are ambient: they are small, they are not quarry, and they are the only animals in
// the game built out of boxes. Every animal you hunt is a scanned rig in 06c-beasts.js.
// The procedural box bear and box deer that used to live here are gone for good: a box
// stand-in for a big animal is worse than no animal at all.
const ANI = {
  list: [], down: 0, shots: 0,
  rabbitHitR: 0.62,      // generous: deliberately wider than the model
  birdHitR: 0.34,
  t: 0
};

const _aMat = {};
function _mats(){
  if(_aMat.fur) return _aMat;
  _aMat.fur   = new THREE.MeshLambertMaterial({color:0xa2916f});
  _aMat.fur2  = new THREE.MeshLambertMaterial({color:0x857458});
  _aMat.bear  = new THREE.MeshLambertMaterial({color:0x6f4b2c});
  _aMat.bear2 = new THREE.MeshLambertMaterial({color:0x54371f});
  _aMat.muzzle= new THREE.MeshLambertMaterial({color:0x8d6947});
  _aMat.paw   = new THREE.MeshLambertMaterial({color:0x3a2718});
  _aMat.dark  = new THREE.MeshLambertMaterial({color:0x1a1410});
  return _aMat;
}
function _ab(g, w,h,d, x,y,z, mat){
  const m = new THREE.Mesh(new THREE.BoxGeometry(w,h,d), mat);
  m.position.set(x,y,z); m.castShadow = true; g.add(m); return m;
}

// ---- sight: distance, a facing cone, and whether anything solid is in the way
const _tg = { cell:9, map:new Map(), n:-1 };
function _treeGrid(){
  const src = (typeof COLLIDERS !== 'undefined') ? COLLIDERS : [];
  if(_tg.n === src.length) return _tg.map;
  _tg.map.clear(); _tg.n = src.length;
  for(const t of src){
    const k = Math.floor(t.x/9)+','+Math.floor(t.z/9);
    let a = _tg.map.get(k); if(!a){ a = []; _tg.map.set(k,a); }
    a.push(t);
  }
  return _tg.map;
}
function _trunkBlocks(ax,az,bx,bz){
  const map = _treeGrid();
  const dx = bx-ax, dz = bz-az, L = Math.hypot(dx,dz);
  if(L < 0.01) return false;
  const ux = dx/L, uz = dz/L, steps = Math.ceil(L/4);
  for(let i=0;i<=steps;i++){
    const cx = ax+ux*(L*i/steps), cz = az+uz*(L*i/steps);
    const gx = Math.floor(cx/9), gz = Math.floor(cz/9);
    for(let ox=-1;ox<=1;ox++) for(let oz=-1;oz<=1;oz++){
      const arr = map.get((gx+ox)+','+(gz+oz)); if(!arr) continue;
      for(const t of arr){
        const px = t.x-ax, pz = t.z-az;
        const proj = px*ux + pz*uz;
        if(proj < 0.5 || proj > L-0.5) continue;
        const perp = Math.abs(px*uz - pz*ux);
        if(perp < t.r*0.85) return true;
      }
    }
  }
  return false;
}
function _sightClear(ax,ay,az,bx,by,bz){
  const n = 6;
  for(let i=1;i<n;i++){
    const t = i/n, x = ax+(bx-ax)*t, z = az+(bz-az)*t, y = ay+(by-ay)*t;
    if(terrainHeight(x,z) > y + 0.2) return false;
  }
  return !_trunkBlocks(ax,az,bx,bz);
}
let _psx = null, _psz = null, _pspeed = 0;
function _playerSpeed(dt){
  if(_psx === null){ _psx = player.x; _psz = player.z; return 0; }
  const d = Math.hypot(player.x-_psx, player.z-_psz);
  _psx = player.x; _psz = player.z;
  const s = dt > 0 ? d/dt : 0;
  _pspeed = _pspeed*0.7 + s*0.3;
  return _pspeed;
}

// ---------- the hare: a modelled animal, not a card ----------
// Every part is real geometry with its own pivot, so the head, the ears and each leg
// can move independently. Fur is a procedural strand texture over per-vertex colour,
// so the coat is not one flat tone: dark grey-brown along the back, cream underneath,
// with speckle, and a pale tail and inner ear.
const HARE_FUR = (function(){
  const S=64, cv=document.createElement('canvas'); cv.width=cv.height=S;
  const c=cv.getContext('2d'); c.fillStyle='#c9c9c9'; c.fillRect(0,0,S,S);
  let seed=99173;
  const rnd=()=>{ seed=(seed*1664525+1013904223)&0x7fffffff; return seed/0x7fffffff; };
  for(let i=0;i<3200;i++){
    const x=rnd()*S, y=rnd()*S, l=1.0+rnd()*2.6;
    const dark=rnd()<0.52;
    c.strokeStyle = dark ? 'rgba(58,52,44,'+(0.16+rnd()*0.26).toFixed(2)+')'
                         : 'rgba(248,246,240,'+(0.10+rnd()*0.20).toFixed(2)+')';
    c.lineWidth=0.7+rnd()*0.6;
    c.beginPath(); c.moveTo(x,y); c.lineTo(x+rnd()*0.8-0.4, y+l); c.stroke();
  }
  const t=new THREE.CanvasTexture(cv);
  t.wrapS=t.wrapT=THREE.RepeatWrapping; t.repeat.set(3,3);
  return t;
})();

function _furColor(geo, topCol, bellyCol, opts){
  const o=opts||{};
  const p=geo.attributes.position, n=p.count;
  const col=new Float32Array(n*3);
  const cTop=new THREE.Color(topCol), cBelly=new THREE.Color(bellyCol), c=new THREE.Color();
  let y0=1e9,y1=-1e9;
  for(let i=0;i<n;i++){ const y=p.getY(i); if(y<y0)y0=y; if(y>y1)y1=y; }
  const span=Math.max(0.0001,y1-y0);
  for(let i=0;i<n;i++){
    const x=p.getX(i), y=p.getY(i), z=p.getZ(i);
    const t=(y-y0)/span;
    c.copy(cBelly).lerp(cTop, Math.min(1, Math.max(0, (t-(o.bellyAt!==undefined?o.bellyAt:0.18))/(o.blend||0.62))));
    const sp=0.88 + 0.24*hash2(Math.round(x*90+z*33), Math.round(y*90));
    if(hash2(Math.round(x*170), Math.round(y*170+z*77)) > 0.87) c.multiplyScalar(0.70);
    col[i*3]=c.r*sp; col[i*3+1]=c.g*sp; col[i*3+2]=c.b*sp;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col,3));
  return geo;
}

function makeHare(){
  const g = new THREE.Group();
  const furMat = new THREE.MeshLambertMaterial({vertexColors:true, map:HARE_FUR, color:0xd2c6ac});
  const innerMat = new THREE.MeshLambertMaterial({vertexColors:true});
  const eyeMat = new THREE.MeshLambertMaterial({color:0x120e0b});
  const noseMat = new THREE.MeshLambertMaterial({color:0x2a1c18});

  const TOP=0x4e4636, TOP2=0x6a5f4b, BELLY=0xe6ddc6, CREAM=0xefe8d6;

  const SPH=new THREE.SphereGeometry(1,16,12);
  const SPH_LO=new THREE.SphereGeometry(1,12,10);
  const put=(parent, geo, mat, x,y,z, sx,sy,sz, rx,ry,rz)=>{
    const m=new THREE.Mesh(geo, mat||furMat);
    m.position.set(x,y,z);
    if(sx!==undefined) m.scale.set(sx,sy,sz);
    if(rx) m.rotation.set(rx,ry||0,rz||0);
    m.castShadow=true; parent.add(m); return m;
  };

  // ---- torso: ONE lathed mass, heavy rump tapering to narrow shoulders.
  // No sphere joins anywhere on the body, so there are no seams to see.
  const prof=[[0.000,0.014],[0.020,0.064],[0.052,0.102],[0.092,0.126],[0.140,0.135],
              [0.190,0.134],[0.245,0.126],[0.300,0.114],[0.352,0.100],[0.402,0.083],
              [0.440,0.062],[0.466,0.038],[0.478,0.016]];
  const pts=prof.map(q=>new THREE.Vector2(q[1],q[0]));
  const torsoG=new THREE.LatheGeometry(pts,18);
  torsoG.rotateX(-Math.PI/2);            // axis now runs along -Z
  torsoG.scale(0.80,1.02,1.0);           // narrow across, a touch tall
  torsoG.translate(0,0,0.242);           // rump at +Z, chest at -Z
  const body=new THREE.Group(); body.position.y=0.222; g.add(body);
  put(body, _furColor(torsoG, TOP, BELLY), furMat, 0,0,0);

  // tail, tucked up on the rump
  put(body, _furColor(SPH_LO.clone(), CREAM, CREAM), furMat, 0,0.072,0.238, 0.046,0.048,0.040);

  // haunch mass, sunk into the torso so the join is buried under the coat
  for(const sx of [-1,1])
    put(body, _furColor(SPH.clone(), TOP, BELLY, {bellyAt:0.0, blend:0.85}), furMat, sx*0.062,-0.006,0.140, 0.062,0.094,0.112);

  // ---- head: narrower than the body, short neck, blunt muzzle
  const head=new THREE.Group();
  head.position.set(0,0.082,-0.208);
  body.add(head);
  put(head, _furColor(SPH.clone(), TOP, BELLY, {bellyAt:0.10, blend:0.5}), furMat, 0,0,0, 0.068,0.074,0.092);
  // neck, blended into both the chest and the skull
  put(head, _furColor(SPH.clone(), TOP, BELLY, {bellyAt:0.0, blend:0.7}), furMat, 0,-0.030,0.040, 0.060,0.066,0.078);
  // blunt muzzle: broad, short, squared off
  put(head, _furColor(SPH.clone(), TOP2, BELLY, {bellyAt:0.05, blend:0.45}), furMat, 0,-0.034,-0.078, 0.050,0.046,0.062);
  put(head, SPH_LO.clone(), noseMat, 0,-0.038,-0.132, 0.020,0.016,0.014);
  for(const sx of [-1,1]){
    put(head, SPH_LO.clone(), new THREE.MeshLambertMaterial({color:0xc0ad8c}), sx*0.050,0.012,-0.038, 0.024,0.026,0.022);
    put(head, SPH_LO.clone(), eyeMat, sx*0.056,0.014,-0.046, 0.018,0.020,0.016);
    put(head, _furColor(SPH_LO.clone(), TOP2, BELLY, {bellyAt:0.0, blend:1.0}), furMat, sx*0.030,-0.040,-0.104, 0.024,0.018,0.020);
  }

  // ---- ears: as long as the head, held up and close together
  const ears=[];
  for(const sx of [-1,1]){
    const ear=new THREE.Group();
    ear.position.set(sx*0.030, 0.058, -0.014);
    ear.rotation.set(-0.10, sx*0.10, sx*0.13);
    head.add(ear);
    const outer=SPH.clone(); outer.scale(0.021,0.108,0.041); outer.translate(0,0.100,0);
    put(ear, _furColor(outer, TOP2, CREAM, {bellyAt:0.0, blend:1.0}), furMat, 0,0,0);
    const innerG=SPH.clone(); innerG.scale(0.013,0.086,0.029); innerG.translate(0,0.098,-0.013);
    put(ear, _furColor(innerG, 0xc4a696, 0xb09384, {bellyAt:0.0, blend:1.0}), innerMat, 0,0,0);
    ears.push(ear);
  }

  // ---- legs: hind pair long and folded (built to launch), front pair short and fine
  const legs=[], knees=[], feet=[], legInfo=[];
  const LEG=new THREE.CylinderGeometry(1,1,1,8,1);
  const mkLeg=(x,z,front)=>{
    const hip=new THREE.Group();
    hip.position.set(x, front?-0.040:0.006, z);
    body.add(hip);
    const upLen = front? 0.110 : 0.150, upR = front? 0.019 : 0.046;
    const upG=LEG.clone(); upG.scale(upR, upLen, upR*(front?1:1.25)); upG.translate(0,-upLen*0.5,0);
    put(hip, _furColor(upG, TOP, BELLY, {bellyAt:0.0, blend:1.0}), furMat, 0,0,0);
    const knee=new THREE.Group();
    knee.position.set(0,-upLen,0);
    hip.add(knee);
    const loLen = front? 0.099 : 0.152, loR = front? 0.014 : 0.023;
    const loG=LEG.clone(); loG.scale(loR, loLen, loR); loG.translate(0,-loLen*0.5,0);
    put(knee, _furColor(loG, TOP2, BELLY, {bellyAt:0.0, blend:1.0}), furMat, 0,0,0);
    // a foot that reads as a foot: flat, long, sitting on the ground
    const foot=put(knee, _furColor(SPH_LO.clone(), TOP2, 0xa2957d, {bellyAt:0.0, blend:1.0}), furMat,
      0,-loLen-0.008, front? -0.014 : -0.030, front?0.019:0.024, 0.013, front?0.038:0.062);
    knees.push(knee); feet.push(foot);
    hip.rotation.x = front ? 0.10 : 1.05;
    knee.rotation.x = front ? -0.12 : -1.30;
    legInfo.push({hip, knee, l1:upLen, l2:loLen, bend:1, front, xOff:x,
                  off:[-0.008, front? -0.014 : -0.030],
                  restHip:hip.rotation.x, restKnee:knee.rotation.x});
    return hip;
  };
  legs.push(mkLeg(-0.052,-0.150,true));
  legs.push(mkLeg( 0.052,-0.150,true));
  legs.push(mkLeg(-0.072, 0.132,false));
  legs.push(mkLeg( 0.072, 0.132,false));

  g.scale.setScalar(1.06);
  return {group:g, head, ears, legs, knees, feet, body, height:0.50, legInfo,
          furMat, mats:[furMat, innerMat, eyeMat, noseMat]};
}

// ---------- birds: the cheapest life in a world ----------
function makeBird(){
  const g=new THREE.Group();
  const bodyMat=new THREE.MeshLambertMaterial({vertexColors:true});
  const beakMat=new THREE.MeshLambertMaterial({color:0xc9a04a});
  const eyeMat=new THREE.MeshLambertMaterial({color:0x0d0a08});
  const TOP=0x6b563c, BELLY=0xd9cdb0;
  const SPH=new THREE.SphereGeometry(1,12,10);
  const put=(parent,geo,mat,x,y,z,sx,sy,sz)=>{ const m=new THREE.Mesh(geo,mat||bodyMat);
    m.position.set(x,y,z); if(sx!==undefined) m.scale.set(sx,sy,sz); m.castShadow=true; parent.add(m); return m; };
  // a gamebird: long body, tail cocked up, wings carried on the back, and it
  // stands tall enough on its legs to clear the grass it lives in
  const body=new THREE.Group(); body.position.y=0.112; g.add(body);
  put(body, _furColor(SPH.clone(), TOP, BELLY, {bellyAt:0.0, blend:1.0}), bodyMat, 0,0,0, 0.056,0.060,0.098);
  const head=new THREE.Group(); head.position.set(0,0.062,-0.076); body.add(head);
  put(head, _furColor(SPH.clone(), 0x5a4630, 0xd9cdb0, {bellyAt:0.0, blend:1.0}), bodyMat, 0,0,0, 0.038,0.038,0.040);
  const beak=new THREE.ConeGeometry(0.015,0.048,6); beak.rotateX(-Math.PI/2);
  put(head, beak, beakMat, 0,-0.006,-0.046);
  for(const sx of [-1,1]) put(head, SPH.clone(), eyeMat, sx*0.026,0.010,-0.016, 0.010,0.010,0.009);
  // tail: a fan cocked up and back, the clearest read of a gamebird
  const tail=new THREE.ConeGeometry(0.042,0.130,4); tail.rotateX(Math.PI/2 - 0.42);
  put(body, tail, bodyMat, 0,0.030,0.104);
  const tailBar=tail.clone(); tailBar.scale(0.9,0.9,0.55);
  put(body, tailBar, beakMat, 0,0.052,0.112);
  // folded wings: dark upper, pale trailing edge, so the wing line shows
  const wings=[];
  for(const sx of [-1,1]){
    const w=new THREE.Group(); w.position.set(sx*0.044,0.030,-0.010); body.add(w);
    const wg=new THREE.SphereGeometry(1,8,6); wg.scale(0.072,0.014,0.056); wg.translate(sx*0.066,0,0);
    put(w, _furColor(wg, 0x54412c, 0x8a7a5c, {bellyAt:0.0, blend:1.0}), bodyMat, 0,0,0);
    const bar=new THREE.SphereGeometry(1,6,4); bar.scale(0.070,0.006,0.014); bar.translate(sx*0.070,-0.004,0.030);
    put(w, bar, bodyMat, 0,0,0, 1,1,1);
    wings.push(w);
  }
  // legs: fine sticks long enough to stand the bird proud of the grass
  for(const sx of [-1,1]){
    put(g, new THREE.CylinderGeometry(0.005,0.005,0.098,4), beakMat, sx*0.022,0.052,0.004);
    put(g, SPH.clone(), beakMat, sx*0.022,0.005,0.000, 0.018,0.006,0.030);
  }
  g.scale.setScalar(2.3);
  return {group:g, head, wings, body, legs:[], knees:[], height:0.42,
          mats:[bodyMat, beakMat, eyeMat]};
}

// a flock crossing the sky: two triangles a bird, flapping, on a looping path
function setupSkyBirds(){
  const flock=new THREE.Group();
  flock.name='skyflock';
  const mat=new THREE.MeshBasicMaterial({color:0x2b2b2b, side:THREE.DoubleSide, transparent:true, opacity:0.82});
  const birds=[];
  for(let i=0;i<9;i++){
    const b=new THREE.Group();
    const wingGeo=new THREE.BufferGeometry();
    wingGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      0,0,0,  0.62,0.10,-0.22,  0.62,0.10,0.22
    ]),3));
    wingGeo.computeVertexNormals();
    const L=new THREE.Mesh(wingGeo, mat), R=new THREE.Mesh(wingGeo, mat);
    R.scale.x=-1;
    b.add(L); b.add(R);
    const s=0.7+srnd()*0.7;
    b.scale.setScalar(s);
    b.userData={L,R,ph:srnd()*6.28, off:new THREE.Vector3((srnd()-0.5)*16,(srnd()-0.5)*4,(srnd()-0.5)*16)};
    flock.add(b); birds.push(b);
  }
  scene.add(flock);
  return {group:flock, birds, t:0, dir:new THREE.Vector3(1,0,0.35).normalize(), centre:new THREE.Vector3(0,42,0), speed:5.5};
}
let SKY=null;
function updateSkyBirds(dt){
  if(!SKY) return;
  SKY.t += dt;
  // the flock crosses the island and comes back from the far side
  const span=260;
  const cx = -130 + ((SKY.t*SKY.speed) % span);
  SKY.centre.set(cx, 40 + Math.sin(SKY.t*0.12)*4, 30 - cx*0.28);
  for(const b of SKY.birds){
    const u=b.userData;
    b.position.copy(SKY.centre).add(u.off);
    b.rotation.y = Math.atan2(SKY.dir.x, SKY.dir.z);
    const f=Math.sin(SKY.t*6.5 + u.ph);
    u.L.rotation.z = 0.30 + f*0.55;
    u.R.rotation.z = -0.30 - f*0.55;
  }
}

function _birdBurst(a, px, pz){
  const up = (b)=>{
    b.state = 'fly'; b.flyT = 0;
    b.dir = Math.atan2(b.x-px, b.z-pz) + (srnd()-0.5)*0.9;
    if(typeof puff === 'function')
      puff(new THREE.Vector3(b.x, b.y + 0.06, b.z), 0xa89878, 3, 0.11, 0.5, 0.45, 0.7);
  };
  up(a);
  // the covey goes up together: anything close on the ground follows it
  if(typeof ANI === 'undefined' || !ANI.list) return;
  for(const b of ANI.list){
    if(b === a || b.kind !== 'bird' || b.gone || b.state === 'fly') continue;
    if(Math.hypot(b.x-a.x, b.z-a.z) < 4.2) up(b);
  }
}

function _birdAnim(a, dt){
  const T=ANI.t, k=Math.min(1,dt*10);
  if(a.state === 'ground'){
    // pecking: head down, a little bob, wings folded
    const bob = Math.sin(T*3.1 + (a.ph||0));
    if(a.head) a.head.rotation.x += ((bob>0.4 ? 0.85 : 0.10) - a.head.rotation.x)*k;
    for(let i=0;i<a.wings.length;i++) a.wings[i].rotation.z = (i? -1:-1)*0 + (i? -1.25:1.25);
    a.bobLift = bob*0.004;
  } else if(a.state === 'fly'){
    a.fly = (a.fly||0) + dt;
    const f = Math.sin(a.fly*26);
    for(let i=0;i<a.wings.length;i++) a.wings[i].rotation.z = (i? -1:1)*(0.25 + f*0.95);
    a.bobLift = 0;
  }
}

function _spawnSmall(kind, x, z, yaw){
  const built = kind === 'bird' ? makeBird() : makeHare();
  const g = built.group;
  const y = terrainHeight(x, z);
  g.position.set(x, y, z); g.rotation.y = yaw || 0;
  World.group.add(g);
  const a = {
    kind, group:g, head:built.head, legs:built.legs,
    x, z, y, yaw: yaw || 0, hp: 1,
    state: 'idle', t: 0, dir: srnd()*Math.PI*2,
    burst: 0, pause: 0, homeX:x, homeZ:z, alive:true, dead:0
  };
  // the animal carries its own materials so the lock can light up on its body
  a.mats = [];
  g.traverse(o=>{ if(o.isMesh && o.material && o.material.color){
    o.material = o.material.clone(); a.mats.push(o.material); } });
  a.ears = built.ears || [];
  a.feet = built.feet || [];
  a.knees = built.knees || [];
  a.legInfo = built.legInfo || null;
  a.baseBodyY = built.body ? built.body.position.y : 0;
  if(built.legInfo && built.legInfo.length){
    // the whole model carries a group scale, so leg lengths are in local units:
    // carry the scale through or the IK solves against the wrong bone lengths
    const sc = (built.group.scale && built.group.scale.x) || 1;
    let span = 0, hipH = 0;
    for(const L of built.legInfo){ span = Math.max(span, L.l1 + L.l2); hipH = Math.max(hipH, a.baseBodyY + L.hip.position.y); }
    a.legScale = sc; a.legSpan = span*sc; a.legR = hipH*sc; a.drop = 0; a.plant = [null,null,null,null];
  }
  a.neck = built.neck || null;
  a.wings = built.wings || [];
  a.state = (kind === 'bird') ? 'ground' : 'idle';
  // a soft contact shadow so the animal sits in the grass and a downed body reads
  // against it instead of disappearing into it
  const shR = kind === 'bird' ? 0.13 : 0.30;
  const sh = new THREE.Mesh(new THREE.CircleGeometry(1, 14),
    new THREE.MeshBasicMaterial({color:0x141a10, transparent:true, opacity:0.34, depthWrite:false}));
  sh.rotation.x = -Math.PI/2; sh.position.y = 0.014; sh.renderOrder = 1;
  sh.scale.setScalar(shR); g.add(sh);
  a.shadow = sh; a.shadowR = shR;
  // a thin amber outline hugging the body, faded in as the animal locks on
  a.outMat = new THREE.MeshBasicMaterial({color:0xffa42a, side:THREE.BackSide,
    transparent:true, opacity:0, depthWrite:false});
  const outl = g.clone(true);
  outl.position.set(0,0,0); outl.rotation.set(0,0,0); outl.scale.setScalar(1.03);
  outl.traverse(o=>{ if(o.isMesh) o.material = a.outMat; });
  outl.visible = false; g.add(outl);
  a.outline = outl;
  a.rear = 0; a.det = 0;
  ANI.list.push(a);
  return a;
}

function spawnHare(x, z, yaw){ return _spawnSmall('rabbit', x, z, yaw); }
function spawnBird(x, z, yaw){ return _spawnSmall('bird', x, z, yaw); }

// a hare standing in the river is not a hare you can hunt: reject any spot that is
// in the water channel, too near its edge, in the sea, on a cliff, or on a steep face
function _drySpot(cx, cz, rMin, rMax, tries){
  for(let i=0;i<tries;i++){
    const ang=srnd()*Math.PI*2, r=rMin+srnd()*(rMax-rMin);
    const x=cx+Math.cos(ang)*r, z=cz+Math.sin(ang)*r;
    const h=terrainHeight(x,z);
    if(h < SEA_Y + 2.6 || h > 60) continue;
    const ri=riverInfo(x,z);
    if(ri.d < ri.hw + 7) continue;                 // clear of the water's edge
    const sx=terrainHeight(x+2,z)-terrainHeight(x-2,z), sz=terrainHeight(x,z+2)-terrainHeight(x,z-2);
    if(Math.hypot(sx,sz)/4 > 0.26) continue;       // not on a steep face
    return [x,z];
  }
  return null;
}

function setupAnimals(){
  // a handful in the forest region; one bear in the deep forest
  const spots = [];
  for(let i=0;i<7;i++){
    const ang = srnd()*Math.PI*2, r = 60 + srnd()*90;
    const s = _drySpot(Math.cos(ang)*r, Math.sin(ang)*r, 0, 26, 40);
    if(s) spots.push(['rabbit', s[0], s[1]]);
  }
  // the meadow the player starts beside: hares have to be findable there, not one
  // animal lost in a field the size of the map
  for(let i=0;i<9;i++){
    const s = _drySpot(12, 28, 10, 44, 60);
    if(s) spots.push(['rabbit', s[0], s[1]]);
  }
  // deer and bear are real rigs now, spawned by 06c-beasts.js: no box stand-ins left
  // in the world
  // ground birds: coveys of four. One bird going up is a speck; four going up
  // at once with dust under them reads from across the field.
  for(let c=0;c<4;c++){
    const ang=srnd()*Math.PI*2, r=13+srnd()*38;
    const s0=_drySpot(Math.cos(ang)*r, 26+Math.sin(ang)*r*0.7, 6, 26, 40);
    if(!s0) continue;
    for(let i=0;i<4;i++){
      const s=_drySpot(s0[0], s0[1], 0.5, 2.6, 10);
      if(s) spots.push(['bird', s[0], s[1]]);
    }
  }
  for(const [k,x,z] of spots){
    const y = terrainHeight(x,z);
    if(y < 2 || y > 60) continue;                  // not in the sea or on a cliff top
    (k === 'bird' ? spawnBird : spawnHare)(x, z, srnd()*Math.PI*2);
  }
  SKY = setupSkyBirds();
}

function _moveAnimal(a, dx, dz, spd, dt){
  const nx = a.x + dx*spd*dt, nz = a.z + dz*spd*dt;
  const h = terrainHeight(nx, nz);
  if(h < 1.2) return false;                        // do not walk into the sea
  a.x = nx; a.z = nz; a.y = h;
  a.yaw = Math.atan2(-dx, -dz);
  return true;
}

// a shot was fired: anything within earshot bolts
function animalsHearShot(px, pz){
  for(const a of ANI.list){
    if(!a.alive) continue;
    const d = Math.hypot(a.x-px, a.z-pz);
    if(a.kind === 'rabbit' && d < 26 && a.state !== 'flee'){ a.state='flee'; a.burst=1.1; a.pause=0; }
    // birds on the ground go up at a shot: the wood tells you where the shot landed
    if(a.kind === 'bird' && d < 45 && a.state !== 'fly' && typeof _birdBurst === 'function') _birdBurst(a, px, pz);
  }
}

// generous sphere test along the shot ray; returns the nearest animal hit
function animalRayHit(origin, dir, maxDist){
  let best = null;
  for(const a of ANI.list){
    if(!a.alive) continue;
    const r = a.kind === 'bird' ? ANI.birdHitR : ANI.rabbitHitR;
    const c = new THREE.Vector3(a.x, a.y + (a.kind === 'bird' ? 0.10 : 0.30), a.z);
    const oc = c.clone().sub(origin);
    const t = oc.dot(dir);
    if(t < 0 || t > maxDist) continue;
    const perp = oc.clone().addScaledVector(dir, -t).length();
    if(perp > r) continue;
    // the distance the ray actually enters the sphere: a direct hit must beat the animal's own
    // body mesh, or a shot that lands on it would register as a world hit instead
    const entry = t - Math.sqrt(Math.max(0, r*r - perp*perp));
    if(entry < 0) continue;
    if(!best || entry < best.t) best = {animal:a, t:entry, point:origin.clone().addScaledVector(dir, t)};
  }
  return best;
}

function animalTakeHit(a, point){
  if(!a.alive) return false;
  a.hp--;
  if(a.hp <= 0){ a.alive = false; a.dead = 0; a.state = 'dead'; ANI.down++; updateScoreHud();
    if(typeof huntOnKill==='function') huntOnKill(a);
    if(typeof campAward==='function') campAward(a);
    return true; }
  if(a.kind === 'bear'){ a.state = 'chase'; }
  else { a.state = 'flee'; a.burst = 1.4; a.pause = 0; }
  return false;
}

// the hare's own animation: posture by state, ears that move, a real gait when it bolts

// ── feet that plant ───────────────────────────────────────────────────────
// Footfall order and duty factors from anima docs/craft.md (MIT): walk is a
// four-beat lateral, trot is diagonal pairs, the gallop runs LH RH LF RF, and a
// hare bounds with the hind pair then the front pair. The ground-speed rule is
// the doc's: a planted foot sweeps 2*R*sin(reach) under the body in the time it
// is down (duty*T), so T follows from the speed instead of being set by hand.
// Two-bone solve after twoBoneKnee in threejs-procedural-spider
// src/core/dynamics.js (MIT), worked in each leg's own sagittal plane.
const GAIT_OFF  = { walk:[0.25,0.75,0.00,0.50], trot:[0.00,0.50,0.50,0.00],
                    gallop:[0.50,0.75,0.00,0.25], bound:[0.50,0.50,0.00,0.00] };
const GAIT_DUTY = { walk:0.62, trot:0.42, gallop:0.27, bound:0.26 };
const _pv1 = new THREE.Vector3(), _pv2 = new THREE.Vector3();
const _pclamp = (v,a,b)=> v<a?a:(v>b?b:v);

function _plantFeet(a, dt, gait, speed, reach){
  const L = a.legInfo;
  if(!L || !L.length) return false;
  if(a.dead || a.alive === false) return true;      // the death pose owns the legs
  if(!a.plant) a.plant = [null,null,null,null];
  if(!a.plantPrev) a.plantPrev = [false,false,false,false];
  if(a.gaitName !== gait){ a.gaitName = gait; a.gaitT = 0; a.plant = [null,null,null,null]; }
  a.gaitT = (a.gaitT || 0) + dt;
  const duty = GAIT_DUTY[gait], offs = GAIT_OFF[gait];
  // how far a foot can sweep and still be reached: set by the leg's own slack,
  // so the stride is never longer than the limb can cover
  const slack = Math.sqrt(Math.max(0.0009, Math.pow((a.legSpan||0.5)*0.97, 2) - Math.pow((a.legR||0.25)*0.985, 2)));
  const halfStride = Math.max(0.03, Math.min(slack*0.65, (a.legR||0.25)*Math.sin(reach)));
  const sweep = 2*halfStride;
  const T = _pclamp(sweep / (duty * Math.max(0.2, speed)), 0.13, 1.05);
  const phase = (a.gaitT / T) % 1;
  const fx = -Math.sin(a.yaw), fz = -Math.cos(a.yaw);
  const rx = Math.cos(a.yaw), rz = -Math.sin(a.yaw);
  let drop = 0;
  if(a.body) a.body.position.y = a.baseBodyY;        // measure from the undropped body
  for(let i=0;i<L.length;i++){
    const leg = L[i];
    const lp = (phase + offs[i]) % 1;
    const stance = lp < duty;
    if(!a.stance) a.stance = [];
    a.stance[i] = stance;
    leg.hip.getWorldPosition(_pv1);
    // the stride is measured from the leg's own hip, not the middle of the body:
    // a hind hip sits a third of a metre back, and aiming from the centre throws
    // the plant out of the leg's reach
    const landX = _pv1.x + fx*halfStride, landZ = _pv1.z + fz*halfStride;
    let fxw, fzw, fy;
    if(stance){
      // a new stance takes a new footprint: without this the leg stays nailed to
      // the first plant of its life and gets dragged along behind the animal
      if(!a.plantPrev[i] || !a.plant[i]) a.plant[i] = {x:landX, z:landZ};
      fxw = a.plant[i].x; fzw = a.plant[i].z;
      fy = terrainHeight(fxw, fzw);
    } else {
      const u = (lp - duty) / (1 - duty), e = u*u*(3 - 2*u);
      const prev = a.plant[i] || {x:landX, z:landZ};
      fxw = prev.x + (landX - prev.x)*e;
      fzw = prev.z + (landZ - prev.z)*e;
      const lift = Math.sin(Math.PI*u) * (a.legSpan||0.5) * 0.26;
      fy = Math.max(terrainHeight(fxw, fzw), terrainHeight(prev.x, prev.z)) + lift;
    }
    const dy = fy - _pv1.y;
    const fwd = (fxw - _pv1.x)*fx + (fzw - _pv1.z)*fz;
    const sc = a.legScale || 1;
    const l1 = leg.l1*sc, l2 = leg.l2*sc;
    const off = leg.off || [0, 0];
    const dmax = (l1 + l2) * 0.985;
    // the hoof hangs off the end of the bone, so aim the hoof at the plant and
    // let the ankle follow: two passes are enough to settle it
    let ty = dy, tz = -fwd, r = leg.restHip, kk = leg.restKnee;
    for(let it=0; it<3; it++){
      let D = Math.hypot(ty, tz);
      if(D > dmax){ drop = Math.max(drop, D - dmax); D = dmax; }  // the body vaults, not the foot
      D = Math.max(D, Math.abs(l1 - l2) + 0.02);
      const A = Math.atan2(-tz, -ty);
      const al = Math.acos(_pclamp((l1*l1 + D*D - l2*l2)/(2*l1*D), -1, 1));
      const be = Math.acos(_pclamp((l1*l1 + l2*l2 - D*D)/(2*l1*l2), -1, 1));
      r = A + leg.bend*al;
      kk = -leg.bend*(Math.PI - be);
      if(!off[0] && !off[1]) break;
      const th = r + kk;
      const hy = -l1*Math.cos(r) - l2*Math.cos(th) + (off[0]*Math.cos(th) - off[1]*Math.sin(th));
      const hz = -l1*Math.sin(r) - l2*Math.sin(th) + (off[0]*Math.sin(th) + off[1]*Math.cos(th));
      ty += dy - hy;
      tz += (-fwd) - hz;
    }
    leg.hip.rotation.x = r;
    leg.knee.rotation.x = kk;
    a.plantPrev[i] = stance;
  }
  // ride height: smoothed, because a body has mass and cannot turn a corner at
  // every footfall
  const cap = 0.30 * (a.legSpan || 0.5);
  drop = Math.min(drop, cap);
  a.drop += (drop - (a.drop||0)) * Math.min(1, dt*9);
  a.drop = Math.min(a.drop, cap);
  if(a.body) a.body.position.y = a.baseBodyY - a.drop;
  return true;
}

function _hareAnim(a, dt){
  const T = ANI.t;
  if(a.ph === undefined) a.ph = Math.random()*6.28;
  if(!a.tw) a.tw = [0,0];
  if(!a.grazing) a.grazing = false;

  // idle cycles between grazing with its head down and sitting up to look
  if(a.state === 'idle'){
    a.grazeT = (a.grazeT === undefined ? 1.6 : a.grazeT) - dt;
    if(a.grazeT <= 0){
      a.grazing = !a.grazing;
      a.grazeT = a.grazing ? 2.4 + Math.random()*2.8 : 1.5 + Math.random()*1.9;
    }
  } else a.grazing = false;

  const k = Math.min(1, dt*7);
  if(a.head){
    // graze: nose to the ground. alert: head up and still. flee: head low and forward.
    const target = a.grazing ? 0.98 : (a.state==='alert' ? -0.26 : (a.state==='flee' ? 0.34 : 0.02));
    a.head.rotation.x += (target - a.head.rotation.x) * k;
    if(a.state !== 'alert') a.head.rotation.y = Math.sin(T*0.8 + a.ph)*0.07;
    else a.head.rotation.y *= 0.9;
  }
  // ears: forward at rest, bolt upright when alert, swept flat back when running
  const earBase = a.state==='flee' ? -1.05 : (a.state==='alert' ? 0.06 : -0.22);
  a.twT = (a.twT === undefined ? 1.4 : a.twT) - dt;
  if(a.twT <= 0){ a.twT = 1.0 + Math.random()*2.6; a.tw[Math.floor(Math.random()*2)] = 0.34; }
  for(let i=0;i<a.ears.length;i++){
    a.tw[i] *= Math.max(0, 1 - dt*5.5);
    const want = earBase + a.tw[i] + Math.sin(T*2.1 + a.ph + i)*0.03;
    a.ears[i].rotation.x += (want - a.ears[i].rotation.x) * Math.min(1, dt*11);
  }
  // legs: a hare bounds - hind pair together, then the front pair - and every
  // foot is planted in the world while it is down
  const run = a.state === 'flee';
  const speed = run ? 4.4 : 1.6;
  const ph = T*speed + a.ph;
  if(run && _plantFeet(a, dt, 'bound', 4.4, 0.62)){
    // planted: the body drop does the bounce
  } else {
    for(let i=0;i<a.legs.length;i++){
      const front = i < 2;
      const hipX = a.grazing ? (front ? 0.14 : 1.05) : (front ? 0.10 : 1.05);
      const kneeX = a.grazing ? (front ? -0.14 : -1.30) : (front ? -0.12 : -1.30);
      a.legs[i].rotation.x += (hipX - a.legs[i].rotation.x) * Math.min(1, dt*14);
      if(a.knees && a.knees[i]) a.knees[i].rotation.x += (kneeX - a.knees[i].rotation.x) * Math.min(1, dt*14);
    }
    if(a.body) a.body.position.y = a.baseBodyY;
    a.drop = 0;
  }
  // body: breathing at rest, a bounding bounce at speed
  a.bobLift = run ? Math.abs(Math.sin(ph))*0.055 : Math.sin(T*1.5 + a.ph)*0.0035;
  if(a.body){
    a.body.rotation.x = run ? 0.10 + Math.sin(ph)*0.06 : (a.grazing ? 0.14 : 0.0);
    a.body.scale.y = 1 + Math.sin(T*1.5 + a.ph)*0.008;
  }
  // a hit that does not kill jolts the animal before it bolts
  if(a.stag > 0){
    a.stag = Math.max(0, a.stag - dt);
    const s = a.stag/0.36;
    if(a.body) a.body.rotation.x -= 0.55*s;
    if(a.head) a.head.rotation.x -= 0.35*s;
  }
}

function updateScoreHud(){
  const s = document.getElementById('score');
  if(s) s.textContent = 'DOWN ' + ANI.down + '   SHOTS ' + ANI.shots +
    (typeof campCash === 'function' ? '   ' + campCash() : '');
}

function updateAnimals(dt){
  ANI.t += dt;
  updateSkyBirds(dt);
  const px = player.x, pz = player.z;
  for(const a of ANI.list){
    const g = a.group;
    if(a.gone){ g.visible = false; continue; }
    if(!a.alive){
      if(a.eye) a.eye.visible = false;
      a.dead += dt;
      // fall: tip over in half a second, land, settle, and stay down
      const f = Math.min(1, a.dead/0.5);
      const tip = Math.PI*0.5 * (0.5 - 0.5*Math.cos(f*Math.PI));
      const settle = a.dead > 0.5 ? Math.sin(Math.min(1,(a.dead-0.5)/0.4)*Math.PI)*0.06 : 0;
      g.rotation.z = tip + settle;
      if(a.legs) for(let i=0;i<a.legs.length;i++){
        const front = i < 2;
        const lk = Math.min(1, dt*6);
        a.legs[i].rotation.x += ((front ? -0.30 : 0.70) - a.legs[i].rotation.x)*lk;
        if(a.knees && a.knees[i]) a.knees[i].rotation.x += ((front ? -0.55 : -0.95) - a.knees[i].rotation.x)*lk;
      }
      if(a.ears) for(const e of a.ears) e.rotation.x += ((-1.35) - e.rotation.x)*Math.min(1, dt*5);
      if(a.head) a.head.rotation.x += (0.34 - a.head.rotation.x)*Math.min(1, dt*5);
      if(!a.dustDone && a.dead > 0.5 && typeof puff === 'function'){
        a.dustDone = true;
        puff(new THREE.Vector3(a.x, a.y+0.06, a.z), 0x9c8b6b, 9, 0.11, 0.9, 1.3, 0.30);
      }
      if(a.shadow && a.dead < 0.6) a.shadow.scale.setScalar(a.shadowR*1.45);
      const lift = a.kind === 'bird' ? 0.03 : 0.12;
      g.position.y = a.y + lift - (a.dead > 0.6 ? 0.02 : 0);
      if(a.dead > 60) g.visible = false;
      continue;
    }
    const dP = Math.hypot(a.x-px, a.z-pz);
    // A hare beyond this range is a few pixels, so it should not cost a draw call - but a hard
    // on/off toggle is exactly the pop that makes a world look like a bug. Fade it in over the
    // last nine metres by scale instead: at 68 m that is two or three pixels, so a 0.55 -> 1.0
    // grow is invisible, while the snap was not.
    const FAR = 68, FADE = 9;
    const kf = Math.min(1, (FAR - dP) / FADE);
    if(kf >= 0.999 && a._bs === undefined) a._bs = g.scale.x || 1;
    const bs = a._bs || (g.scale.x || 1);
    g.visible = kf > 0.03;
    if(g.visible) g.scale.setScalar(bs * (0.55 + 0.45*Math.max(0, kf)));
    // debug: hold an animal in a pose for a still frame
    if(window.__freezeAnimals){ a.state='alert'; a.det=0; a.t=999; }
    // ---- can it see him?
    const range = a.kind === 'bird' ? 7 : 11;
    const eyeY = a.y + 0.80;
    const pEyeY = player.y + 1.45;
    let visible = false;
    if(dP < (a.state === 'chase' ? 55 : range) && a.state !== 'flee'){
      if(a.state === 'chase'){
        // once it is coming for you it keeps its eyes on you, so only cover loses it
        visible = _sightClear(a.x, eyeY, a.z, px, pEyeY, pz);
      } else {
        const fx = -Math.sin(a.yaw), fz = -Math.cos(a.yaw);
        const dot = ((px-a.x)*fx + (pz-a.z)*fz) / Math.max(0.001, dP);
        const cone = 0.05;
        if(dot > cone || dP < 3.0) visible = _sightClear(a.x, eyeY, a.z, px, pEyeY, pz);
      }
    }
    if(visible){ a.lsx = px; a.lsz = pz; }
    const moving = _playerSpeed(dt);
    const rate = 1.5;
    // standing still helps, but not at arm's length: close up he spots you anyway
    const stillK = moving > 0.6 ? 1.0 : (dP < 12 ? 0.78 : 0.5);
    a.det = Math.max(0, Math.min(1, a.det + (visible
      ? (1 - dP/range) * stillK * dt * rate
      : -dt * 0.5)));
    const k = Math.min(1, a.det);
    const glow = k > 0.05 ? k*k : 0;                 // the lock shows on the animal itself
    if(a.mats) for(const m of a.mats) m.emissive.setRGB(0.0, 0.0, 0.0);   // no fill: the animal keeps its own colour
    if(a.outline){
      a.outline.visible = k > 0.12;
      a.outMat.opacity = 0.80 * Math.max(0, (k-0.12)/0.88);
    }
    if(a.kind === 'rabbit'){
      if(a.state === 'idle'){
        if(dP < 9 || a.det >= 0.9){ a.state = 'alert'; a.t = 2.6 + Math.random()*1.6; }
      } else if(a.state === 'alert'){
        a.t -= dt;                                     // it freezes where it stands
        if((a.t <= 0 || dP < 5.0) && !window.__freezeAnimals){ a.state = 'flee'; a.burst = 1.2; a.pause = 0;
          a.dir = Math.atan2(a.x-px, a.z-pz); }
      } else if(a.state === 'flee'){
        if(a.burst > 0){
          a.burst -= dt;
          _moveAnimal(a, Math.sin(a.dir), Math.cos(a.dir), 4.4, dt);
          if(a.burst <= 0){ a.pause = 0.7 + Math.random()*0.9; a.dir += (Math.random()-0.5)*2.2; }
        } else {
          a.pause -= dt;
          if(a.pause <= 0){ a.burst = 0.8 + Math.random()*0.6; }
          if(dP > 34) a.state = 'idle';
        }
      }
    } else if(a.kind === 'bird'){
      if(a.state !== 'fly'){
        a.state = 'ground';                 // a bird that is not flying is on the ground
        a.t -= dt;
        if(dP < 9 && !window.__freezeAnimals) _birdBurst(a, px, pz);
      } else if(a.state === 'fly'){
        a.flyT += dt;
        _moveAnimal(a, Math.sin(a.dir), Math.cos(a.dir), 8.5, dt);
        a.y = terrainHeight(a.x, a.z) + Math.min(16, a.flyT*6.0);
        if(a.flyT > 8.5){ a.gone = true; }
      }
    }
    // a walk cycle so they read as alive
    if(a.kind === 'rabbit'){ _hareAnim(a, dt); }
    else { _birdAnim(a, dt); }
    g.rotation.order = 'YXZ';
    let rx = 0, lift = 0;
    if(a.rear > 0){
      a.rear -= dt;
      const u = Math.min(1, 1 - a.rear/0.85);
      const s = Math.sin(Math.PI*u);
      rx = 0.45*s; lift = 0.22*s;                     // rears up on its hind legs
    }
    g.position.set(a.x, a.y + lift + (a.bobLift||0), a.z);
    g.rotation.x = rx;
    g.rotation.y = a.yaw;
  }
}




// ---------- the real animals: elk, bear, boar ----------
// Skinned GLB rigs with their own clips. The box-built hare and the birds stay in
// 06-animals.js; these three replace the placeholder deer and bear entirely.
//
// Every animal carries HP and a state machine (idle, wander, flee, attack, dead).
// A proximity radius starts the interaction: prey bolt, the bear comes for you.
// The bear is the predator and hunts the nearest smaller animal; anything that
// attacks the player takes HP off the player, which the HUD bar shows.
const BEAST = { list: [], t: 0, hurt: 0, dead: 0 };

const BEAST_CFG = {
  elk:  { hp:3, size:2.05, walk:1.35, run:5.4, sight:30, radius:17, flee:true,  dmg:0,  yawOff:Math.PI },
  boar: { hp:2, size:1.10, walk:1.20, run:4.6, sight:16, radius:11, flee:true,  dmg:8,  yawOff:Math.PI },
  bear: { hp:6, size:1.85, walk:1.60, run:6.2, sight:34, radius:22, flee:false, dmg:16, yawOff:Math.PI }
};

function _beastSeat(g, x, z){
  const b = assetBounds(g);
  g.position.set(x, terrainHeight(x, z) - b.minY, z);
}

function spawnBeast(kind, x, z, yaw){
  const cfg = BEAST_CFG[kind];
  if(!cfg || !_assetRow(kind)) return null;
  const s = spawnAsset(kind, x, 0, z, yaw || 0, { seat:false });
  const g = s.obj;
  fitAsset(g, cfg.size);
  _beastSeat(g, x, z);
  // the scanned albedos are authored for a neutral studio exposure; under this sun they
  // clip to white, so each mesh gets its own material pulled down to where the fur reads
  g.traverse(o=>{ if(o.isMesh){
    o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false;
    if(o.material){ o.material = o.material.clone();
      // the boar ships with no albedo at all, so an untinted material renders white
      if(!o.material.map){ o.material.color.setHex(cfg.hide || 0x6b5a45); }
      o.material.color.multiplyScalar(o.material.map ? 0.66 : 1.0);
      o.material.roughness = 0.94; o.material.envMapIntensity = 0.35; }
  } });
  const a = {
    kind, cfg, group:g, animator:s.animator,
    x, z, y:g.position.y, yaw: yaw || 0,
    hp:cfg.hp, hpMax:cfg.hp, state:'idle', t:0, dir:srnd()*Math.PI*2,
    clip:'', alive:true, dead:0, atk:0, atkHit:false, target:null, lastHurt:0
  };
  const row = s.row;
  a.clips = {
    idle: (row.clips && row.clips.idle) || null,
    walk: (row.clips && row.clips.walk) || null,
    run:  (row.clips && (row.clips.run || row.clips.gallop)) || null,
    attack: (row.clips && row.clips.attack) || null,
    death: (row.clips && row.clips.death) || null
  };
  if(a.animator){
    const idle = (s.row.clips && s.row.clips.idle) || null;
    if(idle && a.animator.clips[idle]){ a.animator.play(idle, { loop:true }); a.clip = idle; }
  }
  BEAST.list.push(a);
  return a;
}

function _beastClip(a, name, opts){
  if(!a.animator || !name || a.clip === name) return;
  if(!a.animator.clips[name]) return;
  const from = a.clip;
  a.clip = name;
  if(from && a.animator.action(from)) a.animator.crossfade(from, name, 0.22);
  else a.animator.play(name, opts || { loop:true });
}

function _beastClipFor(a){
  const c = a.cfg;
  if(!a.alive) return a.row_clip_death || null;
  if(a.state === 'attack') return a.clips.attack || a.clips.run;
  if(a.state === 'flee' || a.state === 'chase' || a.state === 'hunt') return a.clips.run;
  if(a.state === 'wander') return a.clips.walk;
  return a.clips.idle;
}

function _beastFace(a, tx, tz, k){
  const want = Math.atan2(-(tx - a.x), -(tz - a.z)) + a.cfg.yawOff;
  let d = want - a.yaw;
  while(d >  Math.PI) d -= Math.PI*2;
  while(d < -Math.PI) d += Math.PI*2;
  a.yaw += d * Math.min(1, k);
  a.group.rotation.y = a.yaw;
}

function _beastStep(a, dir, spd, dt){
  const nx = a.x + Math.sin(dir)*spd*dt, nz = a.z + Math.cos(dir)*spd*dt;
  const h = terrainHeight(nx, nz);
  if(h < 1.2) return false;
  a.x = nx; a.z = nz;
  a.group.position.set(nx, h, nz);
  a.y = h;
  return true;
}

function _nearestPrey(a){
  let best = null, bd = 1e9;
  for(const b of BEAST.list){
    if(b === a || !b.alive || b.cfg.size >= a.cfg.size) continue;
    const d = Math.hypot(b.x - a.x, b.z - a.z);
    if(d < bd){ bd = d; best = b; }
  }
  return best ? {a:best, d:bd} : null;
}

function hurtPlayer(dmg){
  if(typeof player === 'undefined') return;
  if(player.dead) return;                       // a corpse takes no more damage
  if(player.hp === undefined){ player.hp = 100; player.hpMax = 100; }
  player.hp = Math.max(0, player.hp - dmg);
  BEAST.hurt = 0.55;
  window.__lastSwipe = (typeof ANI !== 'undefined') ? ANI.t : 0;
  const f = document.getElementById('hitflash');
  if(f){ f.style.opacity = '0.55'; setTimeout(()=>{ f.style.opacity = '0'; }, 130); }
  if(typeof hurtSound === 'function') try{ hurtSound(); }catch(e){}
  if(player.hp <= 0) playerDie();
}

// ---------- death and respawn ----------
// The loop needed a way to lose. At zero HP the player goes down: input stops, the
// screen says so, and after a short count the current contract restarts with full
// health and the animals back on the ground. Contracts already cleared stay cleared.
const DEATH = { down: 2.6, count: 0 };

function playerDie(){
  // the run ends when he goes down: the result is what he did, not just that he died
  if(typeof campRunEnd === 'function'){ try{ campRunEnd('DOWN'); }catch(e){} }
  if(typeof player === 'undefined' || player.dead) return;
  player.dead = true;
  player.hp = 0;
  player.vy = 0;
  player.deadT = 0;
  if(typeof WPN !== 'undefined'){ WPN.aim = 0; WPN.aimHeld = false; WPN.recoil = 0; WPN.cool = 0; WPN.reloadT = 0; }
  const el = document.getElementById('dead');
  if(el){ el.style.display = 'block'; setTimeout(()=>{ el.style.opacity = '1'; }, 20); }
  if(window.game && game.audio && game.audio.playerDeath) try{ game.audio.playerDeath(); }catch(e){}
  const s = document.getElementById('deadSub');
  if(s){
    const c = (typeof HUNT !== 'undefined') ? HUNT.contracts[HUNT.step] : null;
    s.textContent = c ? ('The forest took you. ' + c.label + ' · ' + c.region + ' starts again.') : 'The forest took you.';
  }
  _beastHud();
}

function playerRespawn(){
  if(typeof player === 'undefined') return;
  player.dead = false;
  player.deadT = 0;
  player.hp = player.hpMax || 100;
  player.vy = 0; player.onGround = true;
  const pt = (typeof huntRespawnPoint === 'function') ? huntRespawnPoint() : {x:SPAWN.x, z:SPAWN.z};
  player.x = pt.x; player.z = pt.z;
  player.y = (typeof voxGround === 'function') ? voxGround(pt.x, pt.z) : terrainHeight(pt.x, pt.z);
  player.pitch = -0.05;
  if(typeof huntRespawnContract === 'function') huntRespawnContract();
  if(typeof WPN !== 'undefined'){ WPN.aim = 0; WPN.aimHeld = false; WPN.mag = WPN.magSize; WPN.reloadT = 0; WPN.cool = 0; }
  const el = document.getElementById('dead');
  if(el){ el.style.opacity = '0'; setTimeout(()=>{ el.style.display = 'none'; }, 320); }
  const f = document.getElementById('hitflash'); if(f) f.style.opacity = '0';
  _beastHud();
  if(typeof huntHud === 'function') huntHud();
}

function deathUpdate(dt){
  if(typeof player === 'undefined' || !player.dead) return;
  player.deadT = (player.deadT || 0) + dt;
  const left = Math.max(0, Math.ceil(DEATH.down - player.deadT));
  const cd = document.getElementById('deadCount');
  if(cd) cd.textContent = left > 0 ? String(left) : '';
  if(player.deadT >= DEATH.down) playerRespawn();
}
window.__deathUpdate = function(n, dt){ for(let i=0;i<(n||1);i++) deathUpdate(dt||0.04); };

function _beastHud(){
  const el = document.getElementById('hpfill');
  if(!el) return;
  if(typeof player === 'undefined') return;
  if(player.hp === undefined){ player.hp = 100; player.hpMax = 100; }
  const k = Math.max(0, Math.min(1, player.hp / player.hpMax));
  el.style.width = (k*100).toFixed(1) + '%';
  el.style.background = k > 0.55 ? 'linear-gradient(180deg,#8fd06a,#4f8f36)'
                     : k > 0.25 ? 'linear-gradient(180deg,#e2c05a,#a8872a)'
                                : 'linear-gradient(180deg,#e06a4a,#8f2f1e)';
  const num = document.getElementById('hpnum');
  if(num) num.textContent = Math.round(player.hp) + ' / ' + player.hpMax;
}

function updateBeasts(dt){
  if(typeof updateBlobShadows==='function') updateBlobShadows();
  if(typeof updateBlood==='function') updateBlood();
  BEAST.t += dt;
  const px = player.x, pz = player.z;
  for(const a of BEAST.list){
    const c = a.cfg;
    a.t += dt;
    if(!a.alive){
      a.dead += dt;
      if(a.animator && !a.clipDeath){
        a.clipDeath = true;
        const d = a.clips.death;
        if(d && a.animator.clips[d]){ a.animator.play(d, { loop:false, clamp:true }); a.clip = d; }
        // a rig with no death clip kept playing whatever it was doing, which is why a killed
        // boar still galloped on the spot: nothing moves a dead animal's position, so this is
        // the animation alone and stopping it is the whole fix.
        else if(a.animator && a.animator.stopAll) a.animator.stopAll();
      }
      if(a.dead > 90) a.group.visible = false;
      continue;
    }
    const dP = Math.hypot(a.x - px, a.z - pz);
    // ---- the bear hunts the nearest smaller animal, whatever the player is doing
    if(!c.flee && (a.state === 'idle' || a.state === 'wander' || a.state === 'hunt')){
      const near = _nearestPrey(a);
      if(near && near.d < 46){
        a.target = near.a;
        a.state = 'hunt';
      }
    }
    if(a.state === 'hunt' && a.target){
      if(!a.target.alive){ a.target = null; a.state = 'idle'; }
      else {
        const td = Math.hypot(a.target.x - a.x, a.target.z - a.z);
        if(td < 2.3){
          a.state = 'attack'; a.atk = 0; a.atkHit = false;
          a.target.state = 'flee'; a.target.dir = Math.atan2(a.target.x - a.x, a.target.z - a.z);
          a.target.t = 0;
        } else {
          const dir = Math.atan2(a.target.x - a.x, a.target.z - a.z);
          _beastFace(a, a.target.x, a.target.z, dt*4.5);
          _beastStep(a, dir, c.run, dt);
        }
      }
    } else if(a.state === 'attack'){
      a.atk += dt;
      if(!a.atkHit && a.atk > 0.35){
        a.atkHit = true;
        const tgt = a.target;
        if(tgt && tgt.alive && Math.hypot(tgt.x - a.x, tgt.z - a.z) < 3.2){
          tgt.hp -= 1; tgt.lastHurt = BEAST.t;
          if(tgt.hp <= 0){ tgt.alive = false; tgt.dead = 0; }
        } else if(dP < 3.8){
          hurtPlayer(c.dmg);
        }
      }
      if(a.atk > 1.15){ a.state = a.target && a.target.alive ? 'hunt' : 'chase'; a.atk = 0; }
    } else if(a.state === 'chase'){
      // the bear coming for the player
      if(dP < 3.0){
        a.state = 'attack'; a.atk = 0; a.atkHit = false;
      } else {
        const dir = Math.atan2(px - a.x, pz - a.z);
        _beastFace(a, px, pz, dt*5);
        _beastStep(a, dir, c.run, dt);
      }
      if(dP > 60){ a.state = 'idle'; a.t = 0; }
    } else if(a.state === 'flee'){
      const dir = Math.atan2(a.x - px, a.z - pz);
      _beastFace(a, a.x + Math.sin(dir), a.z + Math.cos(dir), dt*6);
      _beastStep(a, dir, c.run, dt);
      if(a.t > 6.5 && dP > 26){ a.state = 'idle'; a.t = 0; }
    } else if(a.state === 'wander'){
      _beastFace(a, a.x + Math.sin(a.dir), a.z + Math.cos(a.dir), dt*2.2);
      if(!_beastStep(a, a.dir, c.walk, dt)) a.dir += 2.1;
      if(a.t > 4 + Math.random()*3){ a.state = 'idle'; a.t = 0; }
    } else {
      // idle: keep an eye out, then wander
      if(c.flee){
        if(dP < c.radius){ a.state = 'flee'; a.t = 0; }
      } else if(dP < c.radius){
        a.state = 'chase'; a.t = 0;
      }
      if(a.state === 'idle' && a.t > 2.5 + Math.random()*3){
        a.state = 'wander'; a.t = 0; a.dir = Math.random()*Math.PI*2;
      }
    }
    // a wounded animal bolts
    if(a.lastHurt && BEAST.t - a.lastHurt < 0.2 && a.state !== 'attack' && a.state !== 'chase' && a.state !== 'hunt'){
      a.state = 'flee'; a.t = 0;
    }
    // clip selection
    const want = _beastClipFor(a);
    if(want) _beastClip(a, want, { loop:true });
    if(a.bleeding > 0){
      a.bleeding -= dt;
      if(Math.hypot(a.x - a.bleedX, a.z - a.bleedZ) > 0.6){
        a.bleedX = a.x; a.bleedZ = a.z;
        if(typeof bloodDrop === 'function') bloodDrop(a.x, a.z, a.cfg.size);
      }
    }
    // the body follows the ground it stands on
    const h = (typeof voxGround === 'function') ? voxGround(a.x, a.z) : terrainHeight(a.x, a.z);
    a.group.position.y = h;
    a.y = h;
  }
  if(BEAST.hurt > 0) BEAST.hurt -= dt;
  _beastHud();
}

function setupBeasts(){
  const spots = [];
  // elk: the open meadow, where the player can see them from the start
  for(let i=0;i<7;i++){
    const ang = srnd()*Math.PI*2, r = 30 + srnd()*55;
    const s = _drySpot(Math.cos(ang)*r, 34 + Math.sin(ang)*r*0.6, 0, 14, 40);
    if(s) spots.push(['elk', s[0], s[1]]);
  }
  // boar: closer in, in cover
  for(let i=0;i<5;i++){
    const ang = srnd()*Math.PI*2, r = 20 + srnd()*45;
    const s = _drySpot(Math.cos(ang)*r, 24 + Math.sin(ang)*r*0.7, 0, 12, 40);
    if(s) spots.push(['boar', s[0], s[1]]);
  }
  // the welcome herd: he opens his eyes on the meadow, so there has to be something alive
  // in the first frame, not forty metres away behind a rise
  for(let i=0;i<4;i++){
    const ws = _drySpot(SPAWN.x + (i-1.5)*11, SPAWN.z - 26 - i*7, 0, 5, 40);
    if(ws) spots.push([i < 2 ? 'elk' : 'boar', ws[0], ws[1]]);
  }
  // the bear: deep in the trees, one, and it is the thing that hunts
  spots.push(['bear', -96, 88]);
  spots.push(['bear', 74, -62]);
  for(const [k, x, z] of spots){
    const y = terrainHeight(x, z);
    if(y < 2 || y > 60) continue;
    spawnBeast(k, x, z, srnd()*Math.PI*2);
  }
}

// Debug: advance the animal simulation with a fixed dt and no rendering. The headless
// browser runs at a few fps, so waiting on wall time never closes a chase; this makes a
// test frame deterministic and repeatable.
window.__stepBeasts = function(n, dt){ for(let i=0;i<(n||1);i++) updateBeasts(dt||0.04); };

// ---------- shooting the big animals ----------
// The hare path in 06-animals.js gives its own body a margin over the ground in front of
// it; these rigs are much larger, so the sphere is generous and the entry point is what
// decides the hit, exactly like the small animals.
const BEAST_HIT = { elk:0.95, boar:0.72, bear:1.15 };

// The hit volume is a capsule standing on the animal, not a small sphere at its middle: a
// boar is about 1.2 m long and 0.8 m tall, and a 0.72 m sphere meant you had to hit its ribs
// and nothing else. The optional `assist` widens it further for a phone thumb: a tap that
// comes within that many metres of the body counts as a hit.
// The tolerance is a CONE as well as a metric radius, and it applies at every range: 5 degrees
// of slack, or the 2.5 m thumb radius, whichever is wider, capped at 6 m. A 0.72 m capsule at
// 50 m subtends 1.4 degrees, which is a fingertip on a phone held at arm's length - nobody makes
// that shot, and the animal just looks unkillable. What makes a long shot hard should be leading
// a moving animal and finding a line through the trees, not pixel precision.
const _capsP = new THREE.Vector3();
const ASSIST_CONE = Math.tan(5*Math.PI/180);
const ASSIST_MAX = 6.0;
function beastRayHit(origin, dir, maxDist, assist){
  let best = null;
  const extra = assist || 0;
  for(const a of BEAST.list){
    if(!a.alive || !a.group.visible) continue;
    const size = a.cfg.size || 1.0;
    const baseR = (BEAST_HIT[a.kind] || 0.72) * size;
    const ground = a.group.position.y;
    const y0 = ground + size*0.30, y1 = ground + size*1.05;
    let bestPerp = 1e9, bestT = -1, bestPt = null, bestR = 0;
    for(let k=0;k<5;k++){
      _capsP.set(a.x, y0 + (y1-y0)*(k/4), a.z);
      const oc = _capsP.clone().sub(origin);
      const t = oc.dot(dir);
      if(t < 0 || t > maxDist) continue;
      const perp = oc.addScaledVector(dir, -t).length();
      if(perp < bestPerp){
        bestPerp = perp; bestT = t; bestPt = _capsP.clone();
        bestR = Math.max(baseR + extra, Math.min(ASSIST_MAX, ASSIST_CONE * t));
      }
    }
    if(bestT < 0 || bestPerp > bestR) continue;
    const entry = Math.max(0, bestT - Math.sqrt(Math.max(0, bestR*bestR - bestPerp*bestPerp)));
    // An assisted shot lands ON the body, not at the point of the ray that happened to pass
    // nearest to it: where it lands is what decides a kill, so it has to be a real body point.
    const point = bestPerp <= baseR ? origin.clone().addScaledVector(dir, bestT) : bestPt.clone();
    if(!best || entry < best.t) best = { animal:a, t:entry, point, perp:bestPerp, direct:bestPerp <= baseR };
  }
  return best;
}

function beastTakeHit(a, point){
  if(!a || !a.alive) return false;
  // WHERE the shot lands decides lethality, not how far away the animal is. A tap always
  // connects (that is the aim assist); a head or upper-chest hit drops the animal, a body hit
  // wounds it, it bolts, it bleeds, and the trail is the hunt. A guaranteed kill would just be
  // a button, and it also pushed every wound out past 25 m.
  const _ground = a.group ? a.group.position.y : (a.y || 0);
  const _size = (a.cfg && a.cfg.size) || 1.0;
  const _rel = (point && typeof point.y === 'number') ? (point.y - _ground) / _size : 0.5;
  const _lethal = _rel >= 0.72;
  if(_lethal) a.hp = 0; else a.hp -= 1;
  a.lastHurt = BEAST.t;
  if(a.hp <= 0){
    a.hp = 0; a.alive = false; a.dead = 0; a.state = 'dead'; a.target = null;
    ANI.down++; if(typeof updateScoreHud === 'function') updateScoreHud();
    // a dead animal is a dead animal: the contract has to hear about it from here,
    // because this is the only place a rig can die
    if(typeof huntOnKill === 'function') huntOnKill(a);
    if(typeof campAward === 'function') campAward(a);
    return true;
  }
  // wounded: it bleeds, and the trail is what lets the player follow it
  a.bleeding = 12;
  a.bleedX = a.x; a.bleedZ = a.z;
  if(typeof bloodDrop === 'function') bloodDrop(a.x, a.z, a.cfg.size);
  // prey bolts, the bear turns on you
  if(a.cfg.flee){ a.state = 'flee'; a.t = 0; a.dir = Math.atan2(a.x - player.x, a.z - player.z); }
  else { a.state = 'chase'; a.t = 0; }
  return false;
}


// ---------- blob shadows under the animals ----------
// A cast shadow from these rigs never reaches the ground (measured: switching a boar's
// casters off changes 18 pixels, all on its own body), so every animal read as a sticker
// pasted on the grass. This is the cheap answer that works on any device: one instanced
// mesh of soft ellipses laid flat on the terrain, one draw call for every animal, faded
// by shrinking as the animal leaves the ground and skipped past 60 m.
const BLOB = { mesh:null, cap:96, n:0 };
function blobTexture(){
  const S=64, cv=document.createElement('canvas'); cv.width=cv.height=S;
  const c=cv.getContext('2d');
  const g=c.createRadialGradient(S/2,S/2,1,S/2,S/2,S/2);
  // a solid core with a short soft edge: the first version faded from the centre out, so
  // the middle of the blob was the faintest part of it and the shadow read as damp grass
  g.addColorStop(0.00,'rgba(255,255,255,1.00)');
  g.addColorStop(0.42,'rgba(255,255,255,0.92)');
  g.addColorStop(0.62,'rgba(255,255,255,0.62)');
  g.addColorStop(0.82,'rgba(255,255,255,0.24)');
  g.addColorStop(1.00,'rgba(255,255,255,0.00)');
  c.fillStyle=g; c.beginPath(); c.arc(S/2,S/2,S/2,0,7); c.fill();
  const t=new THREE.CanvasTexture(cv); t.minFilter=THREE.LinearMipmapLinearFilter; return t;
}
function setupBlobShadows(){
  if(BLOB.mesh || typeof scene==='undefined') return;
  const g=new THREE.PlaneGeometry(1,1); g.rotateX(-Math.PI/2);
  const m=new THREE.MeshBasicMaterial({ map:blobTexture(), transparent:true, depthWrite:false,
    color:0x0d120b, opacity:0.74, fog:true, polygonOffset:true, polygonOffsetFactor:-3, polygonOffsetUnits:-4 });
  BLOB.mesh=new THREE.InstancedMesh(g, m, BLOB.cap);
  BLOB.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  BLOB.mesh.frustumCulled=false;
  BLOB.mesh.name='blob_shadows';
  BLOB.mesh.count=0;
  scene.add(BLOB.mesh);
}
function updateBlobShadows(){
  if(!BLOB.mesh) return;
  let n=0;
  const list = (typeof BEAST!=='undefined') ? BEAST.list : [];
  for(let i=0;i<list.length && n<BLOB.cap;i++){
    const a=list[i];
    if(!a || !a.group || !a.group.visible) continue;
    const dx=a.x-player.x, dz=a.z-player.z;
    if(dx*dx+dz*dz > 3600) continue;
    const ground=terrainHeight(a.x, a.z);
    const lift=Math.max(0, a.y - ground);
    if(lift > 1.6) continue;
    const k=1-lift/1.6;
    const size=(a.cfg && a.cfg.size) ? a.cfg.size : 1.0;
    let sx = a.x - sun.position.x, sz = a.z - sun.position.z;
    const sl = Math.hypot(sx, sz) || 1; sx/=sl; sz/=sl;
    const off = 0.55*size*k;
    const long = 2.35*size*(0.55+0.45*k), wide = 1.45*size*(0.55+0.45*k);
    _m4.compose(_tr.set(a.x + sx*off, ground+0.035, a.z + sz*off),
                _q.setFromEuler(_eu.set(0, Math.atan2(sx, sz), 0)),
                _sc.set(wide, 1, long));
    BLOB.mesh.setMatrixAt(n, _m4);
    n++;
  }
  BLOB.mesh.count=n;
  BLOB.n=n;
  if(BLOB.mesh.instanceMatrix) BLOB.mesh.instanceMatrix.needsUpdate=true;
}


// ---------- blood trail ----------
// A wounded animal leaves a trail the player can follow: that is what makes a hit that does
// not kill worth anything. One instanced mesh, one draw call, a pool of drops that fade out
// after half a minute, laid flat on the terrain like the blob shadows.
const BLOOD = { mesh:null, cap:120, next:0, drops:[] };
function bloodTexture(){
  const S=32, cv=document.createElement('canvas'); cv.width=cv.height=S;
  const c=cv.getContext('2d');
  const g=c.createRadialGradient(S/2,S/2,1,S/2,S/2,S/2);
  g.addColorStop(0.00,'rgba(255,255,255,0.95)');
  g.addColorStop(0.55,'rgba(255,255,255,0.55)');
  g.addColorStop(1.00,'rgba(255,255,255,0.00)');
  c.fillStyle=g; c.beginPath(); c.arc(S/2,S/2,S/2,0,7); c.fill();
  const t=new THREE.CanvasTexture(cv); t.minFilter=THREE.LinearMipmapLinearFilter; return t;
}
function setupBlood(){
  if(BLOOD.mesh || typeof scene==='undefined') return;
  const g=new THREE.PlaneGeometry(1,1); g.rotateX(-Math.PI/2);
  const m=new THREE.MeshBasicMaterial({ map:bloodTexture(), transparent:true, depthWrite:false,
    color:0x74170f, opacity:0.95, fog:true, polygonOffset:true, polygonOffsetFactor:-4, polygonOffsetUnits:-6 });
  BLOOD.mesh=new THREE.InstancedMesh(g, m, BLOOD.cap);
  BLOOD.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  BLOOD.mesh.frustumCulled=false;
  BLOOD.mesh.name='blood_trail';
  BLOOD.mesh.count=0;
  scene.add(BLOOD.mesh);
}
function bloodDrop(x, z, size){
  const ground=terrainHeight(x, z);
  if(ground < 1.2) return;
  BLOOD.drops.push({ x:x, z:z, y:ground+0.03, t:BEAST.t, s:(size||1)*(0.40+Math.random()*0.20) });
  if(BLOOD.drops.length > BLOOD.cap) BLOOD.drops.shift();
}
function updateBlood(){
  if(!BLOOD.mesh) return;
  const life=28;
  BLOOD.drops = BLOOD.drops.filter(function(d){ return BEAST.t - d.t < life; });
  let n=0;
  for(const d of BLOOD.drops){
    const age=(BEAST.t - d.t)/life;
    const k=Math.max(0.15, 1-age);
    _m4.compose(_tr.set(d.x, d.y, d.z), _q.setFromEuler(_eu.set(0, 0, 0)), _sc.set(d.s*k, 1, d.s*k));
    BLOOD.mesh.setMatrixAt(n, _m4);
    n++;
  }
  BLOOD.mesh.count=n;
  if(BLOOD.mesh.instanceMatrix) BLOOD.mesh.instanceMatrix.needsUpdate=true;
}

// ---------- credits ----------
// CC-BY-4.0 requires the attribution to travel with the work, so it lives in the game,
// not only in a report.
const CREDITS_HTML = [
  ['bear','Realistic Animated Bear 3D Model','WildMesh 3D','https://sketchfab.com/3d-models/realistic-animated-bear-3d-model-bffc3c87d2d148ff8533e1cc8a11c9f1','https://sketchfab.com/WildMesh_3D'],
  ['elk','Realistic Animated Elk 3D Model','WildMesh 3D','https://sketchfab.com/3d-models/realistic-animated-elk-3d-model-787834f9caa2474d9f1814b807c072d7','https://sketchfab.com/WildMesh_3D'],
  ['boar','Wild Boar - Male','Dakta.Grower.Nzl','https://sketchfab.com/3d-models/wild-boar-male-12f708036ee4452b96c0352acb1c6fbf','https://sketchfab.com/Dakta.Grower.Nzl']
];

function setupCredits(){
  const btn = document.getElementById('creditBtn');
  const panel = document.getElementById('creditPanel');
  const list = document.getElementById('creditList');
  const close = document.getElementById('creditClose');
  if(!btn || !panel) return;
  if(list && !list.childNodes.length){
    for(const [key, title, by, url, byUrl] of CREDITS_HTML){
      const p = document.createElement('p');
      p.innerHTML = key.toUpperCase() + ' - This work is based on &quot;' + title + '&quot; (' + url + ') by ' + by + ' (' + byUrl + ') licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/)';
      list.appendChild(p);
    }
    const nm = document.createElement('p');
    nm.id = 'creditName';
    nm.textContent = document.title;
    list.insertBefore(nm, list.firstChild);
    const p = document.createElement('p');
    p.innerHTML = 'Engine: three.js r144, MIT. Trees, rocks, deadwood and ground decals: CC0.';
    list.appendChild(p);
  }
  btn.addEventListener('click', ()=>{ panel.style.display = 'block'; });
  if(close) close.addEventListener('click', ()=>{ panel.style.display = 'none'; });
}
if(typeof document !== 'undefined' && document.getElementById('creditBtn')) setupCredits();


// ---------- the Hunt Log: four contracts by region, one HUD line, progress kept across a reload ----------
const HUNT = {
  KEY: 'garoForestHunt.v1',
  step: 0,
  counts: [0,0,0,0],
  bannerT: 0, hudT: 0,
  quarry: [], tracks: [],
  // region anchors measured on the island: the meadow is the open grassland south of spawn,
  // the ridge is the 60m hill, the forest is the bear's home ground, the cliffs are found by marching to the coast
  regions: { MEADOW:[20,90], RIDGE:[148,-180], FOREST:[-110,95], CLIFFS:[0,0] },
  // every contract is a scanned rig: boar, bear, elk, then the old bear. Nothing box-shaped
  // is ever quarry, and there is no stand-in if a rig is missing.
  contracts: [
    {label:'BOAR', kind:'boar', need:2, region:'THE MEADOW',    key:'MEADOW'},
    {label:'THE BEAR', kind:'bear', need:1, region:'THE DEEP FOREST', key:'FOREST'},
    {label:'ELK', kind:'elk', need:1, region:'THE PINE RIDGE', key:'RIDGE'},
    {label:'THE OLD ONE', kind:'bear', need:1, region:'THE CLIFFS', key:'CLIFFS', big:true},
    // two more after the cliffs, so the log does not end after four: a herd on the ridge and
    // a second bear in the forest, both with the rigs the world already has
    {label:'THE HERD', kind:'elk', need:2, region:'THE PINE RIDGE', key:'RIDGE'},
    {label:'THE FOREST BEAR', kind:'bear', need:1, region:'THE DEEP FOREST', key:'FOREST'}
  ]
};

function huntRegion(key){ const r = HUNT.regions[key]; return {x:r[0], z:r[1]}; }

// find the cliffiest stretch of coast: march out on every bearing, keep the last land, and score it by
// how much of a cliff the coast weight says it is. The first land before the sea can be a dead wood; this
// picks the stretch that actually drops away.
function huntCoastAnchor(){
  let best = null, bestScore = -1;
  for(let a = 0.1; a < Math.PI*2; a += 0.12){
    const dx = Math.cos(a), dz = Math.sin(a);
    let last = null;
    for(let r = 200; r < 730; r += 8){
      const x = dx*r, z = dz*r, h = terrainHeight(x,z);
      if(h > 1.2) last = {x, z, h};
      else if(last) break;
    }
    if(!last || last.h < 6) continue;
    const ci = coastInfo(last.x, last.z);
    const score = ci.cw * Math.min(1, last.h/20);
    if(score > bestScore){ bestScore = score; best = {x:last.x, z:last.z, h:last.h, cw:ci.cw}; }
  }
  return best || {x:200, z:200};
}

function huntLoad(){
  try{
    const raw = localStorage.getItem(HUNT.KEY); if(!raw) return;
    const o = JSON.parse(raw);
    if(typeof o.step === 'number') HUNT.step = Math.max(0, Math.min(HUNT.contracts.length, o.step|0));
    if(Array.isArray(o.counts)) HUNT.counts = HUNT.contracts.map((c,i)=> (o.counts[i]|0) || 0);
  }catch(e){}
}
function huntSave(){
  try{ localStorage.setItem(HUNT.KEY, JSON.stringify({step:HUNT.step, counts:HUNT.counts})); }catch(e){}
}

function huntClearQuarry(){
  const set = new Set(HUNT.quarry);
  for(const a of HUNT.quarry){
    a.alive = false;
    if(a.group && a.group.parent) a.group.parent.remove(a.group);
    if(typeof _glbRelease === 'function') try{ _glbRelease(a); }catch(e){}
  }
  if(set.size){
    if(typeof ANI !== 'undefined' && ANI.list) ANI.list = ANI.list.filter(a=>!set.has(a));
    if(typeof BEAST !== 'undefined' && BEAST.list) BEAST.list = BEAST.list.filter(a=>!set.has(a));
  }
  HUNT.quarry.length = 0;
  for(const t of HUNT.tracks){ if(t.parent) t.parent.remove(t); }
  HUNT.tracks.length = 0;
}

// a line of tracks on the ground near the region anchor: something to follow in
function huntSpawnTracks(r){
  const mat = new THREE.MeshBasicMaterial({color:0x140d06, transparent:true, opacity:0.62, depthWrite:false,
    polygonOffset:true, polygonOffsetFactor:-4, polygonOffsetUnits:-4});
  const geo = new THREE.CircleGeometry(0.24, 8);
  let ang = Math.random()*Math.PI*2;
  let x = r.x + Math.cos(ang)*44, z = r.z + Math.sin(ang)*44;
  for(let i=0;i<12;i++){
    ang += (Math.random()-0.5)*0.45;
    x += Math.cos(ang)*2.3; z += Math.sin(ang)*2.3;
    const h = terrainHeight(x,z); if(h < 2.2) break;
    const m = new THREE.Mesh(geo, mat);
    m.rotation.x = -Math.PI/2; m.rotation.z = ang;
    m.position.set(x, h + 0.03, z);
    m.scale.set(1, 1.9, 1);
    m.renderOrder = 1;
    World.group.add(m); HUNT.tracks.push(m);
  }
}

function huntSpawnQuarry(){
  huntClearQuarry();
  const c = HUNT.contracts[HUNT.step]; if(!c) return;
  const r = huntRegion(c.key);
  const n = c.big ? 1 : Math.min(4, c.need + 1);
  // the cliff anchor is the last land before the sea, so bias spawns inland or they all land in the water
  const inLen = Math.max(0.001, Math.hypot(r.x, r.z));
  const inX = -r.x/inLen, inZ = -r.z/inLen;
  for(let i=0;i<n;i++){
    let x = r.x, z = r.z;
    for(let tries=0; tries<14; tries++){
      const ang = Math.random()*Math.PI*2, rad = 8 + Math.random()*24;
      const tx = r.x + inX*(10 + Math.random()*20) + Math.cos(ang)*rad*0.45;
      const tz = r.z + inZ*(10 + Math.random()*20) + Math.sin(ang)*rad*0.45;
      if(terrainHeight(tx,tz) >= 2.6){ x = tx; z = tz; break; }
      x = r.x + inX*(18 + tries*3); z = r.z + inZ*(18 + tries*3);
    }
    if(terrainHeight(x,z) < 2.2) continue;
    // the real rig, or nothing. A box bear standing in for a missing GLB is worse than
    // an empty forest, so a failed spawn leaves the contract short and says so.
    const a = (typeof spawnBeast === 'function') ? spawnBeast(c.kind, x, z, Math.random()*Math.PI*2) : null;
    if(!a){ console.warn('quarry rig missing for ' + c.kind); continue; }
    if(c.big){ a.hp = 5; a.hpMax = 5; a.big = true; a.group.scale.multiplyScalar(1.16); }
    a.quarry = true;
    HUNT.quarry.push(a);
  }
  huntSpawnTracks(r);
}

// where the player comes back after a mauling: the ground the current contract lives on,
// far enough inland that he is not standing in the sea or on a cliff edge
function huntRespawnPoint(){
  const c = HUNT.contracts[HUNT.step];
  const r = c ? huntRegion(c.key) : {x:SPAWN.x, z:SPAWN.z};
  const L = Math.max(0.001, Math.hypot(r.x, r.z));
  const ix = -r.x/L, iz = -r.z/L;
  for(let k=0;k<18;k++){
    const d = 16 + k*4;
    const x = r.x + ix*d, z = r.z + iz*d;
    if(terrainHeight(x,z) >= 2.6 && !blockedAt(x,z)) return {x, z};
  }
  return {x:SPAWN.x, z:SPAWN.z};
}

// death restarts the contract you were on, and only that one: the contracts you have
// already cleared stay cleared
function huntRespawnContract(){
  if(HUNT.step < HUNT.contracts.length){
    HUNT.counts[HUNT.step] = 0;
    huntSave();
    huntSpawnQuarry();
  }
  huntHud();
}

function huntBanner(text){
  HUNT.bannerT = 2.5;
  const el = document.getElementById('banner');
  if(el){ el.textContent = text; el.style.opacity = '1'; }
}

function huntOnKill(a){
  const c = HUNT.contracts[HUNT.step];
  if(!c || !a) return;
  if(a.kind !== c.kind) return;
  if(!!c.big !== !!a.big) return;                  // only the old bear answers the last contract
  HUNT.counts[HUNT.step] = Math.min(c.need, (HUNT.counts[HUNT.step]||0) + 1);
  if(HUNT.counts[HUNT.step] >= c.need){
    HUNT.step++;
    huntSave();
    if(HUNT.step >= HUNT.contracts.length){
      huntBanner('SEASON COMPLETE\nTHE ISLAND IS YOURS');
    } else {
      const nx = HUNT.contracts[HUNT.step];
      huntBanner('CLEARED\nNEXT: ' + nx.label + ' \u00b7 ' + nx.region);
      huntSpawnQuarry();
    }
  } else {
    huntSave();
    huntBanner(c.label + '  ' + HUNT.counts[HUNT.step] + ' / ' + c.need);
  }
  huntHud();
}

function huntHud(){
  const el = document.getElementById('huntText'), ar = document.getElementById('huntArrow');
  if(!el) return;
  const c = HUNT.contracts[HUNT.step];
  if(!c){
    el.textContent = 'SEASON COMPLETE  \u00b7  THE ISLAND IS YOURS';
    if(ar) ar.style.display = 'none';
    return;
  }
  const r = huntRegion(c.key);
  const dx = r.x - player.x, dz = r.z - player.z;
  const dist = Math.round(Math.hypot(dx,dz));
  el.textContent = 'HUNT ' + (HUNT.step+1) + '/' + HUNT.contracts.length +
    '  \u00b7  ' + c.label + ' ' + (HUNT.counts[HUNT.step]||0) + '/' + c.need +
    '  \u00b7  ' + c.region + ' ' + dist + 'm';
  if(ar){
    ar.style.display = '';
    const want = Math.atan2(-dx, -dz);              // world yaw that faces the anchor
    const rel = want - player.yaw;
    ar.style.transform = 'rotate(' + (-rel*180/Math.PI).toFixed(0) + 'deg)';
  }
}

function huntUpdate(dt){
  if(HUNT.bannerT > 0){
    HUNT.bannerT -= dt;
    if(HUNT.bannerT <= 0){ const el = document.getElementById('banner'); if(el) el.style.opacity = '0'; }
  }
  HUNT.hudT += dt;
  if(HUNT.hudT > 0.2){ HUNT.hudT = 0; huntHud(); }
}

function huntSetup(){
  const c = huntCoastAnchor(); HUNT.regions.CLIFFS = [c.x, c.z];
  huntLoad();
  huntSpawnQuarry();
  huntHud();
}


// ---------- survival: teaches itself, never traps you, no menus ----------
const SURV = { hold: 0, txt: '', lastChase: false, lostAt: -99, stuckT: 0, t: 0 };

function survSay(text, secs){
  const el = document.getElementById('hint');
  if(!el) return;
  if(SURV.txt !== text){ SURV.txt = text; el.textContent = text; }
  el.style.opacity = '0.95';
  SURV.hold = secs;
}

function survStuck(dt){
  // if the player ends up inside something, slide him back out instead of leaving him there
  if(typeof blockedAt !== 'function') return;
  if(blockedAt(player.x, player.z)){
    SURV.stuckT += dt;
    if(SURV.stuckT > 1.2){
      for(let r=0.8; r<=4.0; r+=0.8){
        for(let k=0;k<12;k++){
          const a = k/12*Math.PI*2;
          const x = player.x+Math.sin(a)*r, z = player.z+Math.cos(a)*r;
          if(!blockedAt(x,z)){
            player.x = x; player.z = z;
            player.y = terrainHeight(x,z);
            SURV.stuckT = 0;
            return;
          }
        }
      }
      SURV.stuckT = 0;
    }
  } else SURV.stuckT = 0;
}

function survivalUpdate(dt){
  SURV.t += dt;
  if(!SURV.init){
    SURV.init = true;
    survSay('left side walks \u00b7 right side looks \u00b7 FIRE shoots \u00b7 AIM steadies the shot', 14);
  }
  const el = document.getElementById('hint');
  if(el && SURV.hold > 0){
    SURV.hold -= dt;
    if(SURV.hold <= 0) el.style.opacity = '0';
  }
  survStuck(dt);
  if(typeof ANI === 'undefined' || !ANI.list) return;

  let chasing = null, seen = null, closest = null;
  for(const a of ANI.list){
    if(!a.alive || a.dead) continue;
    const d = Math.hypot(a.x-player.x, a.z-player.z);
    if(!closest || d < closest.d) closest = {a, d};
    if(a.state === 'chase' && d < 45 && !chasing) chasing = a;
    if(a.det > 0.55 && d < 40 && (!seen || a.det > seen.det)) seen = {a, d};
  }
  // just got swiped: the one thing he needs to know is to get up and go
  if(typeof ANI !== 'undefined' && ANI.t - (window.__lastSwipe || -99) < 1.6){
    survSay('it knocked you down - RUN', 1.4);
    SURV.lastChase = !!chasing;
    return;
  }
  // the bear letting go is the one moment worth saying out loud
  if(SURV.lastChase && !chasing){
    SURV.lastChase = false;
    survSay('it lost you - stay behind cover', 3.0);
    return;
  }
  if(chasing){
    SURV.lastChase = true;
    survSay('RUN - get a trunk between you', 1.0);
    return;
  }
  if(seen){
    survSay(seen.a.kind === 'bear' ? 'IT SEES YOU - break the line of sight'
                                   : 'it has seen you - stand still and it freezes', 1.0);
    return;
  }
  // nothing is looking at you: nudge him toward the next animal when he is close to one
  if(closest && closest.d < 26 && SURV.t > 18 && SURV.hold <= 0){
    survSay('track it: the arrow points at your quarry', 2.6);
  }
}


// ---------- boot ----------
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({canvas:canvas, antialias:false, powerPreference:'high-performance'});
renderer.setClearColor(0xa8cfee, 1);
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;   // refreshed on alternate frames
let shFrame = 0;
renderer.toneMapping = THREE.NoToneMapping;
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0xb4d4ee, 0.0060);   // bright blue haze: Minecraft reads blue, not grey

const camera = new THREE.PerspectiveCamera(72, 1, 0.08, 4200);

function resize(){
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w/h; camera.updateProjectionMatrix();
}
// a phone reports a device pixel ratio of 3, and this scene is fill-rate bound: at PR 1.6
// the shadow pass and the sky alone cost more than the frame budget. Measured on the test
// rig, halving the pixel count more than doubled the frame rate. 1.25 is the cap; the
// adaptive step below takes it further down if the frame rate still misses 30.
let PR = Math.min(window.devicePixelRatio||1, 1.25);
// RENDER SCALE: the frame is fill-rate bound, not geometry bound (measured: quartering the
// pixels gave 4.8x on the scene pass). RS renders into a smaller drawing buffer and lets the
// browser upscale the canvas, the cheapest real win available on a phone.
// #rs=0.5 in the address, or window.__setRS(0.5) from a driver.
let RS = (()=>{ const m=/[#&]rs=([0-9.]+)/.exec(location.href); return m ? Math.max(0.25, Math.min(1, +m[1])) : 1.0; })();
function applyPR(){ renderer.setPixelRatio(PR*RS); resize(); }
window.__setRS = (v)=>{ RS = Math.max(0.25, Math.min(1, +v||1)); applyPR(); return RS; };
window.__getRS = ()=>RS;
// ---- post: one desaturation pass, after tone mapping ----
// Every albedo in the world was graded down to 0.14-0.24 saturation and the frame still
// measured 0.63: the green is manufactured downstream, by a warm sun through ACES and
// then the sRGB encode pulling the darks apart. So the cut happens where it is made.
const POST = { on:true, k:0.03, rt:null, scene:null, cam:null, quad:null, w:0, h:0 };   // the desat pass was fighting the bright palette
function postInit(){
  POST.scene = new THREE.Scene();
  POST.cam = new THREE.OrthographicCamera(-1,1,1,-1,0,1);
  POST.quad = new THREE.Mesh(new THREE.PlaneGeometry(2,2), new THREE.ShaderMaterial({
    uniforms:{ tDiffuse:{value:null}, uDesat:{value:POST.k} },
    vertexShader:'varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position.xy,0.0,1.0); }',
    fragmentShader:[
      'uniform sampler2D tDiffuse; uniform float uDesat; varying vec2 vUv;',
      'void main(){',
      '  vec3 c = texture2D(tDiffuse, vUv).rgb;',
      '  float l = dot(c, vec3(0.2126,0.7152,0.0722));',
      '  c = mix(c, vec3(l), uDesat);',
      '  c = pow(max(c, vec3(0.0)), vec3(1.0/2.2));',
      '  gl_FragColor = vec4(c, 1.0);',
      '}'].join('\n'),
    depthTest:false, depthWrite:false
  }));
  POST.scene.add(POST.quad);
}
function postSize(){
  const v = new THREE.Vector2(); renderer.getDrawingBufferSize(v);
  if(POST.rt && POST.w===v.x && POST.h===v.y) return;
  POST.w = v.x; POST.h = v.y;
  if(POST.rt) POST.rt.dispose();
  POST.rt = new THREE.WebGLRenderTarget(v.x, v.y, {minFilter:THREE.LinearFilter, magFilter:THREE.LinearFilter, depthBuffer:true, stencilBuffer:false});
}
function postRender(){
  if(!POST.on){ renderer.render(scene, camera); return; }
  postSize();                       // creates the target on the first frame: checking
                                    // POST.rt before calling this fell back to the plain
                                    // render forever and the pass never ran
  if(!POST.rt){ renderer.render(scene, camera); return; }
  renderer.setRenderTarget(POST.rt);
  renderer.render(scene, camera);
  // the counts belong to the scene pass, not to the full-screen quad that follows it
  window.__perfScene = { calls: renderer.info.render.calls, tris: renderer.info.render.triangles };
  renderer.setRenderTarget(null);
  POST.quad.material.uniforms.tDiffuse.value = POST.rt.texture;
  POST.quad.material.uniforms.uDesat.value = POST.k;
  renderer.render(POST.scene, POST.cam);
}

applyPR();
window.addEventListener('resize', resize);
window.addEventListener('orientationchange', ()=>setTimeout(resize,150));

// lights
const hemi = new THREE.HemisphereLight(0xc2d6e4, 0x4b5450, 0.30);
scene.add(hemi);
// a phone screen in daylight turns a crushed shadow into mud, so the floor of the
// exposure is held up a little: enough to keep a dark stand readable, not enough to
// flatten the mood
const amb = new THREE.AmbientLight(0x4c5566, 0.14);   // shadows read cool blue, not black and not green
scene.add(amb);
const sun = new THREE.DirectionalLight(0xffcf96, 2.20);   // low and warm: the light has to beat the fill or nothing casts
sun.position.copy(SUN_OFFSET);
sun.castShadow = true;
// 2048 cost more than everything else in the frame put together: the shadow pass draws the
// scene a second time and this is a phone target. 1024 measured +49% frame rate on the rig.
sun.shadow.mapSize.set(1024,1024);
// autoUpdate re-renders the shadow map EVERY frame whatever needsUpdate says, so the pass
// was drawing 520 calls a second time, every frame: measured at 58% of the whole frame.
// Off, and the loop asks for a refresh on its own cadence.
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.needsUpdate = true;
sun.shadow.camera.left = -40; sun.shadow.camera.right = 40;
sun.shadow.camera.top = 40; sun.shadow.camera.bottom = -40;
sun.shadow.camera.near = 1; sun.shadow.camera.far = 300;
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = 0.030;
sun.shadow.camera.updateProjectionMatrix();
scene.add(sun);
scene.add(sun.target);
const fill = new THREE.DirectionalLight(0x9fc4dd, 0.22);
fill.position.set(60, 30, -70);
scene.add(fill);

// world
const sky = buildSky();
scene.add(sky);
const clouds = buildClouds();
scene.add(clouds);
const sea = buildSea();
scene.add(sea.mesh);
scene.add(buildRiverBed());
const water = buildWater();
scene.add(water.mesh);
scene.add(World.group);
// (the near ring is queued in 05b-boot, after the asset table is filled: building chunks
// here read rock_09 before its row existed)
scene.add(buildCave());


/* ---------- sound: everything synthesised in code, no files ---------- */
/* Own module. Reads game state, never changes another module. Guards every entry
   point, so a failure here leaves the game running, silent. */
(function(){
  'use strict';
  var AU;
  try { AU = { on:false, ctx:null, n:0, err:null }; } catch(e){ return; }

  // ---------- random: one small fast generator, reseeded per sound ----------
  var _s = 22222;
  function rnd(){ _s = (_s * 1664525 + 1013904223) & 0x7fffffff; return _s / 0x7fffffff; }
  function rr(a,b){ return a + (b-a)*rnd(); }

  // ---------- the graph: four buses into a master into a soft limiter ----------
  var B = {};
  function graph(c){
    var lim = c.createDynamicsCompressor();
    lim.threshold.value = -3.0; lim.knee.value = 2; lim.ratio.value = 20;
    lim.attack.value = 0.002; lim.release.value = 0.10;
    var clip = c.createWaveShaper();
    var n = 2048, cur = new Float32Array(n);
    for(var i=0;i<n;i++){ var x = i/(n-1)*2-1; cur[i] = Math.tanh(x*1.35)*0.92; }
    clip.curve = cur; clip.oversample = '2x';
    var master = c.createGain(); master.gain.value = 0.9;
    master.connect(lim); lim.connect(clip); clip.connect(c.destination);
    B.master = master;
    var an = c.createAnalyser(); an.fftSize = 2048;
    master.connect(an); B.meter = an;
    B.weapon = c.createGain(); B.weapon.gain.value = 1.0;
    B.foot   = c.createGain(); B.foot.gain.value = 0.85;
    B.amb    = c.createGain(); B.amb.gain.value = 0.12;
    B.animal = c.createGain(); B.animal.gain.value = 0.80;
    [B.weapon,B.foot,B.amb,B.animal].forEach(function(g){ g.connect(master); });
    // one small generated hall for the weapon and the far layer: a forest is not a dry room
    var len = Math.floor(c.sampleRate * 1.1), ir = c.createBuffer(2, len, c.sampleRate);
    for(var ch=0; ch<2; ch++){
      var d = ir.getChannelData(ch);
      for(var k=0;k<len;k++){
        var t = k/len, v = (rnd()*2-1) * Math.pow(1-t, 3.2);
        if(k < c.sampleRate*0.02) v *= 0.25;          // no hard front edge
        d[k] = v * 0.5;
      }
      // a few early slaps off trunks
      for(var e=0;e<6;e++){
        var p = Math.floor(c.sampleRate * (0.05 + rnd()*0.5));
        if(p < len) d[p] += (rnd()*2-1) * 0.5 * (1-e/7);
      }
    }
    var conv = c.createConvolver(); conv.buffer = ir;
    var send = c.createGain(); send.gain.value = 0.55;
    B.verb = c.createGain(); B.verb.gain.value = 0.5;
    send.connect(conv); conv.connect(B.verb); B.verb.connect(master);
    B.send = send;
    // noise sources, made once and reused with a random offset every time
    B.noise = [c.createBuffer(2, c.sampleRate*2, c.sampleRate), c.createBuffer(2, c.sampleRate*3, c.sampleRate)];
    for(var b=0;b<2;b++){
      for(var ch2=0;ch2<2;ch2++){
        var dd = B.noise[b].getChannelData(ch2), acc = 0;
        for(var j=0;j<dd.length;j++){
          var w = rnd()*2-1;
          acc = acc*0.94 + w*0.06;                     // 1 = pink-ish, 0 = white
          dd[j] = b ? acc*3.4 : w;
        }
      }
    }
  }

  function noise(white){ return B.noise[white?0:1]; }
  function src(white, when, dur){
    var s = AU.ctx.createBufferSource(), buf = noise(white);
    s.buffer = buf; s.loop = true;
    s.playbackRate.value = rr(0.94, 1.06);
    s.start(when, rnd()*Math.max(0.01, buf.duration-0.05));
    s.stop(when + dur + 0.05);
    return s;
  }
  function env(when, peak, a, d){
    var g = AU.ctx.createGain();
    g.gain.setValueAtTime(0.0001, when);
    g.gain.linearRampToValueAtTime(peak, when + a);
    g.gain.exponentialRampToValueAtTime(0.0001, when + a + d);
    return g;
  }
  function filt(type, f, q){
    var b = AU.ctx.createBiquadFilter();
    b.type = type; b.frequency.value = f; if(q !== undefined) b.Q.value = q;
    return b;
  }
  function pan(v){
    if(!AU.ctx.createStereoPanner) return null;
    var p = AU.ctx.createStereoPanner(); p.pan.value = Math.max(-1, Math.min(1, v)); return p;
  }
  function out(node, bus, wet){
    if(wet && B.send){ var s = AU.ctx.createGain(); s.gain.value = wet; node.connect(s); s.connect(B.send); }
    node.connect(bus);
  }

  // ---------- unlock: nothing sounds until the player touches the page ----------
  var armed = false;
  function unlock(){
    if(AU.on) return;
    var AC = window.AudioContext || window.webkitAudioContext;
    if(!AC) return;
    try {
      if(!AU.ctx){
        // the page loader may already have created the context inside the player's first
        // touch; adopt it rather than making a second one that starts suspended
        AU.ctx = window.__audioCtx || new AC({ latencyHint:"interactive" });
        graph(AU.ctx);
      }
      AU.on = true;
      nudge(0);
    } catch(e){ AU.err = String(e && e.message || e); }
  }
  // browsers can leave a context suspended for a moment after the gesture; keep
  // asking while the player is touching the page, then stop
  function nudge(i){
    if(!AU.ctx) return;
    if(AU.ctx.state === 'suspended') AU.ctx.resume().catch(function(){});
    if(i < 12 && AU.ctx.state !== 'running') setTimeout(function(){ nudge(i + 1); }, 180);
  }
  function gesture(){
    unlock();
    if(AU.on && AU.ctx && AU.ctx.state === 'running'){
      window.removeEventListener('pointerdown', gesture, true);
      window.removeEventListener('keydown', gesture, true);
      window.removeEventListener('touchstart', gesture, true);
    }
  }
  // if the loader already made a context from an earlier touch, adopt it now
  if(window.__audioCtx){ try{ unlock(); }catch(e){ AU.err = String(e && e.message || e); } }
  window.addEventListener('pointerdown', gesture, true);
  window.addEventListener('keydown', gesture, true);
  window.addEventListener('touchstart', gesture, true);
  document.addEventListener('visibilitychange', function(){
    if(!document.hidden && AU.on && AU.ctx && AU.ctx.state === 'suspended') AU.ctx.resume().catch(function(){});
  });

  // ---------- small mechanical pieces ----------
  // a click: a noise band that rings for a few tens of milliseconds
  function click(t, f, q, gain, dec, bus, wet, p){
    var s = src(true, t, dec + 0.02), b = filt('bandpass', f, q), g = env(t, gain, 0.001, dec);
    s.connect(b); b.connect(g);
    if(p !== undefined && pan(p)){ var pn = pan(p); g.connect(pn); out(pn, bus || B.weapon, wet); }
    else out(g, bus || B.weapon, wet);
    AU.n++;
  }
  // a thunk: a body hitting a body - a short pitch drop plus a dull knock
  function thunk(t, f0, f1, gain, dec, bus, wet, p){
    var c = AU.ctx, o = c.createOscillator(), g = env(t, gain, 0.002, dec);
    o.type = 'sine';
    o.frequency.setValueAtTime(f0, t);
    o.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t + dec);
    o.start(t); o.stop(t + dec + 0.05);
    o.connect(g);
    var n = src(false, t, dec), lp = filt('lowpass', 900, 0.7), ng = env(t, gain * 0.5, 0.002, dec * 0.6);
    n.connect(lp); lp.connect(ng);
    var mix = c.createGain(); mix.gain.value = 1;
    g.connect(mix); ng.connect(mix);
    if(p !== undefined && pan(p)){ var pn = pan(p); mix.connect(pn); out(pn, bus || B.weapon, wet); }
    else out(mix, bus || B.weapon, wet);
    AU.n += 2;
  }
  // a piece of steel: two resonances and a short scrape
  function steel(t, f, gain, dec, bus, p){
    var c = AU.ctx;
    [1, 2.63, 4.11].forEach(function(m, i){
      var o = c.createOscillator(), g = env(t, gain / (1 + i * 1.6), 0.001, dec / (1 + i * 0.7));
      o.type = i ? 'triangle' : 'sine';
      o.frequency.value = f * m * rr(0.97, 1.03);
      o.start(t); o.stop(t + dec + 0.05); o.connect(g);
      var dest = g;
      if(p !== undefined && pan(p)){ var pn = pan(p); g.connect(pn); dest = pn; }
      out(dest, bus || B.weapon, 0.12);
    });
    click(t, rr(2600, 4200), 1.2, gain * 0.7, 0.03, bus, 0.1, p);
    AU.n += 3;
  }

  // ---------- the rifle ----------
  // A rifle in open forest is four things at once: a crack that is over before you
  // hear it, a body thump, a tail that rolls away down the trees, and a slap back
  // off the nearest trunk. Every part is randomised per shot.
  AU.shots = 0;
  function shot(at){
    var c = AU.ctx, t = (at || c.currentTime) + 0.004;
    var p = rr(0.90, 1.09);                    // per-shot pitch of the whole gun
    var near = rr(-0.10, 0.10);
    // 1. the crack
    var cr = src(true, t, 0.10), hp = filt('highpass', 1500 * p, 0.8), cb = filt('bandpass', 3300 * p, 0.9);
    var cg = env(t, 0.80, 0.0008, rr(0.030, 0.048));
    cr.connect(hp); hp.connect(cb); cb.connect(cg);
    var cpan = pan(near); if(cpan){ cg.connect(cpan); out(cpan, B.weapon, 0.25); } else out(cg, B.weapon, 0.25);
    // 2. the body: pressure, not tone
    var bd = src(false, t, 0.30), bl = filt('lowpass', rr(1500, 2100), 0.6), bg = env(t, 0.50, 0.0015, rr(0.09, 0.13));
    bd.connect(bl); bl.connect(bg); out(bg, B.weapon, 0.15);
    // 3. the chest thump under it
    var o = c.createOscillator(), tg = env(t, 0.55, 0.003, rr(0.13, 0.19));
    o.type = 'sine';
    o.frequency.setValueAtTime(rr(105, 135) * p, t);
    o.frequency.exponentialRampToValueAtTime(rr(44, 58), t + 0.16);
    o.start(t); o.stop(t + 0.25); o.connect(tg); out(tg, B.weapon, 0.08);
    // 4. the tail rolling out through the trees
    var tl = rr(0.55, 0.95), tf = rr(520, 760);
    var tn = src(false, t + 0.012, tl + 0.1), tf1 = filt('lowpass', tf, 0.7), tf2 = filt('peaking', tf * 1.8, 1.1);
    tf2.gain.value = 4;
    var tg2 = env(t + 0.012, 0.30, 0.02, tl);
    tn.connect(tf1); tf1.connect(tf2); tf2.connect(tg2); out(tg2, B.weapon, 0.55);
    // 5. the slap back off a trunk, once or twice, on the other side of the head
    var d1 = rr(0.16, 0.30), sl = c.createGain();
    var dn = src(false, t + d1, 0.22), db = filt('bandpass', rr(700, 1100), 1.4), dg = env(t + d1, 0.17, 0.004, rr(0.10, 0.17));
    dn.connect(db); db.connect(dg);
    var dp = pan(-near * 1.6 - rr(0.15, 0.45));
    if(dp){ dg.connect(dp); dp.connect(sl); } else dg.connect(sl);
    sl.connect(B.weapon); sl.connect(B.send);
    if(rnd() < 0.75){
      var d2 = d1 * rr(1.6, 2.1);
      var dn2 = src(false, t + d2, 0.2), db2 = filt('bandpass', rr(500, 800), 1.6), dg2 = env(t + d2, 0.09, 0.006, rr(0.12, 0.2));
      dn2.connect(db2); db2.connect(dg2);
      var dp2 = pan(rr(0.3, 0.8));
      if(dp2){ dg2.connect(dp2); dp2.connect(B.weapon); } else dg2.connect(B.weapon);
      dg2.connect(B.send);
    }
    AU.shots++; AU.n += 8;
  }

  // ---------- the reload: magazine out, magazine in, bolt, a small click ----------
  AU.reloads = 0;
  function reload(at){
    var c = AU.ctx, t0 = (at || c.currentTime) + 0.01;
    var L = 1.8;
    try { if(typeof WPN !== 'undefined' && WPN.reloadTime) L = WPN.reloadTime; } catch(e){}
    var k = L / 1.8;
    // magazine catch, then it drops into the hand
    steel(t0 + 0.05 * k, rr(1500, 1750), 0.30, 0.06, B.weapon, -0.05);
    thunk(t0 + 0.14 * k, 320, 170, 0.20, 0.09, B.weapon, 0.05, -0.05);
    // the fresh magazine going home: a solid seat, then the catch again
    click(t0 + 0.62 * k, rr(900, 1100), 2.0, 0.20, 0.05, B.weapon, 0.1, 0.02);
    thunk(t0 + 0.66 * k, 420, 210, 0.34, 0.10, B.weapon, 0.12, 0.02);
    steel(t0 + 0.70 * k, rr(1100, 1300), 0.16, 0.05, B.weapon, 0.02);
    // bolt back, bolt forward: the two most recognisable sounds on a bolt gun
    steel(t0 + 1.06 * k, rr(1250, 1450), 0.26, 0.09, B.weapon, 0.0);
    click(t0 + 1.09 * k, rr(2200, 2700), 1.6, 0.16, 0.035, B.weapon, 0.15, 0.0);
    steel(t0 + 1.34 * k, rr(1050, 1250), 0.30, 0.10, B.weapon, 0.0);
    click(t0 + 1.36 * k, rr(1800, 2200), 1.8, 0.22, 0.04, B.weapon, 0.15, 0.0);
    // the hand settling on the stock
    click(t0 + 1.56 * k, rr(600, 800), 2.2, 0.10, 0.03, B.weapon, 0.05, 0.08);
    AU.reloads++; AU.n += 10;
  }


  // ---------- footsteps ----------
  // The sound the player hears most, so it is the one that has to carry the ground:
  // grass is a swish with grit in it, dirt is dull and short, shallow water is a
  // splash with a couple of bubbles under it. Every step is a new step.
  AU.steps = 0;
  var F = { lx:null, lz:null, t:0, acc:0, foot:0, spd:0, surf:'grass' };
  function surfaceAt(x, z){
    try {
      if(typeof riverInfo === 'function'){
        var ri = riverInfo(x, z);
        if(ri && ri.d < ri.hw * 0.98) return 'water';
      }
      if(typeof terrainHeight === 'function' && terrainHeight(x, z) < -0.55) return 'water';
      if(typeof regionAt === 'function'){
        var w = regionAt(x, z), best = 'forest', bv = -1;
        for(var k in w){ if(w[k] > bv){ bv = w[k]; best = k; } }
        if(best === 'desert' || best === 'mountain' || best === 'caves') return 'dirt';
      }
    } catch(e){}
    return 'grass';
  }
  function stepGrass(t, g, p){
    var n = src(true, t, 0.14), bp = filt('bandpass', rr(1500, 3300), 0.8), e = env(t, g * 0.55, 0.003, rr(0.05, 0.095));
    n.connect(bp); bp.connect(e); out(e, B.foot, 0.10);
    var n2 = src(false, t, 0.16), lp = filt('lowpass', rr(380, 560), 0.7), e2 = env(t, g * 0.38, 0.004, rr(0.07, 0.11));
    n2.connect(lp); lp.connect(e2); out(e2, B.foot, 0.06);
    var pn = pan(p);
    if(pn){ e.connect(pn); pn.connect(B.foot); }
    if(rnd() < 0.45) click(t + rr(0.012, 0.03), rr(4200, 6500), 1.1, g * 0.10, 0.018, B.foot, 0.05, p);  // a dry leaf
    if(rnd() < 0.30) click(t + rr(0.005, 0.02), rr(2400, 3400), 1.6, g * 0.09, 0.03, B.foot, 0.05, p);
  }
  function stepDirt(t, g, p){
    var n = src(false, t, 0.12), bp = filt('bandpass', rr(480, 950), 1.0), e = env(t, g * 0.60, 0.003, rr(0.045, 0.075));
    n.connect(bp); bp.connect(e);
    var pn = pan(p); if(pn){ e.connect(pn); pn.connect(B.foot); } else e.connect(B.foot);
    out(e, B.foot, 0.05);
    var o = AU.ctx.createOscillator(), tg = env(t, g * 0.30, 0.003, 0.06);
    o.type = 'sine'; o.frequency.setValueAtTime(rr(75, 95), t);
    o.frequency.exponentialRampToValueAtTime(45, t + 0.06);
    o.start(t); o.stop(t + 0.1); o.connect(tg); out(tg, B.foot, 0);
    if(rnd() < 0.5) click(t + rr(0.004, 0.02), rr(2800, 4200), 1.4, g * 0.10, 0.02, B.foot, 0.04, p);  // grit
  }
  function stepWater(t, g, p){
    var c = AU.ctx;
    var n = src(false, t, 0.4), bp = filt('bandpass', rr(620, 820), 1.1), e = env(t, g * 0.62, 0.006, rr(0.17, 0.26));
    bp.frequency.setValueAtTime(bp.frequency.value, t);
    bp.frequency.exponentialRampToValueAtTime(rr(1900, 2800), t + 0.14);
    n.connect(bp); bp.connect(e); out(e, B.foot, 0.12);
    var pn = pan(p); if(pn){ e.connect(pn); pn.connect(B.foot); }
    // bubbles: a couple of tiny rising blips under the splash
    var nb = 1 + Math.floor(rnd() * 3);
    for(var i = 0; i < nb; i++){
      var bt = t + rr(0.02, 0.16), o = c.createOscillator(), bg = env(bt, g * rr(0.07, 0.13), 0.002, rr(0.03, 0.06));
      o.type = 'sine'; o.frequency.setValueAtTime(rr(320, 520), bt);
      o.frequency.exponentialRampToValueAtTime(rr(700, 1100), bt + 0.04);
      o.start(bt); o.stop(bt + 0.09); o.connect(bg); out(bg, B.foot, 0.05);
    }
    var n2 = src(true, t, 0.2), hp = filt('highpass', 2600, 0.8), e2 = env(t, g * 0.16, 0.004, 0.08);
    n2.connect(hp); hp.connect(e2); out(e2, B.foot, 0.08);
  }
  function footstep(surf, t, spd, p){
    var g = 0.5 + Math.min(0.45, spd * 0.055) + rr(-0.06, 0.06);
    if(surf === 'water') stepWater(t, g, p);
    else if(surf === 'dirt') stepDirt(t, g, p);
    else stepGrass(t, g, p);
    AU.steps++;
  }


  // ---------- the world ambience ----------
  // Wind in the trees is not a loop: two decorrelated noise beds, each dragged around
  // by its own slow random walk of filter and level, so a gust arrives when it wants.
  // Over the top: leaf rustle, a distant rumble, an occasional creak of a trunk.
  var AMB = { wind:0.5, nextGust:0, nextLeaf:0, nextFar:0, nextCreak:0, on:false };
  function ambStart(){
    var c = AU.ctx, t = c.currentTime + 0.05;
    AMB.on = true;
    // bed 1: the low body of the wind, through the trunks
    AMB.n1 = src(false, t, 3600); AMB.n1.loop = true;
    AMB.f1 = filt('lowpass', 520, 0.7);
    AMB.g1 = c.createGain(); AMB.g1.gain.value = 0.32;
    AMB.n1.connect(AMB.f1); AMB.f1.connect(AMB.g1); AMB.g1.connect(B.amb);
    // bed 2: the hiss of leaves high in the canopy
    AMB.n2 = src(true, t + 0.7, 3600); AMB.n2.loop = true;
    AMB.f2 = filt('bandpass', 2700, 0.55);
    AMB.g2 = c.createGain(); AMB.g2.gain.value = 0.035;
    AMB.n2.connect(AMB.f2); AMB.f2.connect(AMB.g2); AMB.g2.connect(B.amb);
    // the far layer: below everything, the size of the place
    AMB.n3 = src(false, t + 1.3, 3600); AMB.n3.loop = true;
    AMB.f3 = filt('lowpass', 110, 0.5);
    AMB.g3 = c.createGain(); AMB.g3.gain.value = 0.22;
    AMB.n3.connect(AMB.f3); AMB.f3.connect(AMB.g3); AMB.g3.connect(B.amb);
    AMB.nextGust = t + 0.5; AMB.nextLeaf = t + 1.0; AMB.nextFar = t + 2.0; AMB.nextCreak = t + 12;
  }
  // one slow random walk of the wind: level, colour and width all move together
  function gust(now){
    var c = AU.ctx, up = rr(0.8, 3.4), hold = rr(0.6, 3.2), down = rr(1.6, 5.5);
    var peak = rr(0.22, 0.72), low = rr(0.10, 0.30);
    var g = AMB.g1.gain, f = AMB.f1.frequency, g2 = AMB.g2.gain;
    g.cancelScheduledValues(now);
    g.setValueAtTime(Math.max(0.02, g.value), now);
    g.linearRampToValueAtTime(peak, now + up);
    g.setValueAtTime(peak, now + up + hold);
    g.linearRampToValueAtTime(low, now + up + hold + down);
    f.cancelScheduledValues(now);
    f.setValueAtTime(f.value, now);
    f.linearRampToValueAtTime(rr(380, 900), now + up);
    f.linearRampToValueAtTime(rr(320, 620), now + up + hold + down);
    g2.cancelScheduledValues(now);
    g2.setValueAtTime(g2.value, now);
    g2.linearRampToValueAtTime(0.02 + peak * rr(0.12, 0.30), now + up * 0.7);
    g2.linearRampToValueAtTime(0.015 + low * 0.10, now + up + hold + down);
    AMB.wind = peak;
    return now + up + hold + down;
  }
  function rustle(now, g){
    var p = rr(-0.9, 0.9), dur = rr(0.10, 0.34);
    var n = src(true, now, dur + 0.05), bp = filt('bandpass', rr(2600, 5200), rr(0.5, 1.4));
    var e = env(now, g, rr(0.02, 0.06), dur);
    n.connect(bp); bp.connect(e);
    var pn = pan(p);
    if(pn){ e.connect(pn); pn.connect(B.amb); } else e.connect(B.amb);
  }
  // a trunk working in the wind: a slow groaning resonance, far off, on one side
  function creak(now){
    var c = AU.ctx, dur = rr(0.9, 2.0), f0 = rr(48, 92), p = rr(-0.85, 0.85);
    var o = c.createOscillator(), o2 = c.createOscillator(), bp = filt('bandpass', f0 * 2.2, 6);
    var e = env(now, rr(0.05, 0.10), 0.25, dur);
    o.type = 'sawtooth'; o2.type = 'triangle';
    o.frequency.setValueAtTime(f0, now);
    o.frequency.linearRampToValueAtTime(f0 * rr(0.88, 1.12), now + dur);
    o2.frequency.setValueAtTime(f0 * 1.5, now);
    o.start(now); o2.start(now); o.stop(now + dur + 0.4); o2.stop(now + dur + 0.4);
    o.connect(bp); o2.connect(bp); bp.connect(e);
    var pn = pan(p);
    if(pn){ e.connect(pn); pn.connect(B.amb); } else e.connect(B.amb);
    e.connect(B.send);
  }
  // scheduled from the poller, a couple of seconds ahead, so nothing lands on a frame
  function ambTick(now){
    if(!AMB.on) return;
    if(now >= AMB.nextGust) AMB.nextGust = gust(now + 0.02) + rr(1.5, 6.5);
    var rate = 0.6 + AMB.wind * 7.0;                    // leaves move with the wind
    while(now >= AMB.nextLeaf){
      rustle(AMB.nextLeaf, 0.012 + AMB.wind * rr(0.02, 0.07));
      AMB.nextLeaf += rr(0.35, 1.0) / rate * 2.2;
    }
    if(now >= AMB.nextCreak){ creak(now + 0.05); AMB.nextCreak = now + rr(14, 40); }
    if(now >= AMB.nextFar){
      if(typeof birdCall === 'function' && rnd() < 0.7) birdCall(now + rr(0.05, 1.2), rr(0.4, 1.0), true);
      AMB.nextFar = now + rr(9, 26);
    }
  }


  // ---------- the animals ----------
  // Nothing here asks the game to do anything: it watches each animal's state and
  // speaks when the state changes, from the direction the animal is in.
  AU.calls = 0;
  var SEEN = (typeof WeakMap === 'function') ? new WeakMap() : null;
  function where(a){
    var cx = 0, cz = 0, yaw = 0;
    try {
      if(typeof camera !== 'undefined'){ cx = camera.position.x; cz = camera.position.z; }
      else if(typeof player !== 'undefined'){ cx = player.x; cz = player.z; }
      if(typeof player !== 'undefined') yaw = player.yaw;
    } catch(e){}
    var dx = a.x - cx, dz = a.z - cz, d = Math.max(0.4, Math.hypot(dx, dz));
    var p = (dx * Math.cos(yaw) - dz * Math.sin(yaw)) / d;   // right-hand of the camera
    return { pan: Math.max(-0.95, Math.min(0.95, p * 0.9)), gain: 1 / (1 + d / 9), d: d };
  }
  // a hare leaving in a hurry: quick little paws, grass tearing
  function hareBolt(t, p, g){
    var n = 5 + Math.floor(rnd() * 5), when = t;
    for(var i = 0; i < n; i++){
      var k = 1 - i / n;
      thunk(when, rr(150, 190), rr(70, 95), 0.32 * g * (0.4 + k * 0.8), 0.045, B.animal, 0.05, p);
      click(when, rr(1600, 2600), 1.0, 0.10 * g * k, 0.03, B.animal, 0.05, p);
      when += rr(0.052, 0.085) * (1 + i * 0.06);
    }
    var nz = src(true, t, 0.5), bp = filt('bandpass', 2400, 0.7), e = env(t, 0.16 * g, 0.03, 0.34);
    nz.connect(bp); bp.connect(e);
    var pn = pan(p); if(pn){ e.connect(pn); pn.connect(B.animal); } else e.connect(B.animal);
    AU.calls++;
  }
  // a deer going: hooves on soft ground, then it is gone
  function deerRun(t, p, g){
    var n = 5 + Math.floor(rnd() * 5), when = t;
    for(var i = 0; i < n; i++){
      var k = 1 - i / n;
      thunk(when, rr(120, 155), rr(62, 80), 0.42 * g * (0.45 + k * 0.75), 0.06, B.animal, 0.12, p);
      click(when + 0.005, rr(700, 1200), 1.2, 0.07 * g * k, 0.04, B.animal, 0.1, p);
      when += rr(0.135, 0.175);
    }
    AU.calls++;
  }
  // its alarm: a snort through the nose, then a hard bark
  function deerAlarm(t, p, g){
    var nz = src(true, t, 0.3), bp = filt('bandpass', 480, 1.6), e = env(t, 0.55 * g, 0.012, 0.18);
    nz.connect(bp); bp.connect(e);
    var pn = pan(p); if(pn){ e.connect(pn); pn.connect(B.animal); } else e.connect(B.animal);
    out(e, B.animal, 0.3);
    var c = AU.ctx, o = c.createOscillator(), lp = filt('lowpass', 900, 1.0), g2 = env(t + 0.20, 0.42 * g, 0.006, 0.11);
    o.type = 'sawtooth';
    o.frequency.setValueAtTime(rr(210, 260), t + 0.20);
    o.frequency.exponentialRampToValueAtTime(rr(120, 150), t + 0.32);
    o.start(t + 0.20); o.stop(t + 0.38); o.connect(lp); lp.connect(g2);
    var pn2 = pan(p); if(pn2){ g2.connect(pn2); pn2.connect(B.animal); } else g2.connect(B.animal);
    out(g2, B.animal, 0.35);
    AU.calls++;
  }
  // wings: each beat is a push of air with feathers in it
  function wings(t, p, g){
    var n = 5 + Math.floor(rnd() * 6), when = t;
    for(var i = 0; i < n; i++){
      var k = 1 - i / (n + 2);
      var nz = src(true, when, 0.12), lp = filt('lowpass', rr(700, 1100), 0.8), e = env(when, 0.34 * g * k, 0.006, rr(0.05, 0.08));
      nz.connect(lp); lp.connect(e);
      var bp = filt('bandpass', rr(1500, 2600), 0.8), e2 = env(when, 0.10 * g * k, 0.008, 0.09);
      nz.connect(bp); bp.connect(e2);
      var pn = pan(p);
      if(pn){ e.connect(pn); e2.connect(pn); pn.connect(B.animal); } else { e.connect(B.animal); e2.connect(B.animal); }
      when += rr(0.075, 0.125);
    }
    AU.calls++;
  }
  // four calls, chosen at random, so a bird never repeats itself
  function birdCall(t, g, far){
    var c = AU.ctx, kind = Math.floor(rnd() * 4), p = rr(-0.85, 0.85), lp = null;
    var bus = far ? B.amb : B.animal;
    g = g * (far ? 0.05 : 0.16);
    function send(node){
      var pn = pan(p);
      if(lp){ node.connect(lp); node = lp; }
      if(pn){ node.connect(pn); pn.connect(bus); } else node.connect(bus);
    }
    if(far){ lp = filt('lowpass', 1800, 0.7); }
    if(kind === 0){                                   // a fast chirp up
      var o = c.createOscillator(), e = env(t, g, 0.004, 0.07);
      o.type = 'sine';
      o.frequency.setValueAtTime(rr(2400, 2900), t);
      o.frequency.exponentialRampToValueAtTime(rr(3900, 4600), t + 0.06);
      o.start(t); o.stop(t + 0.12); o.connect(e); send(e);
    } else if(kind === 1){                            // two clean whistles
      for(var i = 0; i < 2; i++){
        var t2 = t + i * rr(0.13, 0.2), o2 = c.createOscillator(), e2 = env(t2, g, 0.01, 0.1);
        o2.type = 'sine'; o2.frequency.setValueAtTime(rr(1700, 2100), t2);
        o2.frequency.linearRampToValueAtTime(rr(2000, 2400), t2 + 0.09);
        o2.start(t2); o2.stop(t2 + 0.16); o2.connect(e2); send(e2);
      }
    } else if(kind === 2){                            // a trill
      var o3 = c.createOscillator(), trem = c.createOscillator(), tg = c.createGain();
      var e3 = env(t, g, 0.02, 0.28);
      o3.type = 'sine'; o3.frequency.value = rr(2200, 2700);
      trem.type = 'sine'; trem.frequency.value = rr(11, 17);
      tg.gain.value = g * 0.5; trem.connect(tg); tg.connect(e3.gain);
      o3.start(t); trem.start(t); o3.stop(t + 0.34); trem.stop(t + 0.34);
      o3.connect(e3); send(e3);
    } else {                                          // a descending note, twice
      for(var j = 0; j < 2; j++){
        var t3 = t + j * 0.22, o4 = c.createOscillator(), e4 = env(t3, g * 0.9, 0.01, 0.16);
        o4.type = 'triangle'; o4.frequency.setValueAtTime(rr(1500, 1800), t3);
        o4.frequency.exponentialRampToValueAtTime(rr(900, 1100), t3 + 0.14);
        o4.start(t3); o4.stop(t3 + 0.22); o4.connect(e4); send(e4);
      }
    }
    AU.calls++;
  }
  // a heavy animal breathing out before it comes at you
  function bearHuff(t, p, g){
    var c = AU.ctx, nz = src(true, t, 0.6), bp = filt('bandpass', 300, 1.2), e = env(t, 0.5 * g, 0.05, 0.4);
    nz.connect(bp); bp.connect(e);
    var o = c.createOscillator(), lp = filt('lowpass', 260, 1.4), e2 = env(t, 0.3 * g, 0.08, 0.45);
    o.type = 'sawtooth'; o.frequency.setValueAtTime(rr(58, 76), t);
    o.frequency.linearRampToValueAtTime(rr(44, 58), t + 0.45);
    o.start(t); o.stop(t + 0.6); o.connect(lp); lp.connect(e2);
    var pn = pan(p);
    if(pn){ e.connect(pn); e2.connect(pn); pn.connect(B.animal); } else { e.connect(B.animal); e2.connect(B.animal); }
    out(e, B.animal, 0.3);
    AU.calls++;
  }
  // the animal taking the bullet, and the body going down
  function fleshHit(t, p, g){
    thunk(t, 220, 70, 0.5 * g, 0.08, B.animal, 0.15, p);
    var nz = src(false, t, 0.2), lp = filt('lowpass', 500, 1.2), e = env(t, 0.3 * g, 0.004, 0.09);
    nz.connect(lp); lp.connect(e);
    var pn = pan(p); if(pn){ e.connect(pn); pn.connect(B.animal); } else e.connect(B.animal);
    AU.calls++;
  }
  function bodyFall(t, p, g){
    thunk(t + 0.12, 95, 42, 0.5 * g, 0.22, B.animal, 0.2, p);
    var nz = src(true, t + 0.1, 0.3), lp = filt('lowpass', 1400, 0.7), e = env(t + 0.1, 0.14 * g, 0.01, 0.2);
    nz.connect(lp); lp.connect(e);
    var pn = pan(p); if(pn){ e.connect(pn); pn.connect(B.animal); } else e.connect(B.animal);
    AU.calls++;
  }
  // a boar's short, wet grunt: a low saw with a breath of noise over it
  function boarGrunt(t, p, g){
    var c = AU.ctx;
    var o = c.createOscillator(), lp = filt('lowpass', 420, 1.6), e = env(t, 0.34 * g, 0.02, 0.18);
    o.type = 'sawtooth'; o.frequency.setValueAtTime(rr(74, 92), t);
    o.frequency.exponentialRampToValueAtTime(rr(52, 64), t + 0.16);
    o.start(t); o.stop(t + 0.26); o.connect(lp); lp.connect(e);
    var nz = src(true, t, 0.22), bp = filt('bandpass', 520, 1.1), e2 = env(t, 0.20 * g, 0.01, 0.16);
    nz.connect(bp); bp.connect(e2);
    var pn = pan(p);
    if(pn){ e.connect(pn); e2.connect(pn); pn.connect(B.animal); } else { e.connect(B.animal); e2.connect(B.animal); }
    out(e, B.animal, 0.25);
    AU.calls++;
  }
  // an elk's bugle: a rising, wobbling whistle that carries across open ground
  function elkBugle(t, p, g){
    var c = AU.ctx;
    var o = c.createOscillator(), vib = c.createOscillator(), vg = c.createGain(), e = env(t, 0.26 * g, 0.06, 0.55);
    o.type = 'sawtooth';
    o.frequency.setValueAtTime(rr(300, 340), t);
    o.frequency.exponentialRampToValueAtTime(rr(620, 700), t + 0.30);
    o.frequency.exponentialRampToValueAtTime(rr(380, 430), t + 0.62);
    vib.type = 'sine'; vib.frequency.value = rr(7, 10); vg.gain.value = 26;
    vib.connect(vg); vg.connect(o.frequency);
    var bp = filt('bandpass', 900, 1.3);
    o.connect(bp); bp.connect(e);
    o.start(t); o.stop(t + 0.7); vib.start(t); vib.stop(t + 0.7);
    var pn = pan(p);
    if(pn){ e.connect(pn); pn.connect(B.animal); } else e.connect(B.animal);
    out(e, B.animal, 0.5);
    AU.calls++;
  }
  function animalTick(now){
    // both lists: the hares and birds built in code, and the rigs the player actually
    // hunts. The rigs were silent - the whole hunt had no sound of its own.
    var lists = [];
    try { if(typeof ANI !== 'undefined' && ANI.list) lists.push(ANI.list); } catch(e){}
    try { if(typeof BEAST !== 'undefined' && BEAST.list) lists.push(BEAST.list); } catch(e){}
    if(!lists.length || !SEEN) return;
    for(var li = 0; li < lists.length; li++) tickList(lists[li], now);
  }
  function tickList(list, now){
    for(var i = 0; i < list.length; i++){
      var a = list[i]; if(!a) continue;
      var r = SEEN.get(a);
      if(!r){ SEEN.set(a, { st:a.state, hp:a.hp, alive:a.alive, next:0 }); continue; }
      var w = where(a), g = w.gain;
      if(w.d > 90){ r.st = a.state; r.alive = a.alive; r.hp = a.hp; continue; }
      // a rig is ten times the animal a hare is: the bullet landing in it has to weigh more
      var mg = (a.cfg ? 1.8 : 1);
      if(a.hp < r.hp) fleshHit(now + 0.01, w.pan, g * mg);
      if(r.alive && !a.alive){ bodyFall(now + 0.01, w.pan, g * mg); }
      else if(a.state !== r.st && a.alive){
        if(a.kind === 'rabbit' && a.state === 'flee') hareBolt(now + 0.01, w.pan, g);
        else if(a.kind === 'bird' && a.state === 'fly'){ wings(now + 0.01, w.pan, g); if(rnd() < 0.6) birdCall(now + rr(0.3, 0.9), g, false); }
        else if(a.kind === 'bear' && (a.state === 'chase' || a.state === 'hunt' || a.state === 'attack')) bearHuff(now + 0.01, w.pan, g);
        else if(a.kind === 'boar' && (a.state === 'flee' || a.state === 'chase')) boarGrunt(now + 0.01, w.pan, g);
        else if(a.kind === 'elk' && a.state === 'flee') elkBugle(now + 0.01, w.pan, g);
      }
      // a running animal keeps putting feet down: keep the ground alive under it
      if(a.alive && (a.state === 'flee' || a.state === 'chase' || a.state === 'hunt' || a.state === 'attack') && now >= (r.next || 0)){
        var iv = a.kind === 'bear' ? 0.26 : (a.kind === 'elk' ? 0.18 : (a.kind === 'boar' ? 0.13 : 0.11));
        if(a.kind === 'bear') thunk(now, rr(90, 120), 52, 0.30 * g, 0.09, B.animal, 0.12, w.pan);
        else if(a.kind === 'elk') thunk(now, rr(115, 145), 62, 0.19 * g, 0.06, B.animal, 0.10, w.pan);
        else if(a.kind === 'boar') thunk(now, rr(135, 165), 72, 0.15 * g, 0.05, B.animal, 0.07, w.pan);
        else thunk(now, rr(150, 185), 80, 0.13 * g, 0.045, B.animal, 0.05, w.pan);
        r.next = now + iv * rr(0.9, 1.15);
      }
      r.st = a.state; r.hp = a.hp; r.alive = a.alive;
    }
  }

  // ---------- the player's own body ----------
  // 06c-beasts calls a global hurtSound() when an animal hits him; nothing defined it,
  // so taking damage was silent.
  window.hurtSound = function(){
    if(!AU.on || !AU.ctx || AU.ctx.state !== 'running') return;
    try {
      var t = AU.ctx.currentTime, c = AU.ctx;
      thunk(t, 150, 62, 0.55, 0.16, B.foot, 0.10, 0);
      var o = c.createOscillator(), e = env(t + 0.01, 0.16, 0.01, 0.22);
      o.type = 'triangle'; o.frequency.setValueAtTime(rr(205, 240), t);
      o.frequency.exponentialRampToValueAtTime(rr(118, 140), t + 0.2);
      o.start(t); o.stop(t + 0.3); o.connect(e); out(e, B.foot, 0.2);
    } catch(err){ AU.err = 'hurt: ' + (err && err.message || err); }
  };
  AU.playerDeath = function(){
    if(!AU.on || !AU.ctx || AU.ctx.state !== 'running') return;
    try {
      var t = AU.ctx.currentTime, c = AU.ctx;
      thunk(t, 90, 34, 0.8, 0.5, B.foot, 0.4, 0);
      var o = c.createOscillator(), lp = filt('lowpass', 240, 1.1), e = env(t, 0.34, 0.05, 1.4);
      o.type = 'sine'; o.frequency.setValueAtTime(160, t);
      o.frequency.exponentialRampToValueAtTime(42, t + 1.3);
      o.start(t); o.stop(t + 1.7); o.connect(lp); lp.connect(e); out(e, B.foot, 0.6);
    } catch(err){ AU.err = 'death: ' + (err && err.message || err); }
  };

  // ---------- the poller: it reads the game, it never writes to it ----------
  var last = { shots:0, reloadT:0 };
  function step(){
    var w = null;
    try { if(typeof WPN !== 'undefined') w = WPN; } catch(e){}
    if(!w && window.game && window.game.weapons) w = window.game.weapons;
    if(w){
      var t = AU.ctx.currentTime;
      // the shot is fired by the weapon itself, through AU.shot(), so the crack
      // lands on the trigger pull instead of on the next frame
      if(w.reloadT > 0 && last.reloadT <= 0) reload(t + 0.01);
      last.shots = w.shots; last.reloadT = w.reloadT;
    }
    var pl = null;
    try { if(typeof player !== 'undefined') pl = player; } catch(e){}
    if(!pl) return;
    var now = AU.ctx.currentTime;
    ambTick(now);
    animalTick(now);
    var dt = (F.t ? Math.max(0.001, Math.min(0.2, now - F.t)) : 0.016);
    F.t = now;
    if(F.lx === null){ F.lx = pl.x; F.lz = pl.z; return; }
    var dx = pl.x - F.lx, dz = pl.z - F.lz;
    F.lx = pl.x; F.lz = pl.z;
    var d = Math.hypot(dx, dz);
    if(d > 4) return;                                  // a teleport is not a step
    F.spd = F.spd * 0.55 + (d / dt) * 0.45;
    F.surf = surfaceAt(pl.x, pl.z);
    if(pl.onGround === false) return;
    F.acc += d;
    var stride = F.spd > 4.6 ? 1.42 : 0.90;
    if(F.acc >= stride && F.spd > 0.5){
      F.acc = 0; F.foot = F.foot ? 0 : 1;
      footstep(F.surf, now + 0.005, F.spd, (F.foot ? 0.14 : -0.14) + rr(-0.05, 0.05));
    }
    if(F.acc > stride) F.acc = 0;
  }
  function frame(){
    try {
      if(AU.on && AU.ctx && AU.ctx.state === 'running'){
        if(!AU.live){ AU.live = true; try { ambStart(); } catch(e){ AU.err = String(e && e.message || e); } }
        step();
      }
    }
    catch(e){ AU.err = String((e && e.message) || e); AU.errStack = String(e && e.stack || '').split('\n').slice(0,4).join(' | '); }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // ---------- test hook ----------
  AU.state = function(){
    return { module:'09-audio', on:!!AU.on, ctx:AU.ctx?AU.ctx.state:'none',
             sampleRate:AU.ctx?AU.ctx.sampleRate:0, voices:AU.n, err:AU.err,
             buses:Object.keys(B) };
  };
  // ---------- offline render: the same code, into a WAV, so it can be listened to ----------
  var OFF = { 'shot-1':['shot',1.6,11], 'shot-2':['shot',1.6,29], 'shot-3':['shot',1.6,47],
    'reload':['reload',2.2,7], 'step-grass-1':['step',0.6,3], 'step-grass-2':['step',0.6,13],
    'step-dirt-1':['step',0.6,23], 'step-water-1':['step',0.8,31],
    'ambience-30s':['amb',30,5], 'shot-in-ambience-8s':['mix',8,17],
    'hare-bolt':['hare',1.4,9], 'deer-alarm':['deer',1.4,19], 'deer-run':['deerrun',1.8,27],
    'birds-wings':['wings',1.6,37], 'birdsong':['song',3,41], 'bear-huff':['bear',1.2,53],
    'flesh-hit':['hit',0.8,61], 'body-fall':['fall',1.0,67] };
  function encodeWav(buf){
    var ch = buf.numberOfChannels, len = buf.length, n = len * ch * 2, ab = new ArrayBuffer(44 + n);
    var v = new DataView(ab), s = [0,0];
    function str(o, t){ for(var i=0;i<t.length;i++) v.setUint8(o+i, t.charCodeAt(i)); }
    str(0,'RIFF'); v.setUint32(4, 36+n, true); str(8,'WAVEfmt '); v.setUint32(16,16,true);
    v.setUint16(20,1,true); v.setUint16(22,ch,true); v.setUint32(24,buf.sampleRate,true);
    v.setUint32(28,buf.sampleRate*ch*2,true); v.setUint16(32,ch*2,true); v.setUint16(34,16,true);
    str(36,'data'); v.setUint32(40,n,true);
    var data = [], i, j;
    for(i=0;i<ch;i++) data.push(buf.getChannelData(i));
    var o = 44;
    for(i=0;i<len;i++) for(j=0;j<ch;j++){
      var x = Math.max(-1, Math.min(1, data[j][i]));
      v.setInt16(o, x < 0 ? x * 32768 : x * 32767, true); o += 2;
    }
    var u8 = new Uint8Array(ab), bin = '';
    for(i=0;i<u8.length;i+=0x8000) bin += String.fromCharCode.apply(null, u8.subarray(i, i+0x8000));
    return btoa(bin);
  }
  AU.render = function(name){
    var spec = OFF[name], AC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if(!spec || !AC) return null;
    var kind = spec[0], dur = spec[1], seed = spec[2];
    var off = new AC(2, Math.ceil(44100 * dur), 44100);
    var oldCtx = AU.ctx, oldB = B, oldN = AU.n, oldAmb = AMB.on;
    AU.ctx = off; B = {}; _s = seed * 7919 + 13;
    try {
      graph(off);
      if(kind === 'shot') shot(0.05);
      else if(kind === 'reload') reload(0.05);
      else if(kind === 'step') footstep(name.indexOf('water') > 0 ? 'water' : (name.indexOf('dirt') > 0 ? 'dirt' : 'grass'), 0.02, 3.2, 0.1);
      else if(kind === 'amb'){ ambStart(); for(var t = 0; t < dur - 0.5; t += 0.2) ambTick(t); }
      else if(kind === 'mix'){ ambStart(); for(var t2 = 0; t2 < 2.2; t2 += 0.2) ambTick(t2); shot(1.2); for(var t3 = 2.4; t3 < dur - 0.5; t3 += 0.2) ambTick(t3); }
      else if(kind === 'hare') hareBolt(0.05, 0, 1);
      else if(kind === 'deer') deerAlarm(0.05, 0, 1);
      else if(kind === 'deerrun') deerRun(0.05, 0, 1);
      else if(kind === 'wings') wings(0.05, 0, 1);
      else if(kind === 'song'){ for(var i2 = 0; i2 < 5; i2++) birdCall(0.1 + i2 * 0.55, 1, false); }
      else if(kind === 'bear') bearHuff(0.05, 0, 1);
      else if(kind === 'hit') fleshHit(0.05, 0, 1);
      else if(kind === 'fall') bodyFall(0.05, 0, 1);
    } catch(e){ AU.err = 'render ' + name + ': ' + (e && e.message || e); }
    AU.ctx = oldCtx; B = oldB; AMB.on = oldAmb; AU.n = oldN;
    return off.startRendering().then(function(b){ return { name:name, wav:encodeWav(b) }; });
  };
  AU.shot = function(at){
    if(!AU.on || !AU.ctx) return 0;
    var t = AU.ctx.currentTime;
    try { shot(typeof at === 'number' ? at : t); } catch(e){ AU.err = 'shot: ' + (e && e.message || e); }
    return +((AU.ctx.currentTime - t) * 1000).toFixed(2);
  };
  AU.rr = rr;
  AU.animals = function(){
    var out = [];
    try { if(typeof ANI !== 'undefined' && ANI.list) for(var i=0;i<ANI.list.length;i++){
      var a = ANI.list[i]; out.push({ kind:a.kind, state:a.state, alive:!!a.alive, x:+a.x.toFixed(1), z:+a.z.toFixed(1) });
    } } catch(e){}
    return out;
  };
  AU.debugGraph = function(an, name){ try { (name && B[name] ? B[name] : B.master).connect(an); } catch(e){} };
  AU.buses = B;
  AU.amb = AMB;
  AU.level = function(){
    if(!B.meter) return { rms:0, peak:0 };
    var b = new Float32Array(B.meter.fftSize); B.meter.getFloatTimeDomainData(b);
    var s = 0, pk = 0;
    for(var i=0;i<b.length;i++){ s += b[i]*b[i]; var v = b[i] < 0 ? -b[i] : b[i]; if(v > pk) pk = v; }
    return { rms:+Math.sqrt(s/b.length).toFixed(4), peak:+pk.toFixed(4), amb:AMB.on };
  };
  AU.debug = function(){ return { spd:+F.spd.toFixed(2), surf:F.surf, acc:+F.acc.toFixed(2), steps:AU.steps, shots:AU.shots, reloads:AU.reloads, calls:AU.calls }; };
  window.game = window.game || {};
  window.game.audio = AU;
})();


// ---------- real scanned surfaces, HDRI environment, filmic lighting ----------
// Every texture below arrives base64-inlined by build.mjs (CC0, Poly Haven).
// Nothing is fetched: the page has no network at all.
//
// Art direction rule this pass: THE MEADOW. The floor is grass, not forest litter.
// Leaf litter is blended in only where the canopy closes over it.

const TEXSRC = {}, HDRISRC = {};
const TEX = {};
function registerTex(k, v){ TEXSRC[k] = v; }
function registerHDRI(k, v){ HDRISRC[k] = v; }

const GRADE = (location.hash.indexOf('grade=c') >= 0) ? 'c' : 'b';

// live knobs for the meadow grade, so a colour can be swept without a rebuild:
// #g=0.70 green amount, #gt=0.80,1.34,0.44 tint, #lit=0.62 litter strength
const HQ = (k, d) => {
  const m = new RegExp('[#&]' + k + '=([-0-9.,]+)').exec(location.hash);
  return m ? m[1].split(',').map(Number) : d;
};
const GREEN_AMT  = HQ('g',   [0.70])[0];
const GREEN_TINT = HQ('gt',  [0.86, 1.42, 0.40]);
const LITTER_AMT = HQ('lit', [0.62])[0];
const TEX_LUM    = HQ('lum', [0.64])[0];   // the floor was washing out to a pale lawn at 0.78; cards read as scrub on it
const GREEN_GAIN = HQ('gg',  [0.90])[0];
const MEADOW     = HQ('me',  [0.60])[0];

function imgTex(url, srgb){
  const t = new THREE.Texture();
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.encoding = srgb ? THREE.sRGBEncoding : THREE.LinearEncoding;
  t.anisotropy = Math.min(8, (renderer.capabilities && renderer.capabilities.getMaxAnisotropy) ? renderer.capabilities.getMaxAnisotropy() : 4);
  // the page loader has already decoded this file once; reuse that element so the same
  // URL is never requested twice
  const pre = (window.__IMG && window.__IMG[url]) || null;
  const im = pre || new Image();
  if(pre){ t.image = pre; t.needsUpdate = true; }
  else {
    im.onload = () => { t.image = im; t.needsUpdate = true; };
    im.onerror = () => { window.__texErr = 'decode failed'; };
    im.src = url;
  }
  return t;
}

// ---- Radiance RGBE decode: header lines, then scanlines (flat or new-style RLE) ----
function decodeRGBE(buf){
  const u8 = new Uint8Array(buf);
  let p = 0;
  for(;;){
    let e = p; while(u8[e] !== 10) e++;
    const line = String.fromCharCode.apply(null, u8.subarray(p, e));
    p = e + 1;
    if(line === '') break;
  }
  let w = 0, h = 0;
  { let e = p; while(u8[e] !== 10) e++;
    const res = String.fromCharCode.apply(null, u8.subarray(p, e)).split(/\s+/);
    p = e + 1; h = +res[1]; w = +res[3]; }
  const out = new Float32Array(w * h * 4);
  const ch = [new Uint8Array(w), new Uint8Array(w), new Uint8Array(w), new Uint8Array(w)];
  for(let y = 0; y < h; y++){
    if(u8[p] === 2 && u8[p+1] === 2){
      p += 4;
      for(let c = 0; c < 4; c++){
        let x = 0;
        while(x < w){
          const n = u8[p++];
          if(n > 128){ const m = Math.min(n - 128, w - x); const v = u8[p++]; ch[c].fill(v, x, x + m); x += m; }
          else { const m = Math.min(n, w - x); ch[c].set(u8.subarray(p, p + m), x); p += n; x += m; }
        }
      }
      for(let x = 0; x < w; x++){
        const ex = ch[3][x], s = ex ? Math.pow(2, ex - 136) : 0, i = (y * w + x) * 4;
        out[i] = ch[0][x] * s; out[i+1] = ch[1][x] * s; out[i+2] = ch[2][x] * s; out[i+3] = 1;
      }
    } else {
      for(let x = 0; x < w; x++){
        const r = u8[p], g = u8[p+1], b = u8[p+2], ex = u8[p+3]; p += 4;
        const s = ex ? Math.pow(2, ex - 136) : 0, i = (y * w + x) * 4;
        out[i] = r * s; out[i+1] = g * s; out[i+2] = b * s; out[i+3] = 1;
      }
    }
  }
  return { w, h, data: out };
}
function b64ToBuf(b64){
  const bin = atob(b64); const u8 = new Uint8Array(bin.length);
  for(let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8.buffer;
}

// ---- canopy mask: where the tree line closes, litter takes over from grass ----
const MASK_SIZE = 256, MASK_SPAN = 340;
let MASK_TEX = null, MASK_CV = null, MASK_CTX = null;
const MASK_ORIGIN = new THREE.Vector2(0, 0);
function buildMask(){
  if(!MASK_CV){
    MASK_CV = document.createElement('canvas'); MASK_CV.width = MASK_CV.height = MASK_SIZE;
    MASK_CTX = MASK_CV.getContext('2d');
    MASK_TEX = new THREE.CanvasTexture(MASK_CV);
    MASK_TEX.wrapS = MASK_TEX.wrapT = THREE.ClampToEdgeWrapping;
    MASK_TEX.minFilter = MASK_TEX.magFilter = THREE.LinearFilter;
    MASK_TEX.generateMipmaps = false;
  }
  const c = MASK_CTX, S = MASK_SIZE, span = MASK_SPAN;
  MASK_ORIGIN.set(player.x - span/2, player.z - span/2);
  c.fillStyle = '#000'; c.fillRect(0, 0, S, S);
  const toPx = (x, z) => [(x - MASK_ORIGIN.x) / span * S, (z - MASK_ORIGIN.y) / span * S];
  if(typeof COLLIDERS !== 'undefined'){
    for(const o of COLLIDERS){
      if(!(o.r > 0.55)) continue;                     // trunks only, not pebbles
      const [px, pz] = toPx(o.x, o.z);
      if(px < -20 || pz < -20 || px > S+20 || pz > S+20) continue;
      const rad = (7.5 + o.r * 3.0) / span * S;       // canopy footprint
      const g = c.createRadialGradient(px, pz, 0, px, pz, rad);
      g.addColorStop(0, 'rgba(255,255,255,0.30)');
      g.addColorStop(0.6, 'rgba(255,255,255,0.14)');
      g.addColorStop(1, 'rgba(255,255,255,0)');
      c.fillStyle = g; c.beginPath(); c.arc(px, pz, rad, 0, 7); c.fill();
    }
  }
  MASK_TEX.needsUpdate = true;
}

let TEX_READY = false;
function bootTextures(){
  if(typeof buildAtlasTextures === 'function') buildAtlasTextures();
  const keys = Object.keys(TEXSRC);
  if(!keys.length) return;
  let left = keys.length;
  for(const k of keys){
    // every file-backed COLOUR map is sRGB. `_diff` was the only pattern that got it, which
    // left the three floor decals (leaf litter, forest floor, moss overlay) in linear space,
    // so they drew far brighter than the floor they sit on.
    TEX[k] = imgTex(TEXSRC[k], /_diff$/.test(k) || /^decal_/.test(k));
    const t = TEX[k];
    let done = false;
    const fire = () => { if(done) return; done = true; if(--left === 0) applySurfaces(); };
    const poll = () => { if(t.image) fire(); else if(!done) setTimeout(poll, 16); };
    setTimeout(poll, 16);
  }
}

// one shader for the whole floor, built up in the four steps main asked for so a
// regression can be pinned to a change: #bisect=1 plain tile, 2 +normal map,
// 3 +multi-scale mix, 4 +canopy litter mask.
const BISECT = (()=>{ const m=/(?:^|[#&])bisect=([1-4])/.exec(location.hash); return m ? +m[1] : 4; })();

function groundPatch(){
  return (sh) => {
    sh.uniforms.uGrassMap = { value: TEX.grass_diff };
    sh.uniforms.uGrassNor = { value: TEX.grass_nor };
    sh.uniforms.uNormScale = { value: 0.42 };
    sh.uniforms.uLitterMap = { value: TEX.ground_diff };
    sh.uniforms.uCanopy = { value: MASK_TEX };
    sh.uniforms.uMaskOrigin = { value: MASK_ORIGIN };
    sh.uniforms.uMaskScale = { value: 1 / MASK_SPAN };
    sh.uniforms.uGreenAmt = { value: GREEN_AMT };
    sh.uniforms.uGreenTint = { value: new THREE.Vector3(GREEN_TINT[0], GREEN_TINT[1], GREEN_TINT[2]) };
    sh.uniforms.uLitterAmt = { value: LITTER_AMT };
    sh.uniforms.uTexLum = { value: TEX_LUM };
    sh.uniforms.uGreenGain = { value: GREEN_GAIN };
    sh.uniforms.uMeadow = { value: MEADOW };
    window.__gp = sh.uniforms;   // harness handle: tune the floor grade without a rebuild
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vWPosT;')
      .replace('#include <project_vertex>',
        '#include <project_vertex>\n  vWPosT = (modelMatrix * vec4(transformed,1.0)).xyz;');
    const head = '#include <common>\nvarying vec3 vWPosT;\nuniform sampler2D uGrassMap;\nuniform sampler2D uGrassNor;\nuniform float uNormScale;\nuniform sampler2D uLitterMap;\nuniform sampler2D uCanopy;\nuniform vec2 uMaskOrigin;\nuniform float uMaskScale;\nuniform float uGreenAmt;\nuniform vec3 uGreenTint;\nuniform float uLitterAmt;\nuniform float uTexLum;\nuniform float uGreenGain;\nuniform float uMeadow;';
    let body;
    if(BISECT <= 2){
      body = `
        vec2 wp = vWPosT.xz;
        vec3 base = texture2D(uGrassMap, wp * 0.150).rgb;`;
    } else if(BISECT === 3){
      body = `
        vec2 wp = vWPosT.xz;
        // DE-TILE: the near layer's grid was findable, because a 6.7 m tile laid straight
        // on the world lines its copies up. Warp its UVs with a slow noise (about a metre of
        // wander over tens of metres) and rotate the second layer 26 degrees against it, so
        // no two copies sit in the same relationship. One extra fetch, no extra geometry.
        vec2 _wr = texture2D(uGrassMap, wp * 0.0130 + vec2(0.31, 0.77)).rg - 0.5;
        vec2 wpW = wp + _wr * 0.90;
        mat2 _R = mat2(0.8988, 0.4384, -0.4384, 0.8988);
        vec3 g1 = texture2D(uGrassMap, wpW * 0.150).rgb;
        vec3 g2 = texture2D(uGrassMap, (_R * wp) * 0.049 + vec2(0.37, 0.11)).rgb;
        vec3 g3 = texture2D(uGrassMap, wp * 0.0087 + vec2(0.11, 0.63)).rgb;
        vec3 base = mix(g1, g2, 0.42) * (0.74 + 0.52 * g3.g);`;
    } else {
      body = `
        vec2 wp = vWPosT.xz;
        vec2 _wr = texture2D(uGrassMap, wp * 0.0130 + vec2(0.31, 0.77)).rg - 0.5;
        vec2 wpW = wp + _wr * 0.90;
        mat2 _R = mat2(0.8988, 0.4384, -0.4384, 0.8988);
        vec3 g1 = texture2D(uGrassMap, wpW * 0.150).rgb;
        vec3 g2 = texture2D(uGrassMap, (_R * wp) * 0.049 + vec2(0.37, 0.11)).rgb;
        vec3 g3 = texture2D(uGrassMap, wp * 0.0087 + vec2(0.11, 0.63)).rgb;
        vec3 grassC = mix(g1, g2, 0.42) * (0.60 + 0.74 * g3.g);
        vec3 l1 = texture2D(uLitterMap, wp * 0.230).rgb;
        vec3 l2 = texture2D(uLitterMap, wp * 0.071 + vec2(0.21, 0.53)).rgb;
        vec3 litterC = mix(l1, l2, 0.40) * (0.78 + 0.44 * g3.r);
        float canopy = clamp(texture2D(uCanopy, (wp - uMaskOrigin) * uMaskScale + 0.5).r, 0.0, 1.0) * uLitterAmt;
        // a second, slower octave: the meadow should drift in tone over tens of metres
        // instead of being one flat green
        float _slow = texture2D(uGrassMap, wp * 0.0021 + vec2(0.41, 0.07)).g;
        vec3 base = mix(grassC, litterC, canopy) * (0.80 + 0.42 * _slow);`;
    }
    // the meadow grade, on every step of the bisect so a step never changes two things:
    // keep the scan's luminance (that is the relief) and move its hue to the green the
    // blades are drawn in, so floor and cards read as one plant at two scales
    // the scan is dry straw and the vertex colour is the old painted meadow, so
    // multiplying them gives khaki. Split the scan into HUE and LUMINANCE instead:
    // push the hue to meadow green, rescale the luminance to a fixed floor brightness,
    // and let the vertex colour modulate that. One multiplication, one green.
    body += `
        float _lum = max(dot(base, vec3(0.2126, 0.7152, 0.0722)), 0.02);
        vec3 _hue = mix(base / _lum, uGreenTint, uGreenAmt);
        diffuseColor.rgb = _hue * (uTexLum * (0.62 + 0.76 * _lum));`;
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', head)
      .replace('#include <map_fragment>', '#include <map_fragment>' + body)
      .replace('#include <color_fragment>', `#include <color_fragment>
        // how much this vertex is meadow: 1 on grass and on anything neutral, falling
        // off where the vertex colour runs warm (sand, dry dirt, rock)
        float _mg = clamp(1.0 - (vColor.r - vColor.g) * 5.0, 0.0, 1.0);`)
      .replace('#include <dithering_fragment>', `#include <dithering_fragment>
        {
          // THE GRADE, last thing before the pixel leaves: the warm key light and the
          // filmic curve both pull the floor back toward khaki no matter how green the
          // albedo is (measured: albedo G/R 2.1 lands on screen at G/R 1.07). So the
          // meadow is graded in display space, where the eye actually reads it.
          float _l = dot(gl_FragColor.rgb, vec3(0.2126, 0.7152, 0.0722));
          gl_FragColor.rgb = mix(gl_FragColor.rgb, _l * uGreenTint * uGreenGain, _mg * uMeadow);
        }`);
    if(BISECT >= 2){
      // the normal map is sampled in WORLD space, not on the geometry UVs: the base
      // island mesh tiles its UVs at 7 m and the streamed chunks tile theirs per chunk,
      // so a material normal map smears into metre-scale tilts that catch the sun and
      // blow whole areas of the floor to cream.
      sh.fragmentShader = sh.fragmentShader.replace('#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
         {
           vec2 nuv = vWPosT.xz * 0.150;
           vec3 nmv = texture2D(uGrassNor, nuv).xyz * 2.0 - 1.0;
           vec3 nW = normalize(vec3(nmv.x * uNormScale, 1.0, nmv.y * uNormScale));
           normal = normalize((viewMatrix * vec4(nW, 0.0)).xyz);
         }`);
    }
  };
}

function applySurfaces(){
  if(TEX_READY) return;
  TEX_READY = true;
  buildMask();
  setInterval(buildMask, 4000);

  TERRAIN_MAT.map = TEX.grass_diff || null;
  TERRAIN_MAT.normalMap = null;              // perturbed in the patch, in world space
  TERRAIN_MAT.roughnessMap = null;
  TERRAIN_MAT.aoMap = null;
  TERRAIN_MAT.roughness = 1.0; TERRAIN_MAT.metalness = 0.0;
  TERRAIN_MAT.color.setRGB(1, 1, 1);
  TERRAIN_MAT.envMapIntensity = 0.38;
  TERRAIN_MAT.onBeforeCompile = groundPatch();
  TERRAIN_MAT.needsUpdate = true;

  // the base island mesh builds its own material at 7 m per UV tile: put it on the
  // same textured material so the floor is one surface
  let swapped = 0;
  scene.traverse(o => {
    if(o.isMesh && o.material && o.material !== TERRAIN_MAT && (o.name === 'terrain' || o.material.map === GROUND_TEX)){ o.material = TERRAIN_MAT; swapped++; }
  });
  window.__groundSwapped = swapped;

  // ---- bark: high contrast, dark base, finer grain ----
  if(TEX.bark_diff){ PROP_MAT.map = TEX.bark_diff; TEX.bark_diff.repeat.set(1.4, 1.4); }
  if(TEX.bark_nor){ PROP_MAT.normalMap = TEX.bark_nor; PROP_MAT.normalScale = new THREE.Vector2(1.5, 1.5); TEX.bark_nor.repeat.set(1.4, 1.4); }
  if(TEX.bark_arm){ PROP_MAT.roughnessMap = TEX.bark_arm; TEX.bark_arm.repeat.set(1.4, 1.4); }
  PROP_MAT.color.setRGB(0.80, 0.74, 0.66);
  PROP_MAT.onBeforeCompile = barkNearFade;   // a trunk in front of the lens fades instead of blocking
  PROP_MAT.envMapIntensity = 0.35;
  PROP_MAT.needsUpdate = true;
  PROP_PLAIN_MAT.envMapIntensity = 0.35;
  PROP_PLAIN_MAT.needsUpdate = true;
  // the grass cards are what the eye reads as "the grass": lift them to the same green
  // as the floor so blades read as grass growing out of grass, not weeds on dirt
  if(typeof GRASS_CARD_MAT !== 'undefined'){
    // under open sun the cards read as flecks of a much lighter green than the ground
    // they stand in, so the tint is pulled down and toward the terrain palette
    GRASS_CARD_MAT.color.setRGB(0.72, 0.80, 0.60);
    GRASS_CARD_MAT.needsUpdate = true;
  }

  // ---- rock ----
  if(ROCK_MAT){
    ROCK_MAT.map = TEX.rock_diff || null;
    ROCK_MAT.normalMap = TEX.rock_nor || null;
    ROCK_MAT.roughnessMap = TEX.rock_arm || null;
    ROCK_MAT.normalScale = new THREE.Vector2(1.1, 1.1);
    for(const t of [TEX.rock_diff, TEX.rock_nor, TEX.rock_arm]) if(t) t.repeat.set(1.6, 1.6);
    ROCK_MAT.envMapIntensity = 0.4;
    ROCK_MAT.needsUpdate = true;
    if(typeof syncScatterRock === 'function') syncScatterRock();   // the scatter rocks are a clone made before these maps existed
  }
  bootEnvironment();
  placeRealRocks();
  window.__texReady = true;
}

// ---- HDRI: decode, PMREM, scene.environment (ambient and fill only) ----
let HDRI_STATS = null;
function bootEnvironment(){
  try{
    const src = HDRISRC.forest_slope;
    if(!src) return;
    // the single-file build hands over base64; the site build hands over fetched bytes
    const hdr = decodeRGBE(typeof src === 'string' ? b64ToBuf(src) : src);
    const tex = new THREE.DataTexture(hdr.data, hdr.w, hdr.h, THREE.RGBAFormat, THREE.FloatType);
    tex.mapping = THREE.EquirectangularReflectionMapping;
    tex.minFilter = THREE.LinearFilter; tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    const pm = new THREE.PMREMGenerator(renderer);
    pm.compileEquirectangularShader();
    scene.environment = pm.fromEquirectangular(tex).texture;
    pm.dispose(); tex.dispose();
    const w = hdr.w, h = hdr.h, d = hdr.data;
    const band = (y0, y1) => {
      let r = 0, g = 0, b = 0, n = 0;
      for(let y = y0; y < y1; y++) for(let x = 0; x < w; x++){ const i = (y*w + x)*4; r += d[i]; g += d[i+1]; b += d[i+2]; n++; }
      return [r/n, g/n, b/n];
    };
    const skyC = band(1, Math.floor(h*0.16));
    const horC = band(Math.floor(h*0.44), Math.floor(h*0.56));
    const gndC = band(Math.floor(h*0.88), h-1);
    HDRI_STATS = { sky: skyC.map(v=>+v.toFixed(3)), horizon: horC.map(v=>+v.toFixed(3)), ground: gndC.map(v=>+v.toFixed(3)), size: [w,h] };
    const norm = (c, mixW) => {
      const m = Math.max(c[0], c[1], c[2], 1e-4);
      const r = c[0]/m, g = c[1]/m, b = c[2]/m;
      return new THREE.Color(r + (1-r)*mixW, g + (1-g)*mixW, b + (1-b)*mixW);
    };
    // the HDRI is the fill, never the key: the sun below is what lights the scene
    hemi.color.copy(norm(skyC, 0.55));
    hemi.groundColor.copy(norm(gndC, 0.35));
    hemi.intensity = GRADE === 'c' ? 0.74 : 0.85;
    hemi.color.setHex(0x9ec6f2);          // the sky half: blue, so shade is blue
    hemi.groundColor.setHex(0x6d5a38);    // the bounce half: warm earth
    amb.color.setHex(0x8fb6e0);
    amb.intensity = GRADE === 'c' ? 0.22 : 0.26;   // shade lifts toward blue, never black
    // warm haze, pushed out so the tree line stays readable
    // a cool haze, not a cream one: the warm haze turned the far tree line into a
    // white band on the horizon instead of washing it toward the sky
    const haze = new THREE.Color(0xc6d2d8).lerp(norm(skyC, 0.4), 0.45);
    if(scene.fog){
      scene.fog.color.copy(haze);
      // distance has to wash out: at 0.0037 the far tree line was as saturated as the
      // grass at his feet, which is why the world had no depth
      scene.fog.density = GRADE === 'c' ? 0.0042 : 0.0048;
    }
    renderer.setClearColor(haze.getHex(), 1);
    window.__envOK = true;
  }catch(e){ window.__envError = String((e && e.message) || e); }
}

// ---- key light: warm, low, long shadows; the tone map does the rest ----
(function lightingPass(){
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  // 1.18-1.30 clipped the meadow to flat green: the highlights had nowhere to go.
  renderer.toneMappingExposure = GRADE === 'c' ? 1.40 : 1.36;   // one exposure for every pass, so frames compare
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  // low warm key, blue sky fill: shadowed sides have to pick up sky, not grey out
  sun.color.setHex(0xffc98c);
  sun.intensity = GRADE === 'c' ? 4.4 : 3.6;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.camera.left = -30; sun.shadow.camera.right = 30;
  sun.shadow.camera.top = 30; sun.shadow.camera.bottom = -30;
  sun.shadow.camera.near = 1; sun.shadow.camera.far = 280;
  sun.shadow.bias = -0.00035;
  sun.shadow.normalBias = 0.028;
  sun.shadow.camera.updateProjectionMatrix();
  fill.color.setHex(0xa8c4d8);
  fill.intensity = 0.10;
  const vg = document.createElement('div');
  vg.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:5;' +
    'background:radial-gradient(ellipse at 50% 48%, rgba(0,0,0,0) 52%, rgba(0,0,0,0.08) 82%, rgba(0,0,0,0.18) 100%)';
  document.body.appendChild(vg);
})();

// ---- the two scanned rocks, placed in the world ----
function placeRealRocks(){
  const spots = [
    ['rock_face_01', 14, -9,  2.6],
    ['rock_07',     -17, 12,  2.0],
    ['rock_07',       6, 26,  1.5],
    ['rock_face_01', -30, -14, 3.4]
  ];
  for(const [key, dx, dz, hgt] of spots){
    // never drop a boulder into the sea: it reads as a broken water plane
    if(terrainHeight(player.x + dx, player.z + dz) < SEA_Y + 1.0) continue;
    try{
      const res = spawnAsset(key, player.x + dx, 0, player.z + dz, (dx*0.7 + dz) % 6.283, { seat: true });
      const g = res && res.obj;
      if(g){
        fitAsset(g, hgt);
        g.updateMatrixWorld(true);
        const bb = assetBounds(g);              // fit first, then sit it back on the ground
        if(isFinite(bb.minY)) g.position.y += (terrainHeight(g.position.x, g.position.z) - bb.minY);
        g.updateMatrixWorld(true);
        g.traverse(o => { if(o.isMesh){ o.material = ROCK_MAT; o.castShadow = true; o.receiveShadow = true; } });
      }
    }catch(e){ window.__rockErr = String((e && e.message) || e); }
  }
}


// ---------- CAMP: the loop. Hunt, earn, buy the next rifle, hunt again ----------
// The preparation screen is a DOM overlay and every interaction on it is a tap on a row that
// is already in the frame, so the phone keeps the controls it has: no new touch scheme.
// The chart is drawn from the same terrainHeight() the world is built from, so the shape is
// the real island, and the target is deliberately wobbled off the anchor: the map gets you
// to the right ground, the last few metres are the hunt.
const CAMP = {
  KEY: 'garoForestCamp.v1',
  money: 0, tier: 0, open: false, hintT: 0,
  tiers: [
    { name:'RIFLE MK I',  mag:6, reload:1.80, price:0,   desc:'6 rounds \u00b7 1.8 s reload' },
    { name:'RIFLE MK II', mag:8, reload:1.15, price:400, desc:'8 rounds \u00b7 1.15 s reload' }
  ],
  // what the island pays for a clean kill. A hare is worth the walk, a bear is worth the risk.
  price: { rabbit:12, bird:6, boar:55, elk:80, bear:180 },
  label: { rabbit:'HARE', bird:'BIRD', boar:'BOAR', elk:'ELK', bear:'BEAR' },
  base: null, baseKey: ''
};

function campSave(){
  try{ localStorage.setItem(CAMP.KEY, JSON.stringify({ money: CAMP.money|0, tier: CAMP.tier|0 })); }catch(e){}
}
function campLoad(){
  try{
    const raw = localStorage.getItem(CAMP.KEY); if(!raw) return;
    const o = JSON.parse(raw);
    if(typeof o.money === 'number' && isFinite(o.money)) CAMP.money = Math.max(0, Math.round(o.money));
    if(typeof o.tier === 'number') CAMP.tier = Math.max(0, Math.min(CAMP.tiers.length-1, o.tier|0));
  }catch(e){}
}
function campCash(){ return '$' + (CAMP.money|0); }

// the rifle you own decides the magazine and the reload. Nothing else about the shot changes:
// lethality stays where the hit lands.
function campApplyGear(){
  const t = CAMP.tiers[CAMP.tier] || CAMP.tiers[0];
  if(typeof WPN !== 'undefined'){
    WPN.magSize = t.mag;
    WPN.reloadTime = t.reload;
    WPN.mag = Math.min(WPN.mag || t.mag, t.mag);
    if(typeof updateAmmoHud === 'function') updateAmmoHud();
  }
}

// every kill pays, from the one place a rig can die
function campAward(a){
  if(!a) return 0;
  const base = CAMP.price[a.kind] || 0;
  if(!base) return 0;
  const gain = a.big ? Math.round(base*1.6) : base;
  CAMP.money += gain;
  campRunNote(a, gain);
  campSave();
  if(typeof huntBanner === 'function') huntBanner('+$' + gain + '   ' + (CAMP.label[a.kind] || ''));
  if(typeof updateScoreHud === 'function') updateScoreHud();
  campRefresh();
  return gain;
}

// a shot was fired: prey runs, the bear comes to look
function beastsHearShot(px, pz){
  if(typeof BEAST === 'undefined' || !BEAST.list) return;
  for(const a of BEAST.list){
    if(!a.alive || !a.cfg) continue;
    const d = Math.hypot(a.x - px, a.z - pz);
    if(a.cfg.flee){
      if(d < 85 && a.state !== 'flee'){
        a.state = 'flee'; a.t = 0;
        a.dir = Math.atan2(a.x - px, a.z - pz);
      }
    } else if(d < 38 && (a.state === 'idle' || a.state === 'wander')){
      a.state = 'chase'; a.t = 0;
    }
  }
}

// ---------- the chart ----------
// The island drawn once from the height field, cached, then stamped with the live markers.
const CAMP_EXT = 830;   // the island reaches about 720 m out; the chart needs margin or it clips
function campColour(hh, slope){
  let r, g, b;
  if(hh < 0.5){ r = 17; g = 36; b = 44; }                 // open sea
  else if(hh < 2.2){ r = 106; g = 99; b = 70; }           // shore
  else {
    const t = Math.min(1, (hh - 2.2) / 44);
    r = 50 + 42*t; g = 76 + 40*t; b = 38 + 26*t;          // meadow to dark green up the slope
    if(hh > 32){ const k = Math.min(1, (hh - 32) / 26); r += 48*k; g += 44*k; b += 42*k; }
  }
  const sh = 1 - Math.min(0.42, slope*0.5);
  return [Math.round(r*sh), Math.round(g*sh), Math.round(b*sh)];
}

function campChart(g, w, h){
  const s = Math.min(w, h) / (CAMP_EXT*2);
  const cx = w/2, cy = h/2;
  // the open sea fills the whole frame, not just the sampled square: a dark band down each
  // side of the chart reads as a broken canvas rather than water
  g.fillStyle = 'rgb(17,36,44)';
  g.fillRect(0, 0, w, h);
  // open water deepens away from the island, so the space beside a wide chart reads as sea
  const sea = g.createRadialGradient(cx, cy, s*90, cx, cy, Math.max(w, h)*0.8);
  sea.addColorStop(0, 'rgba(34,64,76,.85)');
  sea.addColorStop(1, 'rgba(6,13,17,.95)');
  g.fillStyle = sea;
  g.fillRect(0, 0, w, h);
  const N = 108, cell = (CAMP_EXT*2)/N;
  const px = cell*s + 0.7;
  for(let j=0;j<N;j++){
    const wz = -CAMP_EXT + (j+0.5)*cell;
    for(let i=0;i<N;i++){
      const wx = -CAMP_EXT + (i+0.5)*cell;
      const hh = terrainHeight(wx, wz);
      const slope = Math.abs(terrainHeight(wx + 3.5, wz) - hh) / 3.5;
      const c = campColour(hh, slope);
      g.fillStyle = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
      g.fillRect(cx + wx*s - px/2, cy + wz*s - px/2, px, px);
    }
  }
  // the river, from the same samples the water surface is built on
  if(typeof RIVER_SAMPLES !== 'undefined' && typeof riverHW === 'function'){
    g.strokeStyle = '#22414c';
    g.lineCap = 'round'; g.lineJoin = 'round';
    for(let pass=0; pass<2; pass++){
      g.lineWidth = Math.max(1.4, (pass ? 2.2 : 3.6));
      g.beginPath();
      for(let i=0;i<RIVER_SAMPLES.length;i++){
        const q = RIVER_SAMPLES[i];
        const X = cx + q[0]*s, Y = cy + q[1]*s;
        if(i === 0) g.moveTo(X, Y); else g.lineTo(X, Y);
      }
      g.stroke();
    }
  }
  // a hairline coast so the shape reads at a glance
  g.strokeStyle = 'rgba(196,222,196,.22)';
  g.lineWidth = 1;
  g.strokeRect(0.5, 0.5, w-1, h-1);
}

function campTargetPos(){
  const c = (typeof HUNT !== 'undefined' && HUNT.contracts) ? HUNT.contracts[HUNT.step] : null;
  if(!c) return null;
  const r = huntRegion(c.key);
  // deliberate, deterministic wobble: the chart says which ground, not which tree
  const jx = Math.sin(HUNT.step*12.9898 + 4.1) * 26;
  const jz = Math.cos(HUNT.step*78.233 + 1.7) * 26;
  return { x:r.x + jx, z:r.z + jz, region:c.region, label:c.label };
}

function campMarkers(g, w, h){
  const s = Math.min(w, h) / (CAMP_EXT*2);
  const cx = w/2, cy = h/2;
  const tp = campTargetPos();
  if(tp){
    const X = cx + tp.x*s, Y = cy + tp.z*s, R = Math.max(9, 34*s);
    g.save();
    g.strokeStyle = 'rgba(232,200,106,.95)';
    g.lineWidth = 1.6;
    g.setLineDash([4, 4]);
    g.beginPath(); g.arc(X, Y, R, 0, Math.PI*2); g.stroke();
    g.setLineDash([]);
    g.beginPath();
    g.moveTo(X-R-4, Y); g.lineTo(X-3, Y);
    g.moveTo(X+3, Y); g.lineTo(X+R+4, Y);
    g.moveTo(X, Y-R-4); g.lineTo(X, Y-3);
    g.moveTo(X, Y+3); g.lineTo(X, Y+R+4);
    g.stroke();
    g.fillStyle = 'rgba(232,200,106,.95)';
    g.font = '700 9px ui-monospace,monospace';
    g.textAlign = 'center';
    g.fillText('TARGET', X, Y - R - 7);
    g.restore();
  }
  // you
  const PX = cx + player.x*s, PY = cy + player.z*s;
  g.save();
  g.fillStyle = '#f2ffe8';
  g.strokeStyle = 'rgba(10,16,10,.95)';
  g.lineWidth = 2.4;
  g.beginPath(); g.arc(PX, PY, 5.0, 0, Math.PI*2); g.fill(); g.stroke();
  // a short line for which way you face (yaw 0 faces -z, which is up the chart)
  const fx = -Math.sin(player.yaw), fz = -Math.cos(player.yaw);
  g.strokeStyle = '#f2ffe8'; g.lineWidth = 1.6;
  g.beginPath(); g.moveTo(PX, PY); g.lineTo(PX + fx*9, PY + fz*9); g.stroke();
  g.restore();
  // compass + scale
  g.save();
  g.fillStyle = 'rgba(226,240,214,.65)';
  g.font = '700 9px ui-monospace,monospace';
  g.textAlign = 'left';
  g.fillText('N', 6, 14);
  g.beginPath(); g.moveTo(9, 18); g.lineTo(9, 30); g.strokeStyle = 'rgba(226,240,214,.5)'; g.stroke();
  g.fillText('ISLAND CHART \u00b7 APPROXIMATE', 6, h - 6);
  // scale bar: 200 m, drawn at the chart's own scale
  const barPx = 200*s;
  if(barPx > 18){
    const bx = w - 10 - barPx, by = h - 10;
    g.strokeStyle = 'rgba(226,240,214,.55)'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(bx, by); g.lineTo(bx + barPx, by);
    g.moveTo(bx, by - 3); g.lineTo(bx, by + 3);
    g.moveTo(bx + barPx, by - 3); g.lineTo(bx + barPx, by + 3);
    g.stroke();
    g.fillStyle = 'rgba(226,240,214,.6)';
    g.textAlign = 'right';
    g.fillText('200 m', bx + barPx, by - 6);
  }
  g.restore();
}

function campMapDraw(){
  const cv = document.getElementById('campMap');
  if(!cv) return;
  const w = Math.max(140, Math.round(cv.clientWidth || 420));
  const h = Math.max(100, Math.round(cv.clientHeight || 250));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const key = w + 'x' + h + '@' + dpr;
  if(!CAMP.base || CAMP.baseKey !== key){
    const b = document.createElement('canvas');
    b.width = Math.round(w*dpr); b.height = Math.round(h*dpr);
    const bg = b.getContext('2d');
    bg.setTransform(dpr, 0, 0, dpr, 0, 0);
    campChart(bg, w, h);
    CAMP.base = b; CAMP.baseKey = key;
  }
  cv.width = Math.round(w*dpr); cv.height = Math.round(h*dpr);
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.drawImage(CAMP.base, 0, 0, w, h);
  campMarkers(g, w, h);
}

// ---------- the screen ----------
function campRefresh(){
  const m = document.getElementById('campMoney');
  if(m) m.textContent = campCash();
  const t = CAMP.tiers[CAMP.tier] || CAMP.tiers[0];
  const nxt = CAMP.tiers[CAMP.tier + 1] || null;
  const rn = document.getElementById('campRifleName');
  const rd = document.getElementById('campRifleDesc');
  const buy = document.getElementById('campRifleBuy');
  if(rn) rn.textContent = t.name;
  // one icon per rifle tier, from Garo's UI art
  const ic = document.getElementById('campRifleIcon');
  if(ic){
    const want = 'assets/ui/' + (CAMP.tier > 0 ? 'icon_rifle_mk2.png' : 'icon_rifle.png');
    if(ic.getAttribute('src') !== want) ic.setAttribute('src', want);
  }
  if(rd) rd.textContent = t.desc;
  if(buy){
    if(!nxt){
      buy.textContent = 'BEST RIFLE';
      buy.disabled = true;
    } else {
      buy.textContent = 'BUY ' + nxt.name + '  $' + nxt.price;
      buy.disabled = CAMP.money < nxt.price;
    }
  }
  const c = (typeof HUNT !== 'undefined' && HUNT.contracts) ? HUNT.contracts[HUNT.step] : null;
  const tn = document.getElementById('campTargetName');
  const td = document.getElementById('campTargetDesc');
  if(tn) tn.textContent = c ? c.label : 'SEASON COMPLETE';
  if(td) td.textContent = c ? (c.region + ' \u00b7 ' + (HUNT.counts[HUNT.step]|0) + ' / ' + c.need + ' taken') : 'every contract is closed';
  const st = document.getElementById('campStart');
  if(st) st.textContent = CAMP.money || CAMP.tier ? 'BACK OUT' : 'START HUNT';
}

function campBuy(){
  const nxt = CAMP.tiers[CAMP.tier + 1];
  const hint = document.getElementById('campHint');
  if(!nxt) return;
  if(CAMP.money < nxt.price){
    if(hint){
      hint.textContent = 'NOT ENOUGH \u00b7 $' + (nxt.price - CAMP.money) + ' SHORT';
      hint.style.opacity = '1'; CAMP.hintT = 2.4;
    }
    return;
  }
  CAMP.money -= nxt.price;
  CAMP.tier++;
  campSave(); campApplyGear(); campRefresh();
  if(hint){ hint.textContent = nxt.name + ' \u00b7 IN THE RACK'; hint.style.opacity = '1'; CAMP.hintT = 2.4; }
}

function campOpenScreen(){
  CAMP.open = true;
  const el = document.getElementById('camp');
  if(el) el.style.display = 'flex';
  campRefresh();
  // the overlay has to be laid out before its canvas can be measured
  requestAnimationFrame(()=>{ campMapDraw(); });
  if(typeof player !== 'undefined'){ player.vy = 0; }
}

function campCloseScreen(){
  CAMP.open = false;
  const el = document.getElementById('camp');
  if(el) el.style.display = 'none';
}

// leaving the camp puts you on the ground the current contract lives on: the chart gets you
// to the right valley, and the walk from there is the hunt
function campStartHunt(){
  campCloseScreen();
  // STARTING A HUNT ALWAYS STARTS IT ALIVE. If he goes down and taps back to camp before the
  // respawn countdown has run out, the corpse would otherwise be carried into the next hunt:
  // no movement, no firing, camera still turning. That is a dead game that looks alive.
  if(typeof player !== 'undefined' && player.dead && typeof playerRespawn === 'function'){
    try{ playerRespawn(); }catch(e){}
  }
  campRunStart();
  if(typeof huntRespawnPoint === 'function'){
    const p = huntRespawnPoint();
    player.x = p.x; player.z = p.z;
    player.y = terrainHeight(p.x, p.z);
    player.vy = 0;
    if(typeof World !== 'undefined') World.update(player.x, player.z, true);
  }
  if(typeof huntHud === 'function') huntHud();
  if(typeof updateScoreHud === 'function') updateScoreHud();
  const tp = campTargetPos();
  if(tp && typeof huntBanner === 'function') huntBanner(tp.label + '  \u00b7  ' + tp.region);
}

function campUpdate(dt){
  if(CAMP.hintT > 0){
    CAMP.hintT -= dt;
    if(CAMP.hintT <= 0){ const h = document.getElementById('campHint'); if(h) h.style.opacity = '0'; }
  }
}


// ---------- the end of a hunt ----------
// A run starts when he leaves the camp and ends when he comes back or goes down. The result
// says what he did, what it was worth and whether it was any good, because a hunt that just
// stops is a walk in the woods.
CAMP.run = { on:false, t:0, shots0:0, kills:{}, earned:0, hits:0 };

function campRunStart(){
  CAMP.run = { on:true, t:0, shots0: (typeof WPN!=='undefined' ? WPN.shots : 0), kills:{}, earned:0, hits:0 };
}

function campRunNote(a, gain){
  const r = CAMP.run;
  if(!r.on) return;
  r.kills[a.kind] = (r.kills[a.kind]||0) + 1;
  r.earned += gain || 0;
}

function campRunEnd(reason){
  const r = CAMP.run;
  if(!r.on){ campOpenScreen(); return; }
  r.on = false;
  const shots = Math.max(0, ((typeof WPN!=='undefined'?WPN.shots:0)) - r.shots0);
  let kills = 0, lines = [];
  for(const k in r.kills){
    const n = r.kills[k];
    if(!n) continue;
    kills += n;
    lines.push('<div class="rrow"><span>' + (CAMP.label[k]||k) + '</span><span>x' + n + '</span></div>');
  }
  if(!lines.length) lines.push('<div class="rrow"><span>NOTHING TAKEN</span><span>-</span></div>');
  const mins = Math.floor(r.t/60), secs = Math.floor(r.t%60);
  const acc = shots ? Math.round(100*kills/shots) : 0;
  // what the run was worth, in his own words rather than a score
  let verdict;
  if(kills === 0) verdict = shots ? 'A CLEAN MISS' : 'AN EMPTY WALK';
  else if(r.earned >= 150) verdict = 'A GOOD HUNT';
  else if(kills >= 2) verdict = 'A STEADY HUNT';
  else verdict = 'ONE FOR THE POT';
  const set = (id, v)=>{ const e=document.getElementById(id); if(e) e.innerHTML = v; };
  set('resKills', lines.join(''));
  set('resVerdict', verdict);
  set('resShots', String(shots));
  set('resAcc', shots ? acc + '%' : '-');
  set('resEarned', '$' + r.earned);
  set('resTime', mins + 'm ' + (secs<10?'0':'') + secs + 's');
  set('resReason', reason === 'DOWN' ? 'YOU WENT DOWN' : 'BACK AT CAMP');
  const el = document.getElementById('result');
  if(el) el.style.display = 'flex';
  const c = document.getElementById('camp');
  if(c) c.style.display = 'none';
  CAMP.open = true;                       // the world is held still while the result is up
}

function campResultClose(){
  const el = document.getElementById('result');
  if(el) el.style.display = 'none';
  campOpenScreen();
}

function campRunTick(dt){ if(CAMP.run.on) CAMP.run.t += dt; }

function campInit(){
  campLoad();
  campApplyGear();
  const start = document.getElementById('campStart');
  if(start) start.addEventListener('click', e=>{ e.preventDefault(); campStartHunt(); });
  const buy = document.getElementById('campRifleBuy');
  if(buy) buy.addEventListener('click', e=>{ e.preventDefault(); campBuy(); });
  const open = document.getElementById('campBtn');
  if(open) open.addEventListener('click', e=>{ e.preventDefault(); campRunEnd('CAMP'); });
  const rbtn = document.getElementById('resToCamp');
  if(rbtn) rbtn.addEventListener('click', e=>{ e.preventDefault(); campResultClose(); });
  window.__campRunEnd = campRunEnd;
  window.addEventListener('resize', ()=>{ if(CAMP.open) setTimeout(campMapDraw, 120); });
  window.__camp = CAMP;
  window.__campOpen = campOpenScreen;
  window.__campClose = campCloseScreen;
  window.__campAward = campAward;
  campOpenScreen();
}

// ---- assets arrive already fetched by the page loader (generated by build2.mjs) ----
(function(){
  var B = window.__BUF || {};
  var rows = window.__SITE_MAN || { models:[], textures:[], atlases:[], hdri:[] };
  for(var i=0;i<rows.models.length;i++){
    var r = rows.models[i];
    registerAsset({ key:r.key, buf:B[r.path] || null, role:r.role, scale:r.scale,
      clips:r.clips, merge:r.merge, shadow:r.shadow, textures:r.textures });
  }
  for(var j=0;j<rows.textures.length;j++) registerTex(rows.textures[j].name, rows.textures[j].path);
  for(var k=0;k<rows.atlases.length;k++){ var a = rows.atlases[k];
    registerAtlas({ key:a.key, url:a.path, x0:a.x0, x1:a.x1, y0:a.y0, y1:a.y1, h:a.h }); }
  if(rows.hdri.length && B[rows.hdri[0].path]) registerHDRI(rows.hdri[0].name, B[rows.hdri[0].path]);
  if(typeof auditAssets === 'function') auditAssets();
  bootTextures();
  if(window.__assetsReady) window.__assetsReady();
})();

// ---------- boot: everything that needs the world, the textures and the loaded assets ----------
// This used to sit at the end of 05-main.js, which runs BEFORE the asset table is filled, so
// setupBeasts() and the first huntSpawnQuarry() found no rig and quietly spawned nothing: the
// shipped game had an empty forest and a first contract with no quarry. It now runs last.
World.update(player.x, player.z, true);   // queue the near ring, now that every asset row exists
setupInput(canvas);
buildCharacter();
setupWeapons();
if(typeof attachCaveFacade==="function") attachCaveFacade(typeof CAVE_GROUP!=="undefined" ? CAVE_GROUP : null);
  if(typeof setupAnimals==='function') setupAnimals();
  if(typeof setupBeasts==='function') setupBeasts();
  if(typeof setupBlobShadows==='function') setupBlobShadows();
  if(typeof setupBlood==='function') setupBlood();
  if(typeof huntSetup==='function') huntSetup();
  if(typeof campInit==='function') campInit();

// place the player on the ground
player.y = terrainHeight(player.x, player.z);

// ---------- loop ----------
if(typeof postInit==='function') postInit();
const clock = new THREE.Clock();
let frames=0, fpsAcc=0, fps=0, fpsSamples=[], slowTime=0, quality=2;
// HONEST COUNTER: fpsAcc used to accumulate the CLAMPED dt, so every frame slower than 100 ms
// divided out to exactly 10 fps and the clamp read as a measurement. Keep the clamp for the
// simulation (it stops a slow phone playing in slow motion) and count the raw clock.
let rawAcc=0, rawMsSamples=[];
const hud=document.getElementById('hud');

// ---------- frame-time readout ----------
let perfEl = null, perfOn = false, perfTap = 0, perfTapT = 0;
function perfShow(on){
  perfOn = !!on;
  if(perfOn && !perfEl){
    perfEl = document.createElement('div');
    perfEl.id = 'perf';
    perfEl.style.cssText = 'position:fixed;left:8px;top:44px;z-index:30;font:700 10px/1.5 ui-monospace,monospace;'+
      'color:#e8f4dc;background:rgba(10,18,12,.58);padding:4px 6px;border-radius:4px;'+
      'pointer-events:none;white-space:pre;letter-spacing:.2px';
    document.body.appendChild(perfEl);
  }
  if(perfEl) perfEl.style.display = perfOn ? 'block' : 'none';
}
if(/[?#&]fps/.test(location.href)) perfShow(true);
window.__perfShow = perfShow;

// one sweep of the static scene for materials that ask for vertex colours they never got
if(typeof ensureVertexColour === 'function') ensureVertexColour(scene);

const loadEl=document.getElementById('load');
const fpsEl=null;          // no debug counter in the build
let showFps=false;
let showHud=false;
window.addEventListener('keydown', e=>{ if(e.code==='KeyF'){ showHud=!showHud; hud.style.display=showHud?'block':'none'; } });

let _vcTick = 0, _vcChunks = -1;
function tick(){
 try{
  // a 0.05 cap means anything under 20 fps plays in slow motion: reloads, the death
  // countdown and every animal step run slower than the clock on the wall. 0.1 keeps
  // real time down to 10 fps, which is where a mid-range phone actually sits.
  const rawDt = clock.getDelta();
  const dt = Math.min(rawDt, 0.10);      // simulation only, never the fps denominator
  const t = clock.elapsedTime;
  if(typeof _glbTickAnimators === 'function') _glbTickAnimators(dt);
  water.mat.uniforms.uTime.value = t;
  if(water.mat.uniforms.uSunDir) water.mat.uniforms.uSunDir.value.copy(sun.position).normalize();
  if(typeof LEAF_U !== 'undefined') LEAF_U.value = t;
  sea.mat.uniforms.uTime.value = t;
  clouds.material.uniforms.uTime.value = t;
  POND_MAT.uniforms.uTime.value = t;
  clouds.visible = camera.position.y < 180;      // never let the layer cover the island from above
  sky.position.copy(camera.position);
  if(!(typeof CAMP !== 'undefined' && CAMP.open)) updatePlayer(dt);   // the camp screen holds the player still
  updateWeapons(dt);
  if(typeof campUpdate==='function') campUpdate(dt);
  if(typeof campRunTick==='function') campRunTick(dt);
  if(typeof updateAnimals==='function') updateAnimals(dt);
  if(typeof updateBeasts==='function') updateBeasts(dt);
  if(typeof deathUpdate==='function') deathUpdate(dt);
  if(typeof huntUpdate==='function') huntUpdate(dt);
  if(typeof survivalUpdate==='function') survivalUpdate(dt);
  World.update(player.x, player.z);
  if(typeof GroundCover!=='undefined') GroundCover.update(player.x, player.z);
  // anything added after a chunk was built escaped the first sweep: re-run over the scene
  // every two seconds. Already-fixed geometry is skipped, so this is a walk, not a rebuild.
  if((World.chunks.size !== _vcChunks || (++_vcTick % 300) === 0) && typeof ensureVertexColour === 'function'){
    _vcChunks = World.chunks.size;
    ensureVertexColour(scene);
  }
  if(typeof grassFieldStep==='function') grassFieldStep(player.x, player.z);
  if(typeof LEAF_PLAYER!=='undefined') LEAF_PLAYER.value.set(player.x, player.y+1.0, player.z);
  if(loadEl && World.chunks.size >= 18 && loadEl.style.opacity !== '0'){
    loadEl.style.opacity = '0';
    setTimeout(()=>{ loadEl.style.display='none'; }, 600);
  }
  // shadows every third frame, not every other: a 1/3-frame shadow is invisible at this
  // light angle, and the pass is the single most expensive thing in the frame
  if((shFrame++ % 3) === 0) renderer.shadowMap.needsUpdate = true;
  sun.position.set(player.x+SUN_OFFSET.x, player.y+SUN_OFFSET.y, player.z+SUN_OFFSET.z);
  sun.target.position.set(player.x, player.y, player.z);
  sun.target.updateMatrixWorld();
  if(typeof postRender==='function') postRender(); else renderer.render(scene, camera);
  // one cube capture for the water's reflections, after the first real frame so the world is built
  if(!window.__waterEnvTried){
    window.__waterEnvTried = true;
    try{ if(typeof water!=='undefined' && water.captureWaterEnv) window.__waterEnvOk = water.captureWaterEnv(); }catch(e){ window.__waterEnvErr = String(e).slice(0,120); }
  }

  // ---- frame time, for a real phone: off by default, add #fps to the address or tap
  // CREDITS five times. The same numbers are on window.__perf for a driver to read.
  frames++; rawAcc += rawDt;
  if(rawAcc >= 0.5){
    const _ms = 1000*rawAcc/Math.max(frames,1);       // real frame time, unclamped
    fps = frames/rawAcc; frames=0; rawAcc=0;
    rawMsSamples.push(_ms); if(rawMsSamples.length>16) rawMsSamples.shift();
    const _sorted = rawMsSamples.slice().sort((x,y)=>x-y);
    const _medMs = _sorted[Math.floor(_sorted.length/2)];
    fpsSamples.push(fps); if(fpsSamples.length>8) fpsSamples.shift();
    if(fpsEl && showFps) fpsEl.textContent = fps.toFixed(1)+' fps';
    const _sc = window.__perfScene || {calls:0, tris:0};
    window.__perf = { fps:+fps.toFixed(1), ms:+_ms.toFixed(1), medMs:+_medMs.toFixed(1),
                      clamped:+(dt*1000).toFixed(1),          // what the old counter would have counted
                      calls:_sc.calls, tris:_sc.tris,
                      frames:((window.__perf&&window.__perf.frames)||0)+1 };
    if(perfEl && perfOn) perfEl.textContent =
      fps.toFixed(1)+' fps   '+window.__perf.ms.toFixed(1)+' ms\n'+
      _sc.calls+' draws   '+(Math.round(_sc.tris/100)/10).toFixed(1)+'k tris';

    // adaptive resolution: drop pixel ratio if we are consistently slow
    if(fps < 30 && quality>0){
      slowTime += 0.5;
      if(slowTime>1.5){
        quality--; slowTime=0;
        PR = Math.max(1.0, PR-0.3); applyPR();
      }
    } else slowTime=0;

    if(showHud){
      const info = renderer.info.render;
      hud.textContent = 'fps '+fps.toFixed(1)+'  calls '+info.calls+'  tris '+info.triangles+
        '  pr '+PR.toFixed(2)+'\nx '+player.x.toFixed(1)+' z '+player.z.toFixed(1)+' y '+player.y.toFixed(1);
    }
  }
  }catch(e){ window.__tickErr = e.message+' | '+String(e.stack).slice(0,600); }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// the hint is driven by survivalUpdate now

// ---------- debug / test hook ----------
// MERGE, never replace: 09-audio.js has already put game.audio on this object, and a plain
// assignment here wiped it, which left the whole build silent with no error anywhere.
window.game = Object.assign(window.game || {}, {
  ready: true,
  get fps(){ return fps; },
  get player(){ return {x:player.x, y:player.y, z:player.z, yaw:player.yaw, pitch:player.pitch}; },
  get stats(){ const i=renderer.info.render; return {calls:i.calls, triangles:i.triangles, pixelRatio:PR, quality:quality, fps:fps}; },
  setPos(x,z,yaw){ player.x=x; player.z=z; player.y=terrainHeight(x,z); if(yaw!==undefined) player.yaw=yaw; },
  setLook(yaw,pitch){ player.yaw=yaw; player.pitch=pitch; },
  freeCam(on){ window.__freeCam = !!on; },
  fogOff(){ scene.fog = null; },
  overview(cx,cz,h){ // debug: look straight down at the map
    window.__freeCam = true;
    camera.position.set(cx===undefined?0:cx, h===undefined?190:h, cz===undefined?0:cz);
    camera.lookAt(camera.position.x, 0, camera.position.z+0.01);
    camera.updateProjectionMatrix();
  },
  charSilhouette,
  teleport(x,z,yaw,pitch){ player.x=x; player.z=z; if(yaw!==undefined) player.yaw=yaw; if(pitch!==undefined) player.pitch=pitch; player.y=terrainHeight(x,z);
    if(typeof updatePlayer==='function'){ updatePlayer(0.016); if(typeof camera!=='undefined') camera.updateMatrixWorld(true); } },
  playerRef(){ return player; },
  weapons: WPN,
  aim(on){ WPN.aimHeld = !!on; },
  shoot(){ return fire(); },
  reload(){ startReload(); },
  marks(){ return WPN.marks.length; },
  crosshairHit(){ _ray.setFromCamera({x:0,y:0}, camera); _ray.far = 420;
    const h = _ray.intersectObjects(hitTargets(), true)[0];
    return h ? {d:+h.distance.toFixed(1), name:h.object.name||'', mat:h.object.material&&h.object.material.type, point:[+h.point.x.toFixed(1),+h.point.y.toFixed(1),+h.point.z.toFixed(1)]} : null; },
  charFreeze(v){ CHR.freeze = v; },
  charPhase(){ return CHR.phase; },
  charStep(dt,moving,spd){ updateCharacter(dt,moving,spd); CHR.root.updateMatrixWorld(true); },
  charFoot(which){ return CHR.legs[which].foot.getWorldPosition(new THREE.Vector3()); },
  camAt(x,y,z,tx,ty,tz){ window.__freeCam = true; camera.position.set(x,y,z); camera.lookAt(tx,ty,tz); },
  terrainHeight: terrainHeight,
  get counts(){ return World.stats(); },
  scene: scene,
  camera: camera,
  renderer: renderer,
  trail(){ return TRAIL.map(p=>({x:p[0], z:p[1]})); },
  riverPoint(t){ const s=RIVER_SAMPLES[Math.floor(t*(RIVER_SAMPLES.length-1))]; return {x:s[0], z:s[1], y:riverLevel(s[2])}; },
  cave: CAVE, spawn: SPAWN, door: DOOR_ANGLE,
  world: World, regions: REGIONS
});

// ---------- landscape lock ----------
(function orientation(){
  const rotEl = document.getElementById('rot');
  const isLandscape = ()=> window.innerWidth > window.innerHeight;
  function sync(){
    if(!rotEl) return;
    rotEl.style.display = isLandscape()? 'none':'flex';
    if(isLandscape()) resize();
  }
  async function goFull(){
    try{ const el=document.documentElement;
      if(!document.fullscreenElement && el.requestFullscreen) await el.requestFullscreen({navigationUI:'hide'});
    }catch(e){}
    try{ if(screen.orientation && screen.orientation.lock) await screen.orientation.lock('landscape'); }catch(e){}
    sync();
  }
  const btn = document.getElementById('rotBtn');
  if(btn) btn.addEventListener('pointerdown', e=>{ e.stopPropagation(); goFull(); });
  if(rotEl) rotEl.addEventListener('pointerdown', e=>{ if(e.target.id!=='rotBtn') goFull(); });
  window.addEventListener('resize', ()=>setTimeout(sync,60));
  window.addEventListener('orientationchange', ()=>setTimeout(sync,220));
  document.addEventListener('fullscreenchange', ()=>setTimeout(sync,220));
  sync();
  window.game = window.game || {};
  window.game.goFullscreen = goFull;
})();

// ---------- deterministic test hooks ----------
// Neither agent's browser runs this game at anything like real speed (the software renderer
// sits at about one frame per second), so every gameplay question was ending in "could not
// earn a number". These two step the simulation on a fixed timestep and dump the state, so a
// test can ask and answer without a frame, a click or a wait.
window.advanceTime = function(ms){
  const total = Math.max(0, Math.min(ms || 0, 300000)) / 1000;
  const step = 1/60;
  let t = 0, n = 0;
  while(t < total - 1e-9){
    const dt = Math.min(step, total - t);
    if(typeof _glbTickAnimators === 'function') _glbTickAnimators(dt);
    if(typeof water !== 'undefined' && water.mat && water.mat.uniforms.uTime) water.mat.uniforms.uTime.value += dt;
    updatePlayer(dt);
    updateWeapons(dt);
    if(typeof updateAnimals === 'function') updateAnimals(dt);
    if(typeof updateBeasts === 'function') updateBeasts(dt);
    if(typeof deathUpdate === 'function') deathUpdate(dt);
    if(typeof huntUpdate === 'function') huntUpdate(dt);
    if(typeof survivalUpdate === 'function') survivalUpdate(dt);
    World.update(player.x, player.z);
    if(typeof grassFieldStep === 'function') grassFieldStep(player.x, player.z);
    t += dt; n++;
  }
  return {steps:n, seconds:+total.toFixed(3)};
};
window.render_game_to_text = function(){
  const st = (typeof World !== 'undefined' && World.stats) ? World.stats() : {};
  const beasts = (typeof BEAST !== 'undefined' && BEAST.list) ? BEAST.list.map((a,i)=>({
    id:i, kind:a.kind, x:+a.x.toFixed(2), z:+a.z.toFixed(2), y:+(a.y||0).toFixed(2),
    hp:a.hp, alive:!!a.alive, state:a.state, moving:!!a.vx || !!a.vz
  })) : [];
  return JSON.stringify({
    player:{ x:+player.x.toFixed(2), y:+player.y.toFixed(2), z:+player.z.toFixed(2),
             yaw:+player.yaw.toFixed(2), pitch:+player.pitch.toFixed(2),
             hp:player.hp, dead:!!player.dead },
    weapon:{ mag:WPN.mag, magSize:WPN.magSize, reloadT:+(WPN.reloadT||0).toFixed(2),
             cool:+(WPN.cool||0).toFixed(2), aim:+WPN.aim.toFixed(2) },
    hunt:{ step:HUNT.step, counts:HUNT.counts.slice(),
           label:(HUNT.contracts[HUNT.step]||{}).label||null,
           need:(HUNT.contracts[HUNT.step]||{}).need||null },
    world:{ chunks:st.chunks, queued:st.queued, colliders:st.colliders, errors:st.errors },
    beasts:beasts,
    animals:(typeof ANI !== 'undefined' && ANI.list) ? ANI.list.length : null,
    tickError: window.__tickErr || null
  });
};


// Object.assign copies a getter's VALUE, so the `player` getter in the debug hook above was
// evaluated once at boot and game.player became a frozen snapshot of the spawn point: every
// read returned (10,110) however far the player walked. A real accessor after the merge.
Object.defineProperty(window.game, 'player', { configurable:true, get(){
  return {x:player.x, y:player.y, z:player.z, yaw:player.yaw, pitch:player.pitch};
} });

// The frame-time readout is a switch in the CREDITS panel, not a secret gesture.
// Five taps on CREDITS cannot work: the first tap opens the panel, and the panel is a
// full-screen overlay, so the other four land on the panel and never reach the button. Measured
// with a real finger: targets were creditBtn, then creditPanel, creditPanel, creditPanel. So the
// control lives inside the panel where the finger actually goes, it is discoverable, and it looks
// like a feature rather than a leak. #fps in the address bar still works for whoever wants it.
(function(){
  const tg = document.getElementById('perfToggle');
  if(!tg) return;
  const paint = ()=>{
    tg.textContent = perfOn ? 'ON' : 'OFF';
    tg.setAttribute('aria-pressed', perfOn ? 'true' : 'false');
  };
  tg.addEventListener('click', ()=>{ perfOn = !perfOn; perfShow(perfOn); paint(); });
  paint();
  window.__perfToggle = (on)=>{ perfOn = !!on; perfShow(perfOn); paint(); };
})();
