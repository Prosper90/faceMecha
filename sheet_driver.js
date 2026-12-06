import * as THREE from 'three';

const FOV = 30;
const D = 1.0;

function snap(v) {
  v = Math.max(0, Math.min(1, Number(v) || 0));
  return v < 0.02 ? 0 : v;
}

export class SheetDriver {
  constructor(cam, slotUrls, registration = {}, aspect = innerWidth / innerHeight) {
    this.cam = cam;
    this.aspect = aspect;
    this.group = new THREE.Group();
    this.group.scale.setScalar(1.6);
    cam.add(this.group);

    this.H = 2 * D * Math.tan((FOV * Math.PI / 180) / 2);
    this.W = this.H * this.aspect;
    this.geo = new THREE.PlaneGeometry(this.W, this.H);

    this.channels = {
      jaw:   { gain: 1.6, opacity: 0, forced: false, override: 0, enabled: !!slotUrls.jaw },
      blink: { gain: 1.4, opacity: 0, forced: false, override: 0, enabled: !!slotUrls.blink },
      smile: { gain: 0.9, opacity: 0, forced: false, override: 0, enabled: !!slotUrls.smile },
      brow:  { gain: 1.1, opacity: 0, forced: false, override: 0, enabled: !!slotUrls.brow },
    };
    this.headMotion = true;

    this.meshes = {};
    this.backdrop = this._mkBackdrop(slotUrls.neutral);
    this.base = this._mk('neutral', slotUrls.neutral, 1, 0, registration.neutral);
    this.meshes.jaw = this._mk('jaw', slotUrls.jaw, 0, 1, registration.jaw);
    this.meshes.blink = this._mk('blink', slotUrls.blink, 0, 2, registration.blink);
    this.meshes.smile = this._mk('smile', slotUrls.smile, 0, 3, registration.smile);
    this.meshes.brow = this._mk('brow', slotUrls.brow, 0, 4, registration.brow);
    this.vignette = this._mkVignette();
  }

  _mk(name, url, opacity, order, reg) {
    if (!url) return null;
    const tex = new THREE.TextureLoader().load(url);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({
      map: tex, transparent: true, opacity, depthWrite: false, toneMapped: false,
    });
    const mesh = new THREE.Mesh(this.geo, mat);
    mesh.position.z = -D - order * 0.001;
    mesh.userData.slot = name;
    mesh.userData.reg = reg || { dx: 0, dy: 0, scale: 1 };
    this._applyReg(mesh);
    this.group.add(mesh);
    return mesh;
  }

  _mkBackdrop(url) {
    if (!url) return null;
    const plane = new THREE.Mesh(this.geo, new THREE.MeshBasicMaterial({
      transparent: true, opacity: 1, depthWrite: false, toneMapped: false, color: 0x111111,
    }));
    plane.position.z = -D - 0.02;
    plane.visible = true;
    this.group.add(plane);

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      // If source has transparency (background removed), skip image backdrop to avoid showing original bg.
      const samp = document.createElement('canvas');
      samp.width = Math.min(img.width, 64);
      samp.height = Math.min(img.height, 64);
      const sctx = samp.getContext('2d');
      sctx.drawImage(img, 0, 0, samp.width, samp.height);
      const data = sctx.getImageData(0, 0, samp.width, samp.height).data;
      let transparent = 0;
      for (let i = 3; i < data.length; i += 4) { if (data[i] < 20) transparent++; }
      const hasAlpha = transparent > (data.length / 4) * 0.02;
      if (hasAlpha) {
        // transparent PNG: don't use source image as backdrop (avoids removed-bg bleed-through)
        plane.material.map = null;
        plane.material.color.set(0x111111);
        plane.material.opacity = 1;
        plane.material.needsUpdate = true;
        plane.userData.hasAlpha = true;
        return;
      }

      // blurred+darkened source
      const c = document.createElement('canvas');
      c.width = img.width;
      c.height = img.height;
      const ctx = c.getContext('2d');
      ctx.filter = 'blur(24px) brightness(0.45)';
      ctx.drawImage(img, 0, 0, c.width, c.height);
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      this._applyCover(tex, img.width, img.height);
      plane.material.map = tex;
      plane.material.color.set(0xffffff);
      plane.material.needsUpdate = true;
      plane.userData.imgW = img.width;
      plane.userData.imgH = img.height;
      plane.userData.hasAlpha = false;
    };
    img.src = url;
    return plane;
  }

  _applyCover(tex, imgW, imgH) {
    const planeAspect = this.W / this.H;
    const imgAspect = imgW / imgH;
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    if (imgAspect > planeAspect) {
      const repeatX = planeAspect / imgAspect;
      tex.repeat.set(repeatX, 1);
      tex.offset.set((1 - repeatX) / 2, 0);
    } else {
      const repeatY = imgAspect / planeAspect;
      tex.repeat.set(1, repeatY);
      tex.offset.set(0, (1 - repeatY) / 2);
    }
    tex.needsUpdate = true;
  }

  _mkVignette() {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 512;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(256, 256, 128, 256, 256, 360);
    g.addColorStop(0, 'rgba(0,0,0,0)');
    g.addColorStop(0.6, 'rgba(0,0,0,0)');
    g.addColorStop(1, 'rgba(0,0,0,0.55)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 512, 512);
    const tex = new THREE.CanvasTexture(c);
    const mat = new THREE.MeshBasicMaterial({
      map: tex, transparent: true, depthWrite: false, toneMapped: false, opacity: 1,
    });
    const mesh = new THREE.Mesh(this.geo, mat);
    mesh.position.z = -D + 0.001;
    this.group.add(mesh);
    return mesh;
  }

  _applyReg(mesh) {
    const reg = mesh.userData.reg || { dx: 0, dy: 0, scale: 1 };
    // registration dx,dy are in source image pixels relative to neutral; convert to plane world units.
    // We don't know image px size here; store normalized? Backend gives pixel dx,dy. We'll approximate by assuming
    // registration is normalized at ingest time? Easier: apply as fraction of plane using stored image size.
    // If reg.px is provided, use it; else treat dx,dy as pixels relative to 1024-ish and scale.
    const w = reg.imgW || 1024;
    const h = reg.imgH || 1024;
    const dxW = (reg.dx || 0) / w * this.W;
    const dyW = -(reg.dy || 0) / h * this.H;
    mesh.position.x = dxW;
    mesh.position.y = dyW;
    const s = reg.scale || 1;
    mesh.scale.set(s, s, 1);
  }

  setRegistration(slot, reg) {
    const mesh = slot === 'neutral' ? this.base : this.meshes[slot];
    if (!mesh) return;
    mesh.userData.reg = { ...(mesh.userData.reg || {}), ...(reg || {}) };
    this._applyReg(mesh);
  }

  setEnabled(channel, enabled) {
    const ch = this.channels[channel];
    if (!ch) return;
    ch.enabled = !!enabled;
    if (!ch.enabled && this.meshes[channel]) this.meshes[channel].material.opacity = 0;
  }

  setForce(channel, forced, value) {
    const ch = this.channels[channel];
    if (!ch) return;
    ch.forced = !!forced;
    if (value !== undefined) ch.override = Math.max(0, Math.min(1, Number(value) || 0));
  }

  setOverride(channel, value) {
    const ch = this.channels[channel];
    if (!ch) return;
    ch.override = Math.max(0, Math.min(1, Number(value) || 0));
  }

  setBackdropVisible(v) { if (this.backdrop) this.backdrop.visible = !!v; }
  setVignetteVisible(v) { if (this.vignette) this.vignette.visible = !!v; }
  setGroupOffset(x, y) { this.group.position.x = Number(x) || 0; this.group.position.y = Number(y) || 0; }
  setHeadMotion(v) { this.headMotion = !!v; if (!this.headMotion) this.group.quaternion.identity(); }

  _coeff(bs, name) {
    if (name === 'jaw') return Number(bs.jawOpen || 0);
    if (name === 'blink') return Math.max(Number(bs.eyeBlinkLeft || 0), Number(bs.eyeBlinkRight || 0));
    if (name === 'smile') return Number(bs.mouthSmileLeft || 0) + Number(bs.mouthSmileRight || 0);
    if (name === 'brow') return Number(bs.browOuterUpLeft || 0) + Number(bs.browOuterUpRight || 0);
    return 0;
  }

  update(bs, head) {
    bs = bs || {};
    for (const [name, ch] of Object.entries(this.channels)) {
      const mesh = this.meshes[name];
      if (!mesh || !ch.enabled) {
        if (mesh) mesh.material.opacity = 0;
        ch.opacity = 0;
        continue;
      }
      const coeff = ch.forced ? ch.override : this._coeff(bs, name);
      ch.opacity = snap(Math.min(1, coeff * ch.gain));
      mesh.material.opacity = ch.opacity;
    }
    if (this.headMotion && head && head.length === 16) {
      const m = new THREE.Matrix4().fromArray(head);
      const q = new THREE.Quaternion();
      const p = new THREE.Vector3();
      const s = new THREE.Vector3();
      m.decompose(p, q, s);
      this.group.quaternion.slerp(q, 0.12);
    } else {
      // keep stable (avoid shake for static sprite avatar)
      this.group.quaternion.slerp(new THREE.Quaternion(), 0.1);
    }
    return this.opacities();
  }

  opacities() {
    return {
      neutral: 1,
      jaw: this.channels.jaw.opacity,
      blink: this.channels.blink.opacity,
      smile: this.channels.smile.opacity,
      brow: this.channels.brow.opacity,
    };
  }

  resize(aspect) {
    if (!aspect) return;
    this.aspect = aspect;
    this.W = this.H * this.aspect;
    const geo = new THREE.PlaneGeometry(this.W, this.H);
    const old = this.geo;
    this.geo = geo;
    const all = [this.backdrop, this.base, ...Object.values(this.meshes), this.vignette];
    for (const mesh of all) {
      if (!mesh) continue;
      mesh.geometry = geo;
      if (mesh.userData.slot) this._applyReg(mesh);
    }
    if (this.backdrop?.material?.map && this.backdrop.userData.imgW) {
      this._applyCover(this.backdrop.material.map, this.backdrop.userData.imgW, this.backdrop.userData.imgH);
    }
    old.dispose();
  }

  dispose() {
    this.cam.remove(this.group);
    const all = [this.backdrop, this.base, ...Object.values(this.meshes), this.vignette];
    for (const mesh of all) {
      if (!mesh) continue;
      if (mesh.material.map) mesh.material.map.dispose();
      mesh.material.dispose();
    }
    this.geo.dispose();
  }
}
