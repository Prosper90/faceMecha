import * as THREE from 'three';

const FOV = 30, D = 1.0;
const smoothstep = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const bump = (x, c, w) => Math.max(0, 1 - Math.abs(x - c) / w);

export class PhotoWarp {
  constructor(cam, imageOrUrl, imgAspect, frameAspect = innerWidth / innerHeight) {
    this.cam = cam;
    this.imgAspect = imgAspect;
    this.frameAspect = frameAspect;

    this.group = new THREE.Group();
    this.group.scale.setScalar(1.08); // hides edges when tilt/warp nudges the plane
    cam.add(this.group);

    this.H = 2 * D * Math.tan((FOV * Math.PI / 180) / 2);
    this.W = this.H * this.frameAspect;
    const geo = new THREE.PlaneGeometry(this.W, this.H, 48, 27);
    this.base = Float32Array.from(geo.attributes.position.array);

    let tex;
    if (typeof imageOrUrl === 'string') {
      tex = new THREE.TextureLoader().load(imageOrUrl);
      if (imageOrUrl.startsWith('blob:')) {
        // TextureLoader uses its own Image; revoke only after it finishes.
        tex = new THREE.TextureLoader().load(
          imageOrUrl,
          () => URL.revokeObjectURL(imageOrUrl),
        );
      }
    } else {
      tex = new THREE.Texture(imageOrUrl);
      tex.needsUpdate = true;
    }
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    this._fitTexture(tex);

    this.mesh = new THREE.Mesh(
      geo,
      new THREE.MeshBasicMaterial({ map: tex, toneMapped: false }),
    );
    this.mesh.position.z = -D;
    this.group.add(this.mesh);
  }

  _fitTexture(tex) {
    // Cover-fit: fill the frame and crop the overflow, preserving image aspect.
    if (this.imgAspect > this.frameAspect) {
      const s = this.frameAspect / this.imgAspect;
      tex.repeat.set(s, 1);
      tex.offset.set((1 - s) / 2, 0);
    } else {
      const s = this.imgAspect / this.frameAspect;
      tex.repeat.set(1, s);
      tex.offset.set(0, (1 - s) / 2);
    }
    tex.needsUpdate = true;
  }

  resize(frameAspect) {
    if (!frameAspect || Math.abs(frameAspect - this.frameAspect) < 0.001) return;
    this.frameAspect = frameAspect;
    this.W = this.H * this.frameAspect;
    const geo = new THREE.PlaneGeometry(this.W, this.H, 48, 27);
    this.mesh.geometry.dispose();
    this.mesh.geometry = geo;
    this.base = Float32Array.from(geo.attributes.position.array);
    this._fitTexture(this.mesh.material.map);
  }

  update(bs) {
    const pos = this.mesh.geometry.attributes.position;
    const b = this.base, H = this.H, W = this.W;
    const jaw = bs.jawOpen || 0;
    const blL = bs.eyeBlinkLeft || 0;
    const blR = bs.eyeBlinkRight || 0;
    const brow = ((bs.browOuterUpLeft || 0) + (bs.browOuterUpRight || 0)) / 2;

    for (let i = 0; i < pos.count; i++) {
      const x = b[i * 3], y = b[i * 3 + 1];
      const u = x / W + 0.5, v = y / H + 0.5;
      let dy = 0;

      // jaw: lower half, centre-weighted
      dy -= jaw * H * 0.11 *
        smoothstep(0.55, 0.20, v) *
        smoothstep(0.34, 0.04, Math.abs(u - 0.5));

      // blink: squeeze the eye bands shut
      const eL = bump(u, 0.37, 0.09) * bump(v, 0.63, 0.05);
      const eR = bump(u, 0.63, 0.09) * bump(v, 0.63, 0.05);
      dy += (blL * eL + blR * eR) * H * 0.018 * (v > 0.63 ? 1 : -1);

      // brow raise
      dy += brow * H * 0.02 *
        (bump(u, 0.37, 0.10) + bump(u, 0.63, 0.10)) *
        bump(v, 0.74, 0.05);

      pos.setXY(i, x, y + dy);
    }
    pos.needsUpdate = true;
  }

  dispose() {
    this.cam.remove(this.group);
    this.mesh.geometry.dispose();
    if (this.mesh.material.map) this.mesh.material.map.dispose();
    this.mesh.material.dispose();
  }
}
