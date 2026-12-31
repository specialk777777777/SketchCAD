// The 3D view: the desktop preview's polished-metal shader on three.js, with touch controls.
import * as THREE from "./engine/three/three.module.js";
import { OrbitControls } from "./engine/three/OrbitControls.js";

const VERT = `
attribute float thin;
varying vec3 vN; varying float vThin;
void main() { vN = normalize(normalMatrix * normal); vThin = thin;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

// Same maths as _metal_shader() in sketchcad/app.py
const FRAG = `
uniform vec3 up, key, rim, colour;
uniform float keyS, gloss, rimS, envS, amb, expo, mode, stripes;
varying vec3 vN; varying float vThin;
void main() {
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;
  vec3 r = reflect(vec3(0.0, 0.0, -1.0), n), c;
  float dif = max(dot(n, key), 0.0);
  if (mode > 1.5) {
    float sp = pow(max(dot(r, key), 0.0), 12.0);
    c = vec3(0.78, 0.76, 0.72) * (amb + 0.75 * keyS * dif + 0.45 * envS * (0.5 + 0.5 * dot(n, up))) + vec3(0.08 * keyS * sp);
  } else if (mode > 0.5) {
    float a = acos(clamp(dot(r, up), -1.0, 1.0)) / 3.14159265 * stripes;
    c = mix(vec3(0.06), vec3(0.96), smoothstep(0.42, 0.58, abs(fract(a) - 0.5) * 2.0)) * (0.75 + 0.25 * dif);
  } else {
    float sky = 0.5 + 0.5 * dot(r, up);
    c = colour * (amb + 0.5 * keyS * dif + envS * sky * sky)
      + vec3(1.0, 0.95, 0.85) * (keyS * pow(max(dot(r, key), 0.0), gloss) + rimS * pow(max(dot(r, rim), 0.0), max(2.0, gloss * 0.4)));
  }
  c = min(c * expo, vec3(1.0));
  if (vThin > 0.5) c = mix(vec3(0.95, 0.1, 0.06) * (0.35 + 0.9 * dot(c, vec3(0.3, 0.5, 0.2))), c, 0.15);
  gl_FragColor = vec4(c, 1.0);
}`;

const GEM_VERT = `
attribute vec3 tint;
varying vec3 vN, vC;
void main() { vN = normalize(normalMatrix * normal); vC = tint;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const GEM_FRAG = `
uniform vec3 up, key;
uniform float keyS, gloss, expo;
varying vec3 vN, vC;
void main() {
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;
  vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
  float f = pow(1.0 - abs(n.z), 3.0), s = 0.5 + 0.5 * sin(r.x * 9.0 + r.y * 11.0 + n.z * 7.0);
  vec3 c = vC * (0.25 + 0.6 * s * s + 0.4 * (0.5 + 0.5 * dot(r, up))) + vec3(keyS * pow(max(dot(r, key), 0.0), gloss) + 0.5 * f);
  gl_FragColor = vec4(min(c * expo, vec3(1.0)), 1.0);
}`;

const MODES = ["metal", "zebra", "clay"];
const VIEWS = { front: [0, -1, 0], side: [1, 0, 0], top: [0, -0.0001, 1], "3/4": [0.8, -1, 0.65] };

export class Viewer {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    host.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1000);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.draw());
    this.uniforms = {};
    for (const k of ["up", "key", "rim", "colour"]) this.uniforms[k] = { value: new THREE.Vector3() };
    for (const k of ["keyS", "gloss", "rimS", "envS", "amb", "expo", "mode", "stripes"]) this.uniforms[k] = { value: 0 };
    this.material = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide });
    this.gemMaterial = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: GEM_VERT, fragmentShader: GEM_FRAG, side: THREE.DoubleSide });
    this.guides = new THREE.Group();
    this.scene.add(this.guides);
    new ResizeObserver(() => this.resize()).observe(host);
  }

  setLook(light, metals, backgrounds) {
    const dir = (az, el) => {
      const a = (az * Math.PI) / 180, e = (el * Math.PI) / 180;
      return new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e));
    };
    const u = this.uniforms;
    u.up.value.set(0, 1, 0);
    u.key.value.copy(dir(light.key_az, light.key_el));
    u.rim.value.copy(dir(light.key_az + 180, Math.max(-10, light.key_el * 0.4)));
    u.colour.value.set(...metals[light.metal]);
    Object.entries({ keyS: "key", gloss: "gloss", rimS: "rim", envS: "env", amb: "ambient", expo: "exposure", stripes: "stripes" })
      .forEach(([k, f]) => (u[k].value = light[f]));
    u.mode.value = MODES.indexOf(light.mode);
    this.scene.background = new THREE.Color(backgrounds[light.background]);
    this.draw();
  }

  show(positions, normals, gems) {
    const first = !this.mesh;
    this.clear();
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
    g.setAttribute("thin", new THREE.BufferAttribute(new Float32Array(positions.length / 3), 1));
    g.computeBoundingBox();
    g.computeBoundingSphere();
    this.mesh = new THREE.Mesh(g, this.material);
    this.scene.add(this.mesh);
    if (gems) {
      const s = new THREE.BufferGeometry();
      ["position", "normal", "tint"].forEach((k, i) => s.setAttribute(k, new THREE.BufferAttribute(gems[i], 3)));
      this.gems = new THREE.Mesh(s, this.gemMaterial);
      this.scene.add(this.gems);
    }
    const r = g.boundingSphere.radius, z = g.boundingBox.min.z;
    const step = 10 ** Math.floor(Math.log10(Math.max(r, 1e-3)));
    const n = Math.ceil((r * 1.6) / step) * 2;
    const grid = new THREE.GridHelper(n * step, n, 0x3a5a5c, 0x1d4144);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = z;
    this.guides.clear();
    this.guides.add(grid, new THREE.AxesHelper(r * 0.4));
    // a model of quite another size gets a fresh view; small changes keep the camera where it is
    const grew = this.radius ? r / this.radius : 0;
    this.radius = r;
    if (first || grew < 0.8 || grew > 1.25) this.look("3/4"); else this.draw();
  }

  clear() {
    if (this.gems) { this.scene.remove(this.gems); this.gems.geometry.dispose(); this.gems = null; }
    if (!this.mesh) return;
    this.scene.remove(this.mesh);
    this.mesh.geometry.dispose();
    this.mesh = null;
  }

  markThin(mask) {
    if (!this.mesh) return;
    const a = this.mesh.geometry.attributes.thin;
    mask ? a.array.set(mask) : a.array.fill(0);
    a.needsUpdate = true;
    this.draw();
  }

  look(name) {
    if (!this.mesh) return;
    const s = this.mesh.geometry.boundingSphere;
    const fov = Math.min(this.camera.fov, this.camera.fov * this.camera.aspect);
    const d = (s.radius * 1.15) / Math.sin((fov * Math.PI) / 360);
    this.controls.target.copy(s.center);
    this.camera.position.copy(new THREE.Vector3(...VIEWS[name]).normalize().multiplyScalar(d).add(s.center));
    this.camera.near = d / 100;
    this.camera.far = d * 20;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.draw();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  draw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = 0;
      this.renderer.render(this.scene, this.camera);
    });
  }

  image() {
    return new Promise((res) => this.renderer.domElement.toBlob(res, "image/png"));
  }
}
