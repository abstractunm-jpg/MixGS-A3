import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const C = {
  coarse: 0xf4a261,
  fine: 0x73e5c1,
  point: 0xf7f3e9,
  grid: 0x407080,
  faint: 0x31515b,
  negative: 0xe58b8b,
};

const v3 = (values) => new THREE.Vector3(...values);

export class MixScene {
  constructor(mount, trace, onCornerSelect) {
    this.trace = trace;
    this.onCornerSelect = onCornerSelect;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1c22);
    this.scene.fog = new THREE.FogExp2(0x0b1c22, 0.016);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 1000);
    this.camera.position.set(9, 7, 10);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    mount.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 48;
    this.controls.target.set(0, 0, 0);
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 3.2);
    key.position.set(5, 10, 7);
    this.scene.add(key);
    const fill = new THREE.PointLight(C.fine, 80, 30);
    fill.position.set(-5, 2, -4);
    this.scene.add(fill);
    this.content = new THREE.Group();
    this.scene.add(this.content);
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.cornerMeshes = [];
    this.renderer.domElement.addEventListener('click', (event) => this.pickCorner(event));
    this.resizeObserver = new ResizeObserver(() => this.resize(mount));
    this.resizeObserver.observe(mount);
    this.resize(mount);
    this.animate();
  }

  resize(mount) {
    const width = Math.max(1, mount.clientWidth);
    const height = Math.max(1, mount.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  animate() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.frame = requestAnimationFrame(() => this.animate());
  }

  clear() {
    this.cornerMeshes = [];
    for (const child of [...this.content.children]) {
      this.content.remove(child);
      child.traverse((object) => {
        object.geometry?.dispose();
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        materials.filter(Boolean).forEach((material) => material.dispose());
      });
    }
  }

  resetView() {
    this.camera.position.set(9, 7, 10);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  line(start, end, color, opacity = 1) {
    const geometry = new THREE.BufferGeometry().setFromPoints([start, end]);
    const material = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
    const line = new THREE.Line(geometry, material);
    this.content.add(line);
    return line;
  }

  ball(position, radius, color, opacity = 1) {
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 22, 16),
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: .22,
        transparent: opacity < 1, opacity, roughness: .33 }),
    );
    mesh.position.copy(position);
    this.content.add(mesh);
    return mesh;
  }

  boxEdges(min, max, color = C.grid) {
    const corners = [];
    for (let z = 0; z < 2; z++) for (let y = 0; y < 2; y++) for (let x = 0; x < 2; x++) {
      corners.push(new THREE.Vector3(x ? max.x : min.x, y ? max.y : min.y, z ? max.z : min.z));
    }
    for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) {
      const b = a ^ (1 << d);
      if (a < b) this.line(corners[a], corners[b], color, .75);
    }
  }

  drawAxes(size = 4) {
    this.line(new THREE.Vector3(-size, 0, 0), new THREE.Vector3(size, 0, 0), 0x7b9cc8, .55);
    this.line(new THREE.Vector3(0, -size, 0), new THREE.Vector3(0, size, 0), 0xa6ca94, .55);
    this.line(new THREE.Vector3(0, 0, -size), new THREE.Vector3(0, 0, size), 0xda9d9d, .55);
  }

  drawGaussian(data, origin, color, opacity) {
    const visualScale = 22; // only visual; all calculations use the unscaled data.
    const ellipsoid = new THREE.Mesh(
      new THREE.SphereGeometry(1, 48, 32),
      new THREE.MeshPhysicalMaterial({ color, transparent: true, opacity,
        roughness: .3, metalness: .02, side: THREE.DoubleSide, depthWrite: false }),
    );
    ellipsoid.position.copy(origin);
    ellipsoid.scale.set(...data.scale.map((v) => v * visualScale));
    const [w, x, y, z] = data.quaternion_wxyz;
    ellipsoid.quaternion.set(x, y, z, w);
    this.content.add(ellipsoid);
    const wire = new THREE.Mesh(
      new THREE.SphereGeometry(1.012, 24, 16),
      new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: .16 }),
    );
    wire.position.copy(origin);
    wire.scale.copy(ellipsoid.scale);
    wire.quaternion.copy(ellipsoid.quaternion);
    this.content.add(wire);
    this.ball(origin, .075, color);
  }

  drawGS(showFine) {
    this.drawAxes(4.4);
    const coarse = this.trace.original_coarse_gaussian;
    this.drawGaussian(coarse, new THREE.Vector3(), C.coarse, showFine ? .20 : .42);
    if (showFine) {
      const fine = this.trace.fine_gaussian;
      const delta = fine.xyz.map((v, i) => (v - coarse.xyz[i]) * 22);
      const fineOrigin = v3(delta);
      this.drawGaussian(fine, fineOrigin, C.fine, .52);
      this.line(new THREE.Vector3(), fineOrigin, C.fine);
      const arrow = new THREE.ArrowHelper(fineOrigin.clone().normalize(), new THREE.Vector3(),
        fineOrigin.length(), C.fine, .21, .13);
      this.content.add(arrow);
    }
  }

  drawBound() {
    const min = new THREE.Vector3(-3, -3, -3);
    const max = new THREE.Vector3(3, 3, 3);
    this.boxEdges(min, max);
    this.drawAxes(3.4);
    const p = v3(this.trace.encoder.normalized_xyz.map((v) => 6*v - 3));
    this.ball(p, .13, C.point);
    for (let d = 0; d < 3; d++) {
      const projected = p.clone();
      projected.setComponent(d, -3);
      this.line(p, projected, C.fine, .52);
    }
  }

  drawHash(level, selectedCorner) {
    const data = this.trace.encoder.hash_levels[level];
    const low = new THREE.Vector3(-2.5, -2.5, -2.5);
    const high = new THREE.Vector3(2.5, 2.5, 2.5);
    this.boxEdges(low, high);
    const p = v3(data.fraction.map((v) => v * 5 - 2.5));
    this.ball(p, .14, C.point);
    data.corners.forEach((corner, index) => {
      const location = v3(corner.bits_xyz.map((v) => v ? 2.5 : -2.5));
      const isSelected = selectedCorner === index;
      const radius = .1 + .28 * Math.sqrt(corner.weight) + (isSelected ? .055 : 0);
      const color = isSelected ? C.fine : C.coarse;
      const mesh = this.ball(location, radius, color, isSelected ? 1 : .82);
      mesh.userData.cornerIndex = index;
      this.cornerMeshes.push(mesh);
      if (isSelected) this.line(p, location, C.fine);
    });
  }

  drawVector(values, signed = true) {
    this.drawAxes(5.2);
    const width = values.length === 64 ? .15 : .27;
    const gap = values.length === 64 ? .175 : .3;
    const first = -(values.length - 1) * gap / 2;
    values.forEach((value, i) => {
      const height = .035 + Math.abs(value) * (values.length === 64 ? 9 : 14);
      const color = value > 0 ? C.fine : value < 0 && signed ? C.negative : C.faint;
      const geometry = new THREE.BoxGeometry(width, height, width);
      const mesh = new THREE.Mesh(geometry,
        new THREE.MeshStandardMaterial({ color, transparent: value === 0, opacity: value === 0 ? .25 : 1 }));
      mesh.position.set(first + i*gap, (value < 0 ? -1 : 1) * height/2, 0);
      this.content.add(mesh);
    });
  }

  renderStep(step, selectedCorner = 0, resetView = true) {
    this.clear();
    if (step === 0 || step === 1) this.drawGS(false);
    else if (step === 2) this.drawBound();
    else if (step === 3 || step === 4) this.drawHash(step === 3 ? 0 : 31, selectedCorner);
    else if (step === 5) this.drawVector(this.trace.encoder.concatenated_hash_features);
    else if (step === 6) this.drawVector(this.trace.decoder.spatial_linear_32);
    else if (step === 7) this.drawVector(this.trace.decoder.condition_relu_32);
    else if (step === 8) this.drawVector(this.trace.decoder.gated_32);
    else this.drawGS(true);
    if (resetView) this.resetView();
  }

  pickCorner(event) {
    if (!this.cornerMeshes.length) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.cornerMeshes)[0];
    if (hit) this.onCornerSelect(hit.object.userData.cornerIndex);
  }
}
