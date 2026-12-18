/* Zero-dependency offline-capable GLB parser & minimalist desktop 3D viewport for RED AI CORE */
class RedAIViewport {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.yaw = 0.72;
    this.pitch = 0.42;
    this.zoom = 1.65;
    this.wireframe = false;
    this.positions = null;
    this.indices = null;
    this.center = [0, 0, 0];
    this.radius = 1;
    this._dragging = false;
    this._last = [0, 0];
    this._bindEvents();
    this.render();
  }

  _bindEvents() {
    this.canvas.addEventListener("mousedown", (e) => {
      this._dragging = true;
      this._last = [e.clientX, e.clientY];
    });
    window.addEventListener("mouseup", () => { this._dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._last[0];
      const dy = e.clientY - this._last[1];
      this._last = [e.clientX, e.clientY];
      this.yaw += dx * 0.01;
      this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.01));
      this.render();
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.zoom = Math.max(0.4, Math.min(6.0, this.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      this.render();
    }, { passive: false });
  }

  resetView() {
    this.yaw = 0.72;
    this.pitch = 0.42;
    this.zoom = 1.65;
    this.render();
  }

  async loadGLB(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const buf = await resp.arrayBuffer();
    const parsed = this._parseGLB(buf);
    this.positions = parsed.positions;
    this.indices = parsed.indices;
    this._fitBounds();
    this.render();
    return { vertices: this.positions.length / 3, triangles: this.indices.length / 3 };
  }

  _parseGLB(arrayBuffer) {
    const view = new DataView(arrayBuffer);
    if (view.getUint32(0, true) !== 0x46546c67) throw new Error("Not a valid GLB file");
    let offset = 12;
    let jsonChunk = null;
    let binChunk = null;
    while (offset < view.byteLength) {
      const len = view.getUint32(offset, true);
      const type = view.getUint32(offset + 4, true);
      const slice = arrayBuffer.slice(offset + 8, offset + 8 + len);
      if (type === 0x4e4f534a) jsonChunk = JSON.parse(new TextDecoder().decode(slice));
      else if (type === 0x004e4942) binChunk = slice;
      offset += 8 + len;
    }
    const prim = jsonChunk.meshes[0].primitives[0];
    const readAccessor = (accIdx) => {
      const acc = jsonChunk.accessors[accIdx];
      const bv = jsonChunk.bufferViews[acc.bufferView];
      const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[acc.type] || 1;
      const count = acc.count * comps;
      if (acc.componentType === 5126) return new Float32Array(binChunk, byteOffset, count);
      if (acc.componentType === 5125) return new Uint32Array(binChunk, byteOffset, count);
      if (acc.componentType === 5123) return new Uint16Array(binChunk, byteOffset, count);
      return new Uint8Array(binChunk, byteOffset, count);
    };
    const positions = readAccessor(prim.attributes.POSITION);
    let indices;
    if (prim.indices !== undefined) {
      indices = readAccessor(prim.indices);
    } else {
      indices = new Uint32Array(positions.length / 3);
      for (let i = 0; i < indices.length; i++) indices[i] = i;
    }
    return { positions, indices };
  }

  _fitBounds() {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < this.positions.length; i += 3) {
      const x = this.positions[i], y = this.positions[i + 1], z = this.positions[i + 2];
      if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
    }
    this.center = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
    const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
    this.radius = Math.max(0.001, Math.hypot(dx, dy, dz) * 0.5);
  }

  _drawPerspectiveFloor(ctx, w, h) {
    const horizonY = h * 0.48;
    const grad = ctx.createLinearGradient(0, horizonY, 0, h);
    grad.addColorStop(0, "rgba(15, 17, 23, 0)");
    grad.addColorStop(1, "rgba(255, 255, 255, 0.025)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, horizonY, w, h - horizonY);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.055)";
    ctx.lineWidth = 1;
    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(w * 0.5 + i * (w * 0.028), horizonY);
      ctx.lineTo(w * 0.5 + i * (w * 0.14), h);
      ctx.stroke();
    }
    for (let r = 1; r <= 7; r++) {
      const t = Math.pow(r / 7, 1.75);
      const y = horizonY + t * (h - horizonY);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
  }

  render() {
    const w = this.canvas.clientWidth || 640;
    const h = this.canvas.clientHeight || 390;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const ctx = this.ctx;
    ctx.fillStyle = "#0d0f14";
    ctx.fillRect(0, 0, w, h);
    this._drawPerspectiveFloor(ctx, w, h);

    if (!this.positions || !this.indices) {
      return;
    }

    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const scale = (Math.min(w, h) * 0.36 * this.zoom) / this.radius;
    const vCount = this.positions.length / 3;
    const proj = new Float32Array(vCount * 3);

    for (let i = 0; i < vCount; i++) {
      const x0 = this.positions[i * 3] - this.center[0];
      const y0 = this.positions[i * 3 + 1] - this.center[1];
      const z0 = this.positions[i * 3 + 2] - this.center[2];
      const rx = x0 * cy - z0 * sy;
      const rz = x0 * sy + z0 * cy;
      const ry = y0 * cp - rz * sp;
      const dz = y0 * sp + rz * cp;
      proj[i * 3] = w * 0.5 + rx * scale;
      proj[i * 3 + 1] = h * 0.5 - ry * scale;
      proj[i * 3 + 2] = dz;
    }

    const triList = [];
    const step = this.indices.length > 90000 ? 3 : 1;
    for (let i = 0; i < this.indices.length; i += 3 * step) {
      const a = this.indices[i], b = this.indices[i + 1], c = this.indices[i + 2];
      const depth = (proj[a * 3 + 2] + proj[b * 3 + 2] + proj[c * 3 + 2]) / 3;
      triList.push([depth, a, b, c]);
    }
    triList.sort((u, v) => u[0] - v[0]);

    for (let k = 0; k < triList.length; k++) {
      const [, a, b, c] = triList[k];
      const ax = proj[a * 3], ay = proj[a * 3 + 1];
      const bx = proj[b * 3], by = proj[b * 3 + 1];
      const cx = proj[c * 3], cyy = proj[c * 3 + 1];
      const cross = (bx - ax) * (cyy - ay) - (by - ay) * (cx - ax);
      if (!this.wireframe && cross >= 0) continue;

      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.lineTo(cx, cyy);
      ctx.closePath();

      if (this.wireframe) {
        ctx.strokeStyle = "rgba(229, 231, 235, 0.55)";
        ctx.stroke();
      } else {
        const shade = Math.max(0.24, Math.min(1.0, 0.44 + (-cross / (scale * scale * this.radius * 0.4))));
        const base = Math.round(58 + 166 * shade);
        ctx.fillStyle = `rgb(${base},${base},${Math.min(255, base + 5)})`;
        ctx.fill();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.045)";
        ctx.stroke();
      }
    }
  }
}
window.RedAIViewport = RedAIViewport;
