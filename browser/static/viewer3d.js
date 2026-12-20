/* Zero-dependency offline-capable GLB parser with baseColorTexture sampling for RED AI CORE */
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
    this.uvs = null;
    this.texPixels = null;
    this.texW = 0;
    this.texH = 0;
    this.baseColor = [208, 210, 216];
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
    const parsed = await this._parseGLB(buf);
    this.positions = parsed.positions;
    this.indices = parsed.indices;
    this.uvs = parsed.uvs;
    this.texPixels = parsed.texPixels;
    this.texW = parsed.texW;
    this.texH = parsed.texH;
    this.baseColor = parsed.baseColor;
    this._fitBounds();
    this.render();
    return { vertices: this.positions.length / 3, triangles: this.indices.length / 3 };
  }

  async _decodeTextureImage(jsonChunk, binChunk, prim) {
    let baseColor = [208, 210, 216];
    let texPixels = null;
    let texW = 0;
    let texH = 0;
    try {
      const matIdx = prim.material !== undefined ? prim.material : 0;
      const mat = jsonChunk.materials && jsonChunk.materials[matIdx];
      const pbr = mat && mat.pbrMetallicRoughness;
      if (pbr && Array.isArray(pbr.baseColorFactor)) {
        baseColor = [
          Math.round(pbr.baseColorFactor[0] * 255),
          Math.round(pbr.baseColorFactor[1] * 255),
          Math.round(pbr.baseColorFactor[2] * 255),
        ];
      }
      const texRef = pbr && pbr.baseColorTexture;
      if (!texRef || !jsonChunk.textures || !jsonChunk.images) return { baseColor, texPixels, texW, texH };
      const texObj = jsonChunk.textures[texRef.index];
      const imgObj = texObj && jsonChunk.images[texObj.source];
      if (!imgObj) return { baseColor, texPixels, texW, texH };

      let blobUrl = null;
      let imgSrc = null;
      if (imgObj.uri && imgObj.uri.startsWith("data:")) {
        imgSrc = imgObj.uri;
      } else if (imgObj.bufferView !== undefined && binChunk) {
        const bv = jsonChunk.bufferViews[imgObj.bufferView];
        const byteOffset = bv.byteOffset || 0;
        const slice = binChunk.slice(byteOffset, byteOffset + bv.byteLength);
        const blob = new Blob([slice], { type: imgObj.mimeType || "image/png" });
        blobUrl = URL.createObjectURL(blob);
        imgSrc = blobUrl;
      }
      if (!imgSrc) return { baseColor, texPixels, texW, texH };

      const img = new Image();
      img.src = imgSrc;
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
      });
      // Downsample large 1024+ textures to 256x256 in memory for ultra-fast interactive triangle lookup
      const w = Math.min(256, img.naturalWidth || 256);
      const h = Math.min(256, img.naturalHeight || 256);
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const octx = off.getContext("2d");
      octx.drawImage(img, 0, 0, w, h);
      texPixels = octx.getImageData(0, 0, w, h).data;
      texW = w;
      texH = h;
      if (blobUrl) URL.revokeObjectURL(blobUrl);
    } catch (_err) {
      // Fallback safely to solid shaded baseColor
    }
    return { baseColor, texPixels, texW, texH };
  }

  _mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  _nodeMatrix(node) {
    if (node.matrix && node.matrix.length === 16) return new Float32Array(node.matrix);
    const t = node.translation || [0, 0, 0];
    const q = node.rotation || [0, 0, 0, 1];
    const s = node.scale || [1, 1, 1];
    const [x, y, z, w] = q;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    return new Float32Array([
      (1 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0,
      (xy - wz) * s[1], (1 - (xx + zz)) * s[1], (yz + wx) * s[1], 0,
      (xz + wy) * s[2], (yz - wx) * s[2], (1 - (xx + yy)) * s[2], 0,
      t[0], t[1], t[2], 1,
    ]);
  }

  async _parseGLB(arrayBuffer) {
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

    const ident = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const meshInstances = [];
    const visitNode = (nodeIdx, parentM) => {
      const node = jsonChunk.nodes && jsonChunk.nodes[nodeIdx];
      if (!node) return;
      const worldM = this._mat4Mul(parentM, this._nodeMatrix(node));
      if (node.mesh !== undefined && jsonChunk.meshes && jsonChunk.meshes[node.mesh]) {
        meshInstances.push({ mesh: jsonChunk.meshes[node.mesh], matrix: worldM });
      }
      if (Array.isArray(node.children)) {
        for (const ch of node.children) visitNode(ch, worldM);
      }
    };
    const sceneIdx = jsonChunk.scene !== undefined ? jsonChunk.scene : 0;
    const rootNodes = jsonChunk.scenes && jsonChunk.scenes[sceneIdx] && jsonChunk.scenes[sceneIdx].nodes;
    if (Array.isArray(rootNodes) && rootNodes.length) {
      for (const rn of rootNodes) visitNode(rn, ident);
    } else if (jsonChunk.meshes) {
      for (const m of jsonChunk.meshes) meshInstances.push({ mesh: m, matrix: ident });
    }

    const posList = [];
    const idxList = [];
    const uvList = [];
    let decodedTex = { baseColor: [208, 210, 216], texPixels: null, texW: 0, texH: 0 };
    let vOffset = 0;

    for (const inst of meshInstances) {
      const m = inst.matrix;
      for (const prim of inst.mesh.primitives || []) {
        if (!prim.attributes || prim.attributes.POSITION === undefined) continue;
        if (!decodedTex.texPixels) {
          decodedTex = await this._decodeTextureImage(jsonChunk, binChunk, prim);
        }
        const rawPos = readAccessor(prim.attributes.POSITION);
        const rawUvs = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(prim.attributes.TEXCOORD_0) : null;
        const nVerts = rawPos.length / 3;
        for (let i = 0; i < nVerts; i++) {
          const x = rawPos[i * 3], y = rawPos[i * 3 + 1], z = rawPos[i * 3 + 2];
          posList.push(
            m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14]
          );
          if (rawUvs) {
            uvList.push(rawUvs[i * 2], rawUvs[i * 2 + 1]);
          } else {
            uvList.push(0, 0);
          }
        }
        if (prim.indices !== undefined) {
          const rawIdx = readAccessor(prim.indices);
          for (let j = 0; j < rawIdx.length; j++) idxList.push(rawIdx[j] + vOffset);
        } else {
          for (let j = 0; j < nVerts; j++) idxList.push(vOffset + j);
        }
        vOffset += nVerts;
      }
    }

    const positions = new Float32Array(posList);
    const indices = new Uint32Array(idxList);
    const uvs = uvList.length ? new Float32Array(uvList) : null;
    return { positions, indices, uvs, ...decodedTex };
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
    const triCount = this.indices.length / 3;
    const step = triCount > 36000 ? Math.ceil(triCount / 36000) : 1;
    for (let i = 0; i < this.indices.length; i += 3 * step) {
      const a = this.indices[i], b = this.indices[i + 1], c = this.indices[i + 2];
      const depth = (proj[a * 3 + 2] + proj[b * 3 + 2] + proj[c * 3 + 2]) / 3;
      triList.push([depth, a, b, c]);
    }
    triList.sort((u, v) => u[0] - v[0]);

    const hasTex = Boolean(this.texPixels && this.uvs && this.texW > 0 && this.texH > 0);
    const br = this.baseColor[0], bg = this.baseColor[1], bb = this.baseColor[2];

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
        const shade = Math.max(0.35, Math.min(1.06, 0.48 + (-cross / (scale * scale * this.radius * 0.42))));
        let cr = br, cg = bg, cb = bb;
        if (hasTex) {
          const u = (this.uvs[a * 2] + this.uvs[b * 2] + this.uvs[c * 2]) / 3;
          const v = (this.uvs[a * 2 + 1] + this.uvs[b * 2 + 1] + this.uvs[c * 2 + 1]) / 3;
          const uu = ((u % 1) + 1) % 1;
          const vv = ((v % 1) + 1) % 1;
          const tx = Math.min(this.texW - 1, Math.floor(uu * this.texW));
          const ty = Math.min(this.texH - 1, Math.floor(vv * this.texH));
          const pidx = (ty * this.texW + tx) * 4;
          cr = this.texPixels[pidx];
          cg = this.texPixels[pidx + 1];
          cb = this.texPixels[pidx + 2];
        }
        const r = Math.min(255, Math.round(cr * shade));
        const g = Math.min(255, Math.round(cg * shade));
        const bl = Math.min(255, Math.round(cb * shade));
        ctx.fillStyle = `rgb(${r},${g},${bl})`;
        ctx.fill();
        ctx.strokeStyle = hasTex ? `rgb(${r},${g},${bl})` : "rgba(255, 255, 255, 0.04)";
        ctx.stroke();
      }
    }
  }
}
window.RedAIViewport = RedAIViewport;
