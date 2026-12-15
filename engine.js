/**
 * engine.js
 * ---------
 * Client-side Uncertainty-Aware IDS inference engine.
 * Reproduces the exact Python pipeline (RobustScaler -> arcsinh -> folded PyTorch MLP
 * -> Temperature Scaling -> 32-D Mahalanobis OOD -> Hybrid Gate -> Top-3 Explainable Features).
 */
(function (global) {
  function sigmoid(x) {
    if (x > 50) return 1.0;
    if (x < -50) return 0.0;
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function scoreRow(rawVals, M) {
    const nFeat = M.features.length;
    const x = new Float64Array(nFeat);
    for (let i = 0; i < nFeat; i++) {
      let v = rawVals[i];
      if (!Number.isFinite(v)) v = 0.0;
      const sc = M.scale[i] === 0 ? 1.0 : M.scale[i];
      x[i] = Math.asinh((v - M.center[i]) / sc);
    }

    // Forward pass through folded Linear+BN+ReLU layers
    let h = x;
    for (let li = 0; li < M.layers.length; li++) {
      const L = M.layers[li];
      const out = new Float64Array(L.out);
      const W = L.W;
      const b = L.b;
      const inDim = L.in;
      for (let o = 0; o < L.out; o++) {
        let sum = b[o];
        const rowOff = o * inDim;
        for (let k = 0; k < inDim; k++) {
          sum += W[rowOff + k] * h[k];
        }
        out[o] = sum > 0 ? sum : 0;
      }
      h = out;
    }

    // Final linear head -> raw logit
    let logit = M.head.b;
    for (let k = 0; k < h.length; k++) logit += M.head.W[k] * h[k];

    const p = sigmoid(logit / M.temp);
    const pred = p >= 0.5 ? 1 : 0;
    const u_conf = 1.0 - Math.max(p, 1.0 - p);

    // 32-D class-conditional Mahalanobis distance
    const dim = h.length;
    const P = M.precision;
    let m0 = 0.0, m1 = 0.0;
    for (let i = 0; i < dim; i++) {
      const d0i = h[i] - M.mu0[i];
      const d1i = h[i] - M.mu1[i];
      const off = i * dim;
      let s0 = 0.0, s1 = 0.0;
      for (let j = 0; j < dim; j++) {
        const pij = P[off + j];
        s0 += pij * (h[j] - M.mu0[j]);
        s1 += pij * (h[j] - M.mu1[j]);
      }
      m0 += d0i * s0;
      m1 += d1i * s1;
    }
    const minM = Math.max(0.0, Math.min(m0, m1));
    const u_maha = Math.log1p(minM);
    const nearest = m1 < m0 ? 1 : 0;
    const u_hyb = 0.5 * ((u_conf - M.c_mean) / M.c_std) + 0.5 * ((u_maha - M.m_mean) / M.m_std);

    // Top-3 Explainable Anomaly Features (largest |z| vs nearest class)
    const muRef = M.explain.mu[nearest];
    const sdRef = M.explain.sd[nearest];
    const top = [];
    for (let i = 0; i < nFeat; i++) {
      const z = (x[i] - muRef[i]) / sdRef[i];
      const az = Math.abs(z);
      if (top.length < 3) {
        top.push([i, z, az]);
        top.sort((a, b) => b[2] - a[2]);
      } else if (az > top[2][2]) {
        top[2] = [i, z, az];
        top.sort((a, b) => b[2] - a[2]);
      }
    }

    return {
      logit,
      p,
      pred,
      u_conf,
      u_maha,
      u_hyb,
      nearest,
      exp: top.map((t) => [t[0], Math.round(t[1] * 100) / 100]),
    };
  }

  function parseCSV(text) {
    const lines = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n").filter((l) => l.trim().length > 0);
    if (lines.length < 2) throw new Error("CSV ต้องมีอย่างน้อย 1 แถวหัวตารางและ 1 แถวข้อมูล");
    const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(",");
      if (cols.length < headers.length) continue;
      rows.push(cols.map((c) => c.trim().replace(/^"|"$/g, "")));
    }
    return { headers, rows };
  }

  function scoreCSV(text, M, budgetKey) {
    const { headers, rows } = parseCSV(text);
    const colMap = new Map();
    headers.forEach((h, i) => colMap.set(h.toLowerCase(), i));

    const featIdx = [];
    const missing = [];
    for (const f of M.features) {
      const idx = colMap.get(f.toLowerCase());
      if (idx === undefined) missing.push(f);
      else featIdx.push(idx);
    }
    if (missing.length > 0) {
      throw new Error(`ขาดคอลัมน์ฟีเจอร์ ${missing.length} คอลัมน์ เช่น: ${missing.slice(0, 4).join(", ")}`);
    }

    const labelIdx = colMap.has("label") ? colMap.get("label") : (colMap.has("attack type") ? colMap.get("attack type") : -1);
    const scenIdx = colMap.has("scenario") ? colMap.get("scenario") : -1;
    const thr = M.thr[String(budgetKey)] !== undefined ? M.thr[String(budgetKey)] : M.thr["10"];

    const results = [];
    const rawBuf = new Float64Array(M.features.length);
    for (let r = 0; r < rows.length; r++) {
      const cols = rows[r];
      for (let j = 0; j < featIdx.length; j++) {
        rawBuf[j] = parseFloat(cols[featIdx[j]]);
      }
      const res = scoreRow(rawBuf, M);
      const isAbstain = res.u_hyb >= thr;
      const decision = isAbstain ? "ABSTAIN" : (res.pred === 1 ? "ATTACK" : "BENIGN");
      results.push({
        idx: r + 1,
        label: labelIdx >= 0 ? cols[labelIdx] : "—",
        scenario: scenIdx >= 0 ? cols[scenIdx] : "Uploaded",
        p: res.p,
        pred: res.pred,
        u_maha: res.u_maha,
        u_hyb: res.u_hyb,
        isAbstain,
        decision,
        exp: res.exp,
      });
    }
    return { results, thr };
  }

  global.IDSEngine = { scoreRow, parseCSV, scoreCSV };
})(typeof window !== "undefined" ? window : globalThis);
