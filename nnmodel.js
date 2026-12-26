// The success-curve model in the browser: encodes a Playground setting exactly as the training code does (for runs trained
// up to 20,000 epochs), runs the 5x512 SiLU net (float16 weights), and turns
// its outputs into P(E <= e) for any e from 0.0001 to 1, the accuracy a given share of runs reaches, and the shares of
// failed, underfit and overfit runs.
(function (root) {
  const DATASETS = ['circle', 'xor', 'gauss', 'spiral'];
  const FEATS = ['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2'];
  const ACTS = ['relu', 'tanh', 'sigmoid', 'linear'];
  // best possible error at noise 0, 5, ..., 50
  const BEST = {
    circle: [0, 0.0126, 0.02603, 0.04032, 0.0564, 0.07675, 0.10136, 0.12937, 0.16115, 0.19581, 0.23083],
    xor: [0, 0, 0.00796, 0.02659, 0.0478, 0.06958, 0.09138, 0.11292, 0.13404, 0.15472, 0.17485],
    gauss: [3e-05, 0.00108, 0.00491, 0.01155, 0.02009, 0.02967, 0.03971, 0.0498, 0.05974, 0.06937, 0.07865],
    spiral: [0, 0.00252, 0.00492, 0.00737, 0.00979, 0.0122, 0.0148, 0.01719, 0.02003, 0.02366, 0.02779]
  };

  function half(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    if (e === 0) return s * 2 ** -14 * (m / 1024);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * 2 ** (e - 15) * (1 + m / 1024);
  }
  function unpack(b64) {
    const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    const h = new Uint16Array(u.buffer);
    const f = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) f[i] = half(h[i]);
    return f;
  }

  function encode(s) {
    const h = s.hidden, nf = s.features.length, sizes = [nf, ...h, 1];
    let params = 0;
    for (let i = 0; i < sizes.length - 1; i++) params += (sizes[i] + 1) * sizes[i + 1];
    const ntr = Math.floor(500 * s.share / 100);
    const sum = h.reduce((a, b) => a + b, 0);
    return [
      ...DATASETS.map(d => +(d === s.dataset)), ...FEATS.map(f => +s.features.includes(f)), nf, h.length,
      ...[0, 1, 2, 3, 4, 5].map(k => (k < h.length ? h[k] : 0)),
      h.length ? Math.min(...h) : 0, h.length ? Math.max(...h) : 0, sum, params,
      ...ACTS.map(a => +(a === s.act)),
      Math.log10(s.lr), +(s.reg === 'L1'), +(s.reg === 'L2'), s.reg !== 'none' ? Math.log10(s.reg_rate) : -4,
      s.batch, Math.log10(s.batch), s.share, s.noise, Math.log10(s.lr * ntr / s.batch * 20000)
    ];
  }

  function Model(json) {
    const L = json.layers.map(l => ({ rows: l.rows, cols: l.cols, W: unpack(l.W), b: Float32Array.from(l.b) }));
    const mu = json.mu, sd = json.sd, E = json.edges, K = E.length - 1;

    function forward(x) {
      let a = Float32Array.from(x, (v, i) => (v - mu[i]) / sd[i]);
      for (let li = 0; li < L.length; li++) {
        const { rows, cols, W, b } = L[li], out = new Float32Array(rows);
        for (let r = 0; r < rows; r++) {
          let t = b[r];
          const o = r * cols;
          for (let c = 0; c < cols; c++) t += W[o + c] * a[c];
          out[r] = li < L.length - 1 ? t / (1 + Math.exp(-t)) : t;
        }
        a = out;
      }
      return a;
    }
    function softmax(z, lo, hi) {
      let m = -Infinity;
      for (let i = lo; i < hi; i++) m = Math.max(m, z[i]);
      const p = [];
      let s = 0;
      for (let i = lo; i < hi; i++) { const v = Math.exp(z[i] - m); p.push(v); s += v; }
      return p.map(v => v / s);
    }
    // one setting -> {cdf(e), best, accuracy(q), labels: {failed, underfit, overfit, good}}
    function predict(setting) {
      const z = forward(encode(setting));
      const mass = softmax(z, 0, K + 1), lab = softmax(z, K + 1, K + 5);
      const cdf = e => {
        const u = Math.log10(Math.min(Math.max(e, 1e-4), 1));
        let p = mass[0];
        for (let k = 0; k < K; k++) p += mass[k + 1] * Math.min(Math.max((u - E[k]) / (E[k + 1] - E[k]), 0), 1);
        return p;
      };
      // the accuracy on new points that all but a share q of runs reach; at worst a net guesses, so never below 0.5
      const best = 1 - BEST[setting.dataset][setting.noise / 5];
      const accuracy = q => {
        let p = mass[0], e = p >= 1 - q ? 0 : 1;
        for (let k = 0; k < K && p < 1 - q; k++) {
          const m = mass[k + 1];
          if (p + m >= 1 - q) e = 10 ** (E[k] + (1 - q - p) / m * (E[k + 1] - E[k]));
          p += m;
        }
        return best - Math.min(e, best - 0.5);
      };
      const labels = { failed: lab[0], underfit: lab[1], overfit: lab[2] };
      labels.good = Math.max(0, 1 - labels.failed - labels.underfit - labels.overfit);
      return { cdf, best, accuracy, labels };
    }
    return { predict, meta: json.meta };
  }

  const api = { Model, encode, DATASETS, FEATS, ACTS };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.NNModel = api;
})(this);
