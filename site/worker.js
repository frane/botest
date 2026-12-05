// Runs the detector off the main thread. Loads the WebAssembly engine, fetches the
// model files once (kept in the browser's Cache Storage), then scores texts on request.
import init, { Detector } from './pkg/botest_wasm.js';

const REV = 'fa23078faf29a13bf5fe88d9d66bc0c497a58980';
const BASE = `https://huggingface.co/fbandov/botest/resolve/${REV}/`;
const FILES = ['model.toml', 'config.json', 'head.json', 'calibration.json', 'tokenizer.json', 'model.safetensors'];
const CACHE = `botest-model-${REV}`;

let detector = null;
let loading = null;

async function fetchAll() {
  const cache = await caches.open(CACHE).catch(() => null);
  const out = {};
  const sizes = { 'tokenizer.json': 34363188, 'model.safetensors': 281300288 };
  const total = Object.values(sizes).reduce((a, b) => a + b, 0);
  let done = 0;
  for (const f of FILES) {
    const url = BASE + f;
    let res = cache && await cache.match(url);
    if (!res) {
      const net = await fetch(url);
      if (!net.ok) throw new Error(`Could not download ${f} (HTTP ${net.status}).`);
      const reader = net.body.getReader();
      const chunks = [];
      let got = 0;
      for (;;) {
        const { done: end, value } = await reader.read();
        if (end) break;
        chunks.push(value);
        got += value.length;
        if (sizes[f]) postMessage({ type: 'progress', loaded: done + got, total });
      }
      const blob = new Blob(chunks);
      if (cache) await cache.put(url, new Response(blob)).catch(() => {});
      res = new Response(blob);
    }
    out[f] = new Uint8Array(await res.arrayBuffer());
    if (sizes[f]) { done += sizes[f]; postMessage({ type: 'progress', loaded: done, total }); }
  }
  return out;
}

async function load() {
  if (detector) return;
  if (!loading) loading = (async () => {
    postMessage({ type: 'status', text: 'Loading the engine…' });
    await init();
    const f = await fetchAll();
    postMessage({ type: 'status', text: 'Starting the model…' });
    const t = new TextDecoder();
    detector = new Detector(t.decode(f['model.toml']), t.decode(f['config.json']), t.decode(f['head.json']),
      t.decode(f['calibration.json']), f['tokenizer.json'], f['model.safetensors']);
  })();
  try { await loading; } catch (e) { loading = null; throw e; }
}

onmessage = async (e) => {
  try {
    await load();
    postMessage({ type: 'status', text: 'Checking…' });
    const started = performance.now();
    const report = JSON.parse(detector.score(e.data.text));
    postMessage({ type: 'result', report, ms: Math.round(performance.now() - started) });
  } catch (err) {
    postMessage({ type: 'error', text: String(err && err.message || err) });
  }
};
