// The page side of the demo: sends the text to the worker and renders the result the
// same way the desktop app does (document and passages are judged separately).
const $ = (id) => document.getElementById(id);
const input = $('input'), marked = $('marked'), status = $('status'), bar = $('bar');
const SAMPLE = `Hi Daniel,

Thank you for sending over the revised quote for the garden fence. I've had a chance to review it carefully, and overall it looks great. Before we move forward, I just wanted to clarify a few points to ensure we're fully aligned.

First, could you confirm whether the price includes removal of the old fence posts? Second, would it be possible to use the same wood stain as the neighbour's fence, so that both sides look consistent? Finally, I'd appreciate a rough timeline for the installation, as we're hoping to have everything finished before the end of the month.

Thanks again for your help and flexibility. I look forward to hearing from you.

Best regards,
Anna`;

let worker = null;
function getWorker() {
  if (!worker) {
    worker = new Worker('worker.js', { type: 'module' });
    worker.onmessage = onMessage;
  }
  return worker;
}

function setBusy(b) { $('check').disabled = b; $('sample').disabled = b; }

function onMessage(e) {
  const m = e.data;
  if (m.type === 'status') { status.textContent = m.text; }
  else if (m.type === 'progress') {
    bar.classList.remove('hidden');
    bar.firstElementChild.style.width = (100 * m.loaded / m.total).toFixed(1) + '%';
    status.textContent = `Downloading the model: ${Math.round(m.loaded / 1e6)} of ${Math.round(m.total / 1e6)} MB`;
  } else if (m.type === 'result') {
    bar.classList.add('hidden'); setBusy(false); render(m.report, m.ms);
  } else if (m.type === 'error') {
    bar.classList.add('hidden'); setBusy(false);
    status.textContent = 'Something went wrong: ' + m.text;
  }
}

function verdict(report) {
  const d = report.doc;
  if (!d.assessable) return { headline: d.reason || 'This text cannot be assessed.', grade: '', like: '' };
  const g = d.grade, words = d.words || 0;
  if (g === 'ai') return { headline: 'Reads as AI-written', grade: 'ai', like: '' };
  if (g === 'polished') return { headline: 'Reads as AI-polished', grade: 'polished', like: '' };
  if (g === 'human') return { headline: 'Reads as human-written', grade: 'human', like: '' };
  if (words < 60) return { headline: 'Too short to judge', grade: '', like: 'Under 60 words there is too little text to call it human.' };
  return { headline: 'No verdict available', grade: '', like: '' };
}

function render(report, ms) {
  const v = verdict(report);
  $('result').classList.remove('hidden');
  $('headline').textContent = v.headline;
  $('like').textContent = v.like;
  $('rdot').style.background = v.grade === 'ai' ? 'var(--red)' : v.grade === 'polished' ? 'var(--orange)' : 'var(--muted)';
  status.textContent = `Checked in ${(ms / 1000).toFixed(1)} s, on this device.`;
  // Marks: byte offsets from the engine, mapped onto the text.
  const text = input.value, bytes = new TextEncoder().encode(text), dec = new TextDecoder();
  marked.textContent = '';
  let at = 0;
  for (const p of (report.passages || [])) {
    const g = p.grade;
    if (g !== 'ai' && g !== 'polished') continue;
    if (p.start > at) marked.append(dec.decode(bytes.slice(at, p.start)));
    const span = document.createElement('span');
    span.className = 'mark-' + g;
    span.textContent = dec.decode(bytes.slice(p.start, p.end));
    marked.append(span);
    at = p.end;
  }
  marked.append(dec.decode(bytes.slice(at)));
  input.classList.add('hidden'); marked.classList.remove('hidden'); $('edit').classList.remove('hidden');
}

$('check').onclick = () => {
  const text = input.value;
  if (text.trim().split(/\s+/).length < 30) { status.textContent = 'Paste 30 words or more.'; return; }
  setBusy(true);
  $('result').classList.add('hidden');
  status.textContent = 'Starting…';
  getWorker().postMessage({ text });
};
$('sample').onclick = () => { input.value = SAMPLE; showEditor(); };
$('edit').onclick = showEditor;
function showEditor() { marked.classList.add('hidden'); input.classList.remove('hidden'); $('edit').classList.add('hidden'); input.focus(); }
