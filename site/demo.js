// The page side of the demo: sends the text to the worker and renders the result the
// same way the desktop app does (one likelihood decides headline and colour).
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
  const p = d.ai_likelihood;
  const words = d.words || 0;
  let headline, grade;
  if (p == null) { headline = 'No verdict available'; grade = ''; }
  else if (p >= 0.9) { headline = 'Very likely AI-written'; grade = 'ai'; }
  else if (p >= 0.7) { headline = 'Likely AI-written'; grade = 'ai'; }
  else if (p >= 0.5) { headline = 'Possibly AI-written'; grade = 'polished'; }
  else if (words < 60) { headline = 'Too short to judge'; grade = ''; }
  else if (p >= 0.3) { headline = 'No clear AI signal'; grade = 'human'; }
  else { headline = 'Reads as human-written'; grade = 'human'; }
  let like = p == null ? '' : `AI likelihood ${Math.round(p * 100)}%`;
  const ps = report.passages || [];
  const all = ps.reduce((a, x) => a + (x.end - x.start), 0);
  const flagged = ps.filter((x) => x.grade === 'ai' || x.grade === 'polished').reduce((a, x) => a + (x.end - x.start), 0);
  if (all > 0 && flagged > 0 && flagged * 2 < all && p >= 0.5) {
    headline = 'Part of this text reads as AI-written';
    like = like.replace('AI likelihood', 'Marked part: AI likelihood');
  }
  return { headline, grade, like };
}

function render(report, ms) {
  const v = verdict(report);
  $('result').classList.remove('hidden');
  $('headline').textContent = v.headline;
  $('like').textContent = v.like;
  $('rdot').style.background = v.grade === 'ai' ? 'var(--red)' : v.grade === 'polished' ? 'var(--orange)' : 'var(--muted)';
  $('caveat').textContent = 'A measurement of the writing, not proof of who wrote it.';
  status.textContent = `Checked in ${(ms / 1000).toFixed(1)} s, on this device.`;
  // Marks: byte offsets from the engine, mapped onto the text.
  const text = input.value, bytes = new TextEncoder().encode(text), dec = new TextDecoder();
  marked.textContent = '';
  let at = 0;
  for (const p of (report.passages || [])) {
    let g = p.grade;
    if (g !== 'ai' && g !== 'polished') continue;
    if (v.grade === 'ai' && g === 'polished') g = 'ai';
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
  if (text.trim().split(/\s+/).length < 30) { status.textContent = 'Paste at least 30 words.'; return; }
  setBusy(true);
  $('result').classList.add('hidden');
  status.textContent = 'Starting…';
  getWorker().postMessage({ text });
};
$('sample').onclick = () => { input.value = SAMPLE; showEditor(); };
$('edit').onclick = showEditor;
function showEditor() { marked.classList.add('hidden'); input.classList.remove('hidden'); $('edit').classList.add('hidden'); input.focus(); }
