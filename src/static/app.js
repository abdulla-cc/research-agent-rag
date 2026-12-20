import { render } from './markdown.js';

const $ = (id) => document.getElementById(id);
const form = $('form'), input = $('question'), submit = $('submit'), errorBox = $('form-error');
const stages = $('stages'), trace = $('trace'), answer = $('answer'), verdict = $('verdict');
const evidence = $('evidence'), evidenceTitle = $('evidence-title'), evidenceBody = $('evidence-body');
const openButton = $('open-evidence'), sheet = document.querySelector('.sheet');
const root = document.documentElement;
const narrow = matchMedia('(max-width: 960px)');

const STAGES = {
  quick: [['retrieve', 'Finding passages'], ['generate', 'Writing the answer']],
  deep: [['decompose', 'Splitting the question'], ['retrieve', 'Finding passages'],
    ['generate', 'Writing the answer'], ['critique', 'Checking the claims']],
};

let papers = [];         // every paper in the corpus
let sources = [];        // sources of the answer on screen
let running = null;      // AbortController of the question in flight
let returnFocus = null;  // what to focus when the bottom sheet closes

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const say = (text) => { $('announcer').textContent = text; };

function byline({ authors, year }) {
  const surname = (name) => name.split(' ').at(-1);
  const who = authors.length > 2 ? `${surname(authors[0])} et al.` : authors.map(surname).join(' and ');
  return [who, year].filter(Boolean).join(', ');
}

/* ---------- evidence panel ---------- */

function openEvidence(from) {
  if (!narrow.matches) return;
  returnFocus = from;
  root.classList.add('evidence-open');
  evidence.setAttribute('role', 'dialog');
  evidence.setAttribute('aria-modal', 'true');
  sheet.inert = openButton.inert = true;
}

function closeEvidence() {
  if (!root.classList.contains('evidence-open')) return;
  root.classList.remove('evidence-open');
  evidence.removeAttribute('role');
  evidence.removeAttribute('aria-modal');
  sheet.inert = openButton.inert = false;
  returnFocus?.focus();
}

function showCorpus() {
  evidenceTitle.textContent = `${papers.length} papers you can ask about`;
  openButton.textContent = `See the ${papers.length} papers`;
  evidenceBody.replaceChildren(el('ul', { className: 'corpus' }, ...papers.map((p) =>
    el('li', {}, el('a', { href: p.url, textContent: p.title }),
      el('span', { className: 'byline', textContent: byline(p) })))));
}

function expand(node, open) {
  node.querySelector('.passage-text').classList.toggle('clamped', !open);
  const toggle = node.querySelector('button');
  toggle.textContent = open ? 'Show less' : 'Show full passage';
  toggle.setAttribute('aria-expanded', String(open));
}

function passageNode(source, cited) {
  const text = el('p', { className: 'passage-text', id: `text-${source.number}`, textContent: source.passage });
  const toggle = el('button', { type: 'button', className: 'link' });
  toggle.setAttribute('aria-controls', text.id);
  const number = el('span', { className: `number${cited ? ' cited' : ''}`, textContent: source.number });
  const node = el('li', { className: 'passage', id: `passage-${source.number}`, tabIndex: -1 }, number, text, toggle);
  node.setAttribute('aria-label', `Passage ${source.number}`);
  toggle.addEventListener('click', () => expand(node, text.classList.contains('clamped')));
  expand(node, false);
  return node;
}

function paperNodes(list, cited) {
  const papers = new Map();
  for (const s of list) papers.set(s.arxiv_id, [...(papers.get(s.arxiv_id) ?? []), s]);
  return [...papers.values()].map((group) => el('article', { className: 'paper' },
    el('a', { className: 'stamp', href: group[0].url, textContent: `arXiv:${group[0].arxiv_id}` }),
    el('div', {},
      el('h3', { textContent: group[0].title }),
      el('span', { className: 'byline', textContent: byline(group[0]) }),
      el('ul', {}, ...group.map((s) => passageNode(s, cited.includes(s.number)))))));
}

// `cited` stays empty until the answer exists and we know which passages it used.
function showEvidence(cited = []) {
  if (!sources.length) return showCorpus();
  evidenceTitle.textContent = `${plural(sources.length, 'passage')} found`;
  openButton.textContent = `See ${plural(sources.length, 'passage')}`;
  const used = sources.filter((s) => cited.includes(s.number));
  const unused = sources.filter((s) => !cited.includes(s.number));
  evidenceBody.replaceChildren(...paperNodes(used, cited));
  if (used.length && unused.length) {
    evidenceBody.append(el('h3', { className: 'uncited-title', textContent: 'Found but not cited' }));
  }
  evidenceBody.append(...paperNodes(unused, cited));
}

/* ---------- linking a claim to its sentence ---------- */

const COMMON = new Set(('about also been between both cannot could does each from have into more most only other over '
  + 'such than that their them then there these they this through using very were what when where which while will with '
  + 'would your').split(' '));
const words = (text) => new Set((text.toLowerCase().match(/[a-z0-9]{4,}/g) ?? []).filter((w) => !COMMON.has(w)));

// The text a citation belongs to: its table row, or the sentence before it.
function claimFor(chip) {
  const row = chip.closest('tr');
  if (row) return row.textContent;
  const range = document.createRange();
  range.setStart(chip.closest('li, p, h3') ?? answer, 0);
  range.setEndBefore(chip);
  const sentences = range.toString().split(/(?<=[.!?])\s+/).filter((s) => words(s).size > 2);
  return sentences.at(-1) ?? range.toString();
}

function markClosestSentence(node, passage, claim) {
  const target = words(claim);
  // a new sentence starts with a capital or a section number like 8.2.1
  const sentences = passage.split(/(?<=[.!?])\s+(?=[A-Z]|\d+(?:\.\d+)+\s)/);
  let best = -1, bestScore = 0;
  sentences.forEach((sentence, i) => {
    const own = words(sentence);
    const shared = [...own].filter((w) => target.has(w)).length;
    const score = shared / Math.sqrt(own.size + 4);
    if (shared >= 3 && score > bestScore) [best, bestScore] = [i, score];
  });
  if (best < 0) return null;
  const mark = el('mark', { textContent: sentences[best] });
  const before = sentences.slice(0, best).join(' '), after = sentences.slice(best + 1).join(' ');
  const text = node.querySelector('.passage-text');
  text.replaceChildren(before && `${before} `, mark, after && ` ${after}`);
  text.after(el('p', { className: 'hint', textContent: 'Highlighted: the sentence sharing the most words with the claim.' }));
  return mark;
}

function clearMarks() {
  document.querySelectorAll('.cite[aria-expanded="true"]').forEach((c) => c.setAttribute('aria-expanded', 'false'));
  document.querySelectorAll('.passage.active').forEach((node) => {
    node.classList.remove('active');
    node.querySelector('.hint')?.remove();
    const text = node.querySelector('.passage-text');
    text.textContent = text.textContent;   // drops the <mark>
    expand(node, false);
  });
}

function showPassage(number, chip) {
  clearMarks();
  const node = $(`passage-${number}`);
  node.classList.add('active');
  chip.setAttribute('aria-expanded', 'true');
  expand(node, true);
  const mark = markClosestSentence(node, sources[number - 1].passage, claimFor(chip));
  openEvidence(chip);
  node.focus({ preventScroll: true });
  // scroll only the panel, so the reader keeps their place in the answer
  const top = (mark ?? node).getBoundingClientRect().top - evidence.getBoundingClientRect().top;
  evidence.scrollTo({
    top: evidence.scrollTop + top - (mark ? evidence.clientHeight * 0.35 : 72),
    behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
  });
}

function citation(number) {
  const source = sources[number - 1];
  if (!source) {
    return el('span', { className: 'cite missing', textContent: number, title: 'The answer cited a passage that does not exist' });
  }
  const chip = el('button', { type: 'button', className: 'cite', textContent: number });
  chip.setAttribute('aria-label', `Passage ${number}: ${source.title}`);
  chip.setAttribute('aria-expanded', 'false');
  chip.addEventListener('click', () => showPassage(number, chip));
  return chip;
}

/* ---------- showing the answer as it arrives ---------- */

function showStage(mode, current) {
  const at = STAGES[mode].findIndex(([key]) => key === current);
  stages.replaceChildren(...STAGES[mode].map(([, label], i) => {
    const item = el('li', { textContent: label, className: i < at ? 'done' : '' });
    if (i === at) item.setAttribute('aria-current', 'step');
    return item;
  }));
  stages.hidden = false;
  say(STAGES[mode][at][1]);
}

function showTrace(subQuestions) {
  trace.hidden = subQuestions.length < 2;
  trace.querySelector('ol').replaceChildren(...subQuestions.map((question, i) => {
    const item = el('li', { textContent: question });
    if (sources.length) {
      const found = sources.filter((s) => s.sub_questions.includes(i)).length;
      item.append(el('span', { className: 'found', textContent: `(${plural(found, 'passage')})` }));
    }
    return item;
  }));
}

function showAnswer({ answer: markdown, cited }) {
  showEvidence(cited);
  answer.replaceChildren(render(markdown, citation));
  answer.hidden = false;
}

function verdictFor({ verification, cited, invalid_citations: invalid }) {
  if (!sources.length) return null;   // nothing relevant found: the answer says so itself
  if (verification?.supported === true) {
    return ['Checked: the passages support this answer.',
      cited.length ? '' : 'It does not say which passage supports which claim.'];
  }
  if (verification?.supported === false) return ['Checked: not fully supported by the passages.', verification.notes];
  if (invalid.length) return ['Treat with care.', 'This answer cites a passage that does not exist.'];
  if (verification) return ['Not checked.', verification.notes];
  if (!cited.length) return ['No citations.', 'This answer does not point to any passage, so it cannot be traced.'];
  return null;
}

function showVerdict(result) {
  const found = verdictFor(result);
  verdict.hidden = !found;
  verdict.className = result.verification?.supported === false || result.invalid_citations.length ? 'unsupported' : '';
  verdict.replaceChildren(...(found ? [el('b', { textContent: found[0] }), ` ${found[1]}`] : []));
}

/* ---------- asking ---------- */

class AnswerError extends Error {}

async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (buffer + value).split('\n');
    buffer = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

async function run(question, mode, signal) {
  let response;
  try {
    response = await fetch('/ask/stream', {
      method: 'POST',
      signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, mode }),
    });
  } catch {
    throw new AnswerError('Could not reach the server. Check your connection, then ask again.');
  }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    throw new AnswerError(typeof detail === 'string' ? detail : `The server refused the request (${response.status}).`);
  }
  let subQuestions = [];
  for await (const event of readEvents(response)) {
    if (event.type === 'stage') showStage(mode, event.stage);
    else if (event.type === 'sub_questions') showTrace(subQuestions = event.sub_questions);
    else if (event.type === 'sources') {
      sources = event.sources;
      showTrace(subQuestions);
      showEvidence();
      evidence.scrollTop = 0;
    } else if (event.type === 'answer') showAnswer(event);
    else if (event.type === 'error') {
      throw new AnswerError(event.code === 'llm_rate_limited' && event.retry_after
        ? `The language model is at its per-minute limit. Try again in ${plural(event.retry_after, 'second')}.`
        : event.detail);
    } else if (event.type === 'result') {
      // in deep mode the answer is already on screen and may be being read
      if (answer.hidden) showAnswer(event);
      showVerdict(event);
      say(`Answer ready. ${verdict.textContent}`);
      return;
    }
  }
  throw new AnswerError('The connection closed before the answer was finished. Ask again.');
}

async function ask() {
  const question = input.value.trim();
  errorBox.textContent = '';
  if (question.length < 3) {
    errorBox.textContent = 'Type a question first.';
    input.focus();
    return;
  }
  const { signal } = running = new AbortController();
  const mode = form.elements.mode.value;
  submit.textContent = 'Stop';
  $('examples').hidden = true;
  root.classList.add('asked');
  answer.hidden = verdict.hidden = trace.hidden = true;
  sources = [];
  showStage(mode, STAGES[mode][0][0]);
  try {
    await run(question, mode, signal);
  } catch (error) {
    if (signal.aborted) say('Stopped.');
    else if (error instanceof AnswerError) errorBox.textContent = error.message;
    else {
      console.error(error);
      errorBox.textContent = 'The answer was interrupted. Ask again.';
    }
  } finally {
    running = null;
    submit.textContent = 'Ask';
    stages.hidden = true;
  }
}

/* ---------- wiring ---------- */

const fitInput = () => { input.style.height = 'auto'; input.style.height = `${input.scrollHeight}px`; };
input.addEventListener('input', fitInput);
addEventListener('resize', fitInput);
input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!running) ask();
  }
});
form.addEventListener('submit', (event) => {
  event.preventDefault();
  if (running) running.abort();
  else ask();
});
$('examples').addEventListener('click', (event) => {
  const { mode } = event.target.dataset;
  if (!mode) return;
  input.value = event.target.textContent;
  form.elements.mode.value = mode;
  fitInput();
  ask();
});

openButton.addEventListener('click', () => { openEvidence(openButton); evidenceTitle.focus(); });
$('close-evidence').addEventListener('click', closeEvidence);
$('scrim').addEventListener('click', closeEvidence);
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') closeEvidence(); });
narrow.addEventListener('change', closeEvidence);

const theme = $('theme');
const isDark = () => root.dataset.theme === 'dark';
theme.setAttribute('aria-pressed', String(isDark()));
theme.addEventListener('click', () => {
  root.dataset.theme = isDark() ? 'light' : 'dark';
  theme.setAttribute('aria-pressed', String(isDark()));
  try { localStorage.theme = root.dataset.theme; } catch { /* private browsing: lasts for this page only */ }
});

fetch('/papers').then((r) => r.json()).then((list) => { papers = list; if (!sources.length) showCorpus(); })
  .catch(() => { evidenceBody.textContent = 'The list of papers could not be loaded.'; });
fetch('/ready').then((r) => {
  if (r.status === 503 && !running) {
    errorBox.textContent = 'The language model is not responding right now, so questions may fail. You can still browse the papers.';
  }
}).catch(() => {});
