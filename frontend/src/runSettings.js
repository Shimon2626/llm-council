// Per-run token and reasoning limits: defaults, storage, payload, estimates.
// Pure helpers (no React) so they can be tested with node --test.

export const STORAGE_KEY = 'llm-council.runSettings.v2';
// v1 saved the old 'low' seat default whether or not anyone had picked it.
export const OLD_STORAGE_KEY = 'llm-council.runSettings.v1';
export const CHARS_PER_TOKEN = 3.6;

export const DEFAULT_RUN_SETTINGS = {
  stage1_max_tokens: '40000',
  retry_max_tokens_ceiling: '64000',
  stage1_reasoning_effort: 'medium',
  chairman_reasoning_effort: 'medium',
  stage2_max_tokens: '12000',
  chairman_max_tokens: '40000',
  max_office_extract_chars: '400000',
};

export const REASONING_OPTIONS = ['default', 'low', 'medium', 'high'];

export const REASONING_KEYS = ['stage1_reasoning_effort', 'chairman_reasoning_effort'];

export const SETTING_FIELDS = [
  { key: 'stage1_max_tokens', label: 'Stage 1 max tokens', help: 'Cap per seat answer. Includes hidden reasoning, so a low cap can cut the visible answer short.' },
  { key: 'retry_max_tokens_ceiling', label: 'Retry ceiling', help: 'A cut-off answer is retried once with a doubled cap, never above this number.' },
  { key: 'stage1_reasoning_effort', label: 'Stage 1 reasoning', help: '"default" sends no reasoning setting. Lower effort leaves more of the cap for the answer.' },
  { key: 'chairman_reasoning_effort', label: 'Chairman reasoning', help: 'Stage 3 reasoning effort for the chairman. "default" sends no reasoning setting. Lower effort leaves more of the chairman cap for the merged answer.' },
  { key: 'stage2_max_tokens', label: 'Stage 2 max tokens', help: 'Cap per peer-ranking response.' },
  { key: 'chairman_max_tokens', label: 'Chairman max tokens', help: 'Cap for the final merged answer. If it is hit, the merged table is incomplete.' },
  { key: 'max_office_extract_chars', label: 'Attachment extract chars', help: 'Characters kept from each xlsx/pptx attachment. Anything longer is cut off.' },
];

export function loadRunSettings(storage) {
  try {
    const current = storage && storage.getItem(STORAGE_KEY);
    const raw = current || (storage && storage.getItem(OLD_STORAGE_KEY));
    if (!raw) return { ...DEFAULT_RUN_SETTINGS };
    const saved = JSON.parse(raw);
    if (!current && saved.stage1_reasoning_effort === 'low') delete saved.stage1_reasoning_effort;
    const out = { ...DEFAULT_RUN_SETTINGS };
    for (const k of Object.keys(out)) {
      if (typeof saved[k] === 'string') out[k] = saved[k];
    }
    for (const k of REASONING_KEYS) {
      if (!REASONING_OPTIONS.includes(out[k])) out[k] = DEFAULT_RUN_SETTINGS[k];
    }
    return out;
  } catch {
    return { ...DEFAULT_RUN_SETTINGS };
  }
}

export function saveRunSettings(storage, settings) {
  try {
    if (storage) storage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // storage blocked: the panel still works for this page load
  }
}

function toInt(value) {
  const s = String(value ?? '').trim();
  return /^\d+$/.test(s) ? parseInt(s, 10) : null;
}

// Request body fields. Blank or non-numeric number fields are omitted so the
// server falls back to its own default.
export function buildRunPayload(settings) {
  const out = {};
  for (const key of ['stage1_max_tokens', 'retry_max_tokens_ceiling', 'stage2_max_tokens', 'chairman_max_tokens', 'max_office_extract_chars']) {
    const n = toInt(settings[key]);
    if (n !== null) out[key] = n;
  }
  for (const k of REASONING_KEYS) {
    if (REASONING_OPTIONS.includes(settings[k])) out[k] = settings[k];
  }
  return out;
}

export function estimateInputTokens(extractedChars, promptChars) {
  return Math.ceil(((extractedChars || 0) + (promptChars || 0)) / CHARS_PER_TOKEN);
}

export function seatsCapTokens(seatCount, stage1MaxTokens) {
  const n = toInt(stage1MaxTokens);
  return n === null ? null : seatCount * n;
}

// The extractor's boolean `truncated` flag is authoritative. Only when it is
// missing does reaching the cap act as the fallback signal.
export function attachmentCutOff(textChars, cap, truncated) {
  if (typeof truncated === 'boolean') return truncated;
  const c = toInt(cap);
  return c !== null && textChars >= c;
}

// Rows for the estimate block: one per seat, then the chairman. `est` is the
// /api/estimate-cost response.
export function estimateRows(est) {
  if (!est || !Array.isArray(est.seats)) return [];
  const row = (role, r) => ({
    role,
    model: r.model,
    input: `$${Number(r.input_cost_usd).toFixed(4)}`,
    output: `$${Number(r.max_output_cost_usd).toFixed(4)}`,
  });
  const rows = est.seats.map((r) => row('seat', r));
  if (est.chairman) rows.push(row('chairman', est.chairman));
  return rows;
}

// A run needs at least one seat and a chairman. An empty selection means "use
// the server default", so `defaults` ({seats, chairman}) says whether that
// default is itself complete. `defaults` undefined = unknown, assume complete.
export function councilReady(selectedSeats, selectedChairman, defaults) {
  const picked = Boolean(selectedSeats && selectedSeats.length);
  if (!picked && !selectedChairman && defaults === undefined) return true;
  const seats = picked ? selectedSeats : defaults && defaults.seats;
  const chairman = selectedChairman || (defaults && defaults.chairman);
  return Boolean(seats && seats.length > 0 && chairman);
}
