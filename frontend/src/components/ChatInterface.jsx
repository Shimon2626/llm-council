import { usePersistedState } from '../persistedState';
import { upgradeSeats, upgradeSeat } from '../modelUpgrades';
import { matchesSearch } from '../modelSearch';
import { stripImageData } from '../stripImages';
import { attachedReports } from '../reportGuard';
import ProgressBar from './ProgressBar';
import { useState, useEffect, useRef } from 'react';
import { reportFileName, typedPrompt, attachmentPreviewBlocks, attachmentTable, settingsTable, healthLines, seatTable } from '../reportText';
import ReactMarkdown from 'react-markdown';
import Stage1 from './Stage1';
import Stage2 from './Stage2';
import Stage3 from './Stage3';
import { api } from '../api';
import {
  SETTING_FIELDS,
  REASONING_OPTIONS,
  REASONING_KEYS,
  DEFAULT_RUN_SETTINGS,
  loadRunSettings,
  saveRunSettings,
  buildRunPayload,
  estimateInputTokens,
  seatsCapTokens,
  attachmentCutOff,
  estimateRows,
  councilReady,
} from '../runSettings';
import './ChatInterface.css';

// A "seat" is a single-provider pick, e.g. { provider: 'nvidia', model: 'meta/llama-3.1-70b-instruct' }.
// Serialized to the backend spec shape { nvidia: '...' } or { openrouter: '...' } — no cross-provider
// fallback, since picking a provider explicitly means you want exactly that one.
const seatKey = (seat) => `${seat.provider}:${seat.model}`;

export default function ChatInterface({
  conversation,
  onSendMessage,
  onStopMessage,
  onNewConversation,
  isLoading,
}) {
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState([]);
  // What the browser knows about each file it was given (size, SHA-256) and the
  // files it refused, with the reason: shown in the preflight table so a skipped
  // attachment is never silent. See backend/preflight.py.
  const fileMetaRef = useRef({});
  const [skippedFiles, setSkippedFiles] = useState([]);
  const [preflight, setPreflight] = useState(null);
  const [availableModels, setAvailableModels] = useState({ nvidia: [], openrouter: [] });
  const [showModelPicker, setShowModelPicker] = useState(false);
  const [selectedSeats, setSelectedSeats] = usePersistedState('council.seats', []); // [] means "use backend default council"
  const [selectedChairman, setSelectedChairman] = usePersistedState('council.chairman', null); // null means "use backend default chairman"
  // Choices saved before a model version bump would keep calling the old version.
  useEffect(() => {
    setSelectedSeats(upgradeSeats);
    setSelectedChairman(upgradeSeat);
  }, [setSelectedSeats, setSelectedChairman]);
  // Strings, not numbers: lets the field be genuinely empty (falls back to the
  // backend's own default) instead of coercing to 0. No provider accepts a
  // literal "unlimited" — this is a per-request override of the finite cap.
  const [councilMaxTokens, setCouncilMaxTokens] = usePersistedState('council.councilMaxTokens', '');
  const [chairmanMaxTokens, setChairmanMaxTokens] = usePersistedState('council.chairmanMaxTokens', '');
  const [webMode, setWebMode] = usePersistedState('council.webMode', 'auto'); // auto | on | off
  // Per-run token/reasoning limits: last-used values persist in localStorage.
  const [runSettings, setRunSettings] = useState(() => loadRunSettings(window.localStorage));
  const [showRunSettings, setShowRunSettings] = useState(false);
  useEffect(() => {
    saveRunSettings(window.localStorage, runSettings);
  }, [runSettings]);
  // Full live OpenRouter catalog (id strings only), fetched once — used only
  // to validate a free-typed custom slug, not rendered as a checkbox list.
  const [openRouterCatalog, setOpenRouterCatalog] = useState(null);
  const [modelSearch, setModelSearch] = useState('');
  const [customSeatInput, setCustomSeatInput] = useState('');
  const [customSeatError, setCustomSeatError] = useState('');
  const [customChairmanInput, setCustomChairmanInput] = useState('');
  const [customChairmanError, setCustomChairmanError] = useState('');
  const [costEstimate, setCostEstimate] = useState(null);
  const [estimating, setEstimating] = useState(false);
  const messagesContainerRef = useRef(null);
  const fileInputRef = useRef(null);

  // Scroll only the message list. scrollIntoView also scrolls the clipped
  // parents, which pushed the sidebar off screen until the page was reloaded.
  const scrollToBottom = () => {
    const box = messagesContainerRef.current;
    box?.scrollTo({ top: box.scrollHeight, behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [conversation]);

  useEffect(() => {
    api.getAvailableModels().then(setAvailableModels).catch((e) => console.error('Failed to load model list:', e));
    api.getOpenRouterCatalog()
      .then((r) => setOpenRouterCatalog(r.models))
      .catch((e) => console.error('Failed to load OpenRouter catalog (custom model entry will be unavailable):', e));
  }, []);

  // Any change to the query, attachments, or model selection invalidates a
  // previous cost estimate — it no longer reflects what would actually run.
  useEffect(() => {
    setCostEstimate(null);
  }, [input, attachments, selectedSeats, selectedChairman, runSettings]);

  const ready = councilReady(selectedSeats, selectedChairman);

  const toggleSeat = (provider, model) => {
    setSelectedSeats((prev) => {
      const key = seatKey({ provider, model });
      const exists = prev.some((s) => seatKey(s) === key);
      return exists ? prev.filter((s) => seatKey(s) !== key) : [...prev, { provider, model }];
    });
  };

  // Free-typed OpenRouter slugs (e.g. moonshotai/kimi-k3.1-pro) aren't in the
  // curated checkbox list, so they're validated against the live catalog
  // (fetched once on mount) before being added as a seat — same trust bar
  // AVAILABLE_MODELS entries get, just checked at request time instead of
  // by a human editing config.py in advance.
  const addCustomSeat = async () => {
    const model = customSeatInput.trim();
    if (!model) return;
    if (openRouterCatalog === null) {
      setCustomSeatError('Still loading the OpenRouter catalog — try again in a moment.');
      return;
    }
    if (!openRouterCatalog.includes(model)) {
      setCustomSeatError(`"${model}" not found on OpenRouter. Check the exact slug (e.g. moonshotai/kimi-k3.1-pro).`);
      return;
    }
    setCustomSeatError('');
    setCustomSeatInput('');
    // Persist it server-side so it's a normal checkbox option from now on,
    // not just for this browser tab — a failure here still lets the seat
    // work for the current run, it just won't have stuck for next time.
    try {
      const updated = await api.addCustomModel('openrouter', model);
      setAvailableModels(updated);
    } catch (e) {
      console.error('Failed to permanently save custom model (added for this session only):', e);
    }
    setSelectedSeats((prev) =>
      prev.some((s) => seatKey(s) === seatKey({ provider: 'openrouter', model }))
        ? prev
        : [...prev, { provider: 'openrouter', model }]
    );
  };

  const addCustomChairman = async () => {
    const model = customChairmanInput.trim();
    if (!model) return;
    if (openRouterCatalog === null) {
      setCustomChairmanError('Still loading the OpenRouter catalog — try again in a moment.');
      return;
    }
    if (!openRouterCatalog.includes(model)) {
      setCustomChairmanError(`"${model}" not found on OpenRouter. Check the exact slug (e.g. moonshotai/kimi-k3.1-pro).`);
      return;
    }
    setCustomChairmanError('');
    setCustomChairmanInput('');
    try {
      const updated = await api.addCustomModel('openrouter', model);
      setAvailableModels(updated);
    } catch (e) {
      console.error('Failed to permanently save custom model (added for this session only):', e);
    }
    setSelectedChairman({ provider: 'openrouter', model });
  };

  const councilModelsPayload = () =>
    selectedSeats.length === 0 ? undefined : selectedSeats.map((s) => ({ [s.provider]: s.model }));

  const chairmanModelPayload = () =>
    selectedChairman ? { [selectedChairman.provider]: selectedChairman.model } : undefined;

  // '' or non-positive → undefined, so the backend falls back to its own default
  // rather than receiving max_tokens: 0 or a NaN.
  const toTokenOverride = (value) => {
    const n = parseInt(value, 10);
    return Number.isFinite(n) && n > 0 ? n : undefined;
  };

  const handleEstimateCost = async () => {
    setEstimating(true);
    setCostEstimate(null);
    try {
      await runPreflight();
      const content = buildMessageContent();
      const result = await api.estimateCost(content, councilModelsPayload(), chairmanModelPayload(), webMode, runSettings);
      setCostEstimate(result);
    } catch (e) {
      console.error('Cost estimate failed:', e);
      setCostEstimate({ error: true, message: e.message });
    } finally {
      setEstimating(false);
    }
  };

  const sha256Hex = async (file) => {
    try {
      const digest = await crypto.subtle.digest('SHA-256', await file.arrayBuffer());
      return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
    } catch {
      return null; // crypto.subtle needs a secure context; the server still hashes the extracted text
    }
  };

  const recordSkipped = (file, reason) => {
    setSkippedFiles((prev) => [...prev.filter((s) => s.name !== file.name), { name: file.name, bytes: file.size, status: 'skipped', reason }]);
  };

  const handleFileChange = (e) => {
    const files = Array.from(e.target.files);
    files.forEach((file) => {
      if (attachments.some((a) => a.name === file.name)) {
        recordSkipped(file, 'a file with the same name is already attached');
        alert(`${file.name} is already attached; the second copy was skipped.`);
        return;
      }
      fileMetaRef.current[file.name] = { name: file.name, bytes: file.size, sha256: null };
      sha256Hex(file).then((h) => { if (fileMetaRef.current[file.name]) fileMetaRef.current[file.name].sha256 = h; });
      setSkippedFiles((prev) => prev.filter((s) => s.name !== file.name));
      const lowerName = file.name.toLowerCase();
      if (lowerName.endsWith('.zip')) {
        uploadExtracted(file, api.extractZip, zipHeader(file));
        return;
      }
      if (lowerName.endsWith('.docx')) {
        uploadExtracted(file, api.extractDocx, textHeader(file));
        return;
      }
      if (lowerName.endsWith('.xlsx') || lowerName.endsWith('.pptx')) {
        uploadExtracted(file, (f) => api.extractOffice(f, runSettings.max_office_extract_chars), textHeader(file));
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        // Binary files (pdf, images, .xls, ...) decode to U+FFFD garbage;
        // refuse them rather than send noise to the council.
        const text = String(reader.result);
        const sample = text.slice(0, 4000);
        if (sample.includes('\u0000') || (sample.match(/\uFFFD/g) || []).length > 5) {
          recordSkipped(file, 'looks like a binary file; cannot be attached as text');
          alert(`${file.name} looks like a binary file and can't be attached as text.`);
          return;
        }
        setAttachments((prev) => [...prev, { name: file.name, content: stripImageData(text), kind: 'text' }]);
      };
      reader.onerror = () => recordSkipped(file, 'the browser could not read the file');
      reader.readAsText(file);
    });
    e.target.value = ''; // allow re-selecting the same file
  };

  // Binary containers (.zip/.docx/.xlsx/.pptx) are extracted server-side.
  // Shows an "extracting…" chip while the request is in flight; if the chip
  // is removed mid-upload, the result is discarded instead of resurrecting it.
  const uploadExtracted = async (file, extract, buildHeader) => {
    setAttachments((prev) => [...prev, { name: file.name, content: null, uploading: true }]);
    try {
      const result = await extract(file);
      const content = `${buildHeader(result)}\n\n${result.extracted_text}`;
      setAttachments((prev) =>
        prev.some((a) => a.name === file.name)
          ? prev.map((a) => (a.name === file.name ? { ...a, content, kind: 'extracted', textChars: result.extracted_text.length, truncated: !!result.truncated, uploading: false } : a))
          : prev
      );
    } catch (error) {
      console.error(`Failed to extract ${file.name}:`, error);
      setAttachments((prev) => prev.filter((a) => a.name !== file.name));
      recordSkipped(file, `extraction failed: ${error.message}`);
      alert(`Could not extract ${file.name}: ${error.message}`);
    }
  };

  const textHeader = (file) => (result) =>
    `[Extracted text from ${file.name}${result.truncated ? ' — content truncated to fit' : ''}]`;

  const zipHeader = (file) => (result) => {
    const notes = [
      result.files_skipped_binary.length > 0 ? `${result.files_skipped_binary.length} binary file(s) skipped` : null,
      result.files_skipped_oversized.length > 0 ? `${result.files_skipped_oversized.length} oversized file(s) skipped` : null,
      result.truncated ? 'content truncated to fit' : null,
    ].filter(Boolean).join(', ');
    return `[Extracted ${result.files_extracted} file(s) from ${file.name}${notes ? ` — ${notes}` : ''}]`;
  };

  const removeAttachment = (name) => {
    setAttachments((prev) => prev.filter((a) => a.name !== name));
  };

  const attachmentsUploading = attachments.some((a) => a.uploading);

  // At most one attachment is the prompt file; clicking it again clears it.
  const togglePromptFile = (name) =>
    setAttachments((prev) => prev.map((a) => ({ ...a, promptFile: a.name === name ? !a.promptFile : false })));

  const buildMessageContent = () => {
    const ready = attachments.filter((a) => a.content !== null);
    if (ready.length === 0) return input;
    const attachmentBlocks = ready
      .map((a) => `**Attached file: ${a.name}${a.promptFile ? ' [PROMPT FILE]' : ''}**\n\`\`\`\n${a.content}\n\`\`\``)
      .join('\n\n');
    return `${input}\n\n${attachmentBlocks}`;
  };

  // Table of every attachment + MANIFEST check. Returns the server's result, or
  // null if the check itself could not run (the server repeats the MANIFEST
  // check on send, so a failure here does not let a gap through).
  const runPreflight = async () => {
    const files = [
      ...Object.values(fileMetaRef.current).filter((f) => !skippedFiles.some((s) => s.name === f.name)),
      ...skippedFiles,
    ];
    try {
      const result = await api.preflight(buildMessageContent(), files);
      setPreflight(result);
      return result;
    } catch (error) {
      console.error('Preflight failed:', error);
      setPreflight({ error: error.message });
      return null;
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if ((input.trim() || attachments.length > 0) && !isLoading && !attachmentsUploading) {
      const check = await runPreflight();
      if (check && !check.ok) return; // MANIFEST names a file that is not attached: stop, say which
      const reports = attachedReports(attachments);
      if (reports.length && !window.confirm(
        `${reports.join(', ')} is an earlier council report, not the original document. Its file previews are only the first 600 characters. Send it anyway?`
      )) return;
      onSendMessage(
        buildMessageContent(),
        councilModelsPayload(),
        chairmanModelPayload(),
        toTokenOverride(councilMaxTokens),
        toTokenOverride(chairmanMaxTokens),
        webMode,
        {
          ...buildRunPayload(runSettings),
          attachment_meta: attachments
            .filter((a) => a.content !== null)
            .map((a) => ({ name: a.name, truncated: a.truncated ?? null, prompt_file: !!a.promptFile })),
        }
      );
      setInput('');
      setAttachments([]);
      setSkippedFiles([]);
      setPreflight(null);
      fileMetaRef.current = {};
      setCostEstimate(null);
    }
  };

  const handleKeyDown = (e) => {
    // Submit on Enter (without Shift)
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const buildMarkdownReport = (msg, userQuery) => {
    const lines = [`# LLM Council Report`, ``, `**Date:** ${new Date().toISOString()}`, ``];
    if (msg.incomplete) {
      lines.push(`**UNFINISHED RUN:** only the stages saved so far are included; there may be no final verdict.`, ``);
    }

    if (userQuery) {
      // The typed prompt is printed in full. Attachments are listed with their
      // full extracted length and SHA-256; the text below each is only a preview.
      const typed = msg.metadata?.run_record?.typed_prompt ?? typedPrompt(userQuery);
      lines.push(`## Query (typed prompt, full)`, ``, typed || `_empty: nothing was typed; the seats received only the attached file(s)_`, ``);
      lines.push(`## Attachments (full extracted text, by length and hash)`, ``);
      lines.push(...(msg.metadata?.run_record ? attachmentTable(msg.metadata.run_record) : [`_not recorded for this conversation_`, ``]));
      lines.push(`## Attachment previews`, ``, attachmentPreviewBlocks(userQuery, 600) || `_none_`, ``);
    }

    const s1 = msg.stage1 || [];
    lines.push(`## Council health`, ``, ...healthLines(s1, msg.stage2 || [], msg.stage3 || null), ``);
    lines.push(`## Settings used`, ``, ...settingsTable(msg.metadata?.run_record));
    lines.push(
      (msg.metadata?.run_record?.web_search ?? msg.web_search)?.enabled
        ? `Web search was ON for stage 1; cited URLs and figures were not independently verified.`
        : `No seat had web access: no source or figure was checked.`,
      ``
    );
    lines.push(`## Seats run`, ``, ...seatTable(s1));
    lines.push(`## Stage 1 — Individual Responses`, ``);
    if (s1.length === 0) lines.push(`_No Stage 1 data was available to this export._`, ``);
    s1.forEach((r) => {
      const st = r.status && r.status !== 'ok'
        ? ` — ${r.status.toUpperCase()} (finish_reason=${r.finish_reason}, ${r.completion_tokens} completion tokens${r.error_detail ? `; ${r.error_detail}` : ''})`
        : '';
      lines.push(`### ${r.model}${st}`, ``, r.response || '_(no text returned)_', ``);
    });

    lines.push(`## Stage 2 — Peer Rankings`, ``);
    (msg.stage2 || []).forEach((r) => {
      lines.push(`### ${r.model}`, ``, r.ranking, ``);
    });

    const NOT_RECORDED = `_not recorded for this conversation_`;
    const cell = (v) => String(v).replace(/\|/g, '\\|');
    const labelToModel = msg.metadata?.label_to_model;
    const aggregate = msg.metadata?.aggregate_rankings;

    lines.push(`### Label map`, ``);
    if (!labelToModel) {
      lines.push(NOT_RECORDED, ``);
    } else if (Object.keys(labelToModel).length === 0) {
      lines.push(`_none: Stage 2 did not run (fewer than 2 usable Stage 1 answers)_`, ``);
    } else {
      lines.push(`| Label | Model |`, `|---|---|`);
      Object.entries(labelToModel).forEach(([label, model]) => {
        lines.push(`| ${cell(label)} | ${cell(model)} |`);
      });
      lines.push(``);
    }

    lines.push(`### Who ranked whom`, ``);
    const reviewers = msg.stage2 || [];
    if (!labelToModel) {
      lines.push(NOT_RECORDED, ``);
    } else if (reviewers.length === 0) {
      lines.push(`_none: no reviewer returned a ranking_`, ``);
    } else {
      lines.push(`| Reviewer | Ranking, best to worst |`, `|---|---|`);
      reviewers.forEach((r) => {
        const parsed = r.parsed_ranking || [];
        const named = parsed.map((label, i) => `${i + 1}. ${labelToModel[label] || `${label} (not in label map)`}`);
        lines.push(`| ${cell(r.model)} | ${named.length ? cell(named.join('; ')) : '_no parsable ranking_'} |`);
      });
      lines.push(``);
    }

    lines.push(`### Aggregate Rankings`, ``);
    if (!aggregate) {
      lines.push(NOT_RECORDED, ``);
    } else if (aggregate.length === 0) {
      lines.push(`_none: no parsable rankings to aggregate_`, ``);
    } else {
      lines.push(`| Model | Average rank (own vote excluded) | Average rank (all votes) | Votes counted | Self-votes |`, `|---|---|---|---|---|`);
      aggregate.forEach((a) => {
        lines.push(`| ${cell(a.model)} | ${a.average_rank ?? 'n/a'} | ${a.average_rank_all_votes ?? a.average_rank} | ${a.rankings_count} | ${a.self_votes ?? 'not recorded'} |`);
      });
      lines.push(``);
    }

    if (msg.stage3) {
      lines.push(`## Stage 3 — Chairman Final Verdict (${msg.stage3.model || 'unknown'})`, ``, msg.stage3.response || '', ``);
    }

    return lines.join('\n');
  };

  const downloadReport = (msg, userQuery) => {
    const markdown = buildMarkdownReport(msg, userQuery);
    const blob = new Blob([markdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = reportFileName(userQuery, conversation?.title);
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  // The topbar (settings gear) must render regardless of whether a
  // conversation is selected — it was previously stuck below an early
  // `if (!conversation) return ...`, which made it disappear entirely on
  // the "Welcome" screen and on any already-answered (single-turn) chat.
  const topbar = (
    <div className="chat-topbar">
      <button
        type="button"
        className="model-picker-toggle"
        onClick={() => setShowModelPicker((v) => !v)}
      >
        ⚙ Settings — {selectedSeats.length > 0 ? `${selectedSeats.length} council seat(s)` : 'default council'}
        {selectedChairman ? ` · Chairman: ${selectedChairman.model}` : ''}
        {(councilMaxTokens || chairmanMaxTokens) ? ' · custom max tokens' : ''}
      </button>

      {showModelPicker && (
        <div className="model-picker-panel">
          <input
            type="search"
            className="model-picker-search"
            placeholder="Search models, e.g. claude or kimi"
            aria-label="Search models"
            value={modelSearch}
            onChange={(e) => setModelSearch(e.target.value)}
          />
          {['nvidia', 'openrouter'].map((provider) => {
            // Custom-added seats (typed via the field below, only possible for
            // OpenRouter) aren't in the curated AVAILABLE_MODELS list — merge
            // them in so they render as a checked, toggleable entry too,
            // instead of existing invisibly in selectedSeats.
            const curated = availableModels[provider] || [];
            const custom = selectedSeats
              .filter((s) => s.provider === provider && !curated.includes(s.model))
              .map((s) => s.model);
            const models = [...curated, ...custom].filter((m) => matchesSearch(provider, m, modelSearch));
            return (
              <div key={provider} className="model-picker-group">
                <div className="model-picker-group-label">{provider === 'nvidia' ? 'NVIDIA' : 'OpenRouter'}</div>
                {models.map((model) => {
                  const checked = selectedSeats.some((s) => s.provider === provider && s.model === model);
                  return (
                    <label key={model} className="model-picker-option">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleSeat(provider, model)}
                      />
                      {model}
                    </label>
                  );
                })}

                {provider === 'openrouter' && (
                  <div className="model-picker-custom-row">
                    <input
                      type="text"
                      className="model-picker-custom-input"
                      placeholder="Custom slug, e.g. moonshotai/kimi-k3.1-pro"
                      value={customSeatInput}
                      onChange={(e) => { setCustomSeatInput(e.target.value); setCustomSeatError(''); }}
                      onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); addCustomSeat(); } }}
                    />
                    <button type="button" onClick={addCustomSeat} disabled={!customSeatInput.trim()}>
                      Add
                    </button>
                    {customSeatError && <div className="model-picker-custom-error">{customSeatError}</div>}
                  </div>
                )}
              </div>
            );
          })}

          <div className="model-picker-group">
            <div className="model-picker-group-label">Chairman</div>
            <label className="model-picker-option">
              <input
                type="radio"
                name="chairman"
                checked={!selectedChairman}
                onChange={() => setSelectedChairman(null)}
              />
              Default
            </label>
            {['nvidia', 'openrouter'].map((provider) => {
              const curated = availableModels[provider] || [];
              // Surface a custom-picked chairman (typed below) as its own
              // selected radio, same reasoning as the custom seat merge above.
              const custom =
                selectedChairman?.provider === provider && !curated.includes(selectedChairman.model)
                  ? [selectedChairman.model]
                  : [];
              return [...curated, ...custom].filter((m) => matchesSearch(provider, m, modelSearch)).map((model) => (
                <label key={`${provider}:${model}`} className="model-picker-option">
                  <input
                    type="radio"
                    name="chairman"
                    checked={selectedChairman?.provider === provider && selectedChairman?.model === model}
                    onChange={() => setSelectedChairman({ provider, model })}
                  />
                  {provider === 'nvidia' ? 'NVIDIA' : 'OpenRouter'}: {model}
                </label>
              ));
            })}

            <div className="model-picker-custom-row">
              <input
                type="text"
                className="model-picker-custom-input"
                placeholder="Custom chairman slug, e.g. moonshotai/kimi-k3.1-pro"
                value={customChairmanInput}
                onChange={(e) => { setCustomChairmanInput(e.target.value); setCustomChairmanError(''); }}
                onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); addCustomChairman(); } }}
              />
              <button type="button" onClick={addCustomChairman} disabled={!customChairmanInput.trim()}>
                Add
              </button>
              {customChairmanError && <div className="model-picker-custom-error">{customChairmanError}</div>}
            </div>
          </div>

          <div className="model-picker-group">
            <div className="model-picker-group-label">Web search (council seats)</div>
            <label className="model-picker-option model-picker-token-input">
              Mode
              <select value={webMode} onChange={(e) => setWebMode(e.target.value)}>
                <option value="auto">Auto (links and live-data questions)</option>
                <option value="on">Always on</option>
                <option value="off">Off</option>
              </select>
            </label>
            <div className="model-picker-token-note">
              Search results are given to the seats in stage 1 only. It costs about
              $0.02 per seat and moves NVIDIA seats to OpenRouter. Cited links are not
              verified by the council. Use Estimate to see what Auto picks for your question.
            </div>
          </div>

          <div className="model-picker-group">
            <div className="model-picker-group-label">Max tokens (blank = server default)</div>
            <label className="model-picker-option model-picker-token-input">
              Council seats
              <input
                type="number"
                min="1"
                placeholder="12000"
                value={councilMaxTokens}
                onChange={(e) => setCouncilMaxTokens(e.target.value)}
              />
            </label>
            <label className="model-picker-option model-picker-token-input">
              Chairman
              <input
                type="number"
                min="1"
                placeholder="16000"
                value={chairmanMaxTokens}
                onChange={(e) => setChairmanMaxTokens(e.target.value)}
              />
            </label>
            <div className="model-picker-token-note">
              No provider accepts a literal "unlimited" value — this overrides the
              finite per-request cap. Higher values cost more per query and can
              400 if above a model's real max-output window.
            </div>
          </div>
          <div className="run-settings">
            <button
              type="button"
              className="run-settings-toggle"
              onClick={() => setShowRunSettings((v) => !v)}
              aria-expanded={showRunSettings}
            >
              {showRunSettings ? '▾' : '▸'} Token and reasoning limits
            </button>
            {showRunSettings && (
              <div className="run-settings-body">
                {SETTING_FIELDS.map((f) => (
                  <label key={f.key} className="run-settings-field">
                    <span className="run-settings-label">{f.label}</span>
                    {REASONING_KEYS.includes(f.key) ? (
                      <select
                        value={runSettings[f.key]}
                        onChange={(e) => setRunSettings((s) => ({ ...s, [f.key]: e.target.value }))}
                      >
                        {REASONING_OPTIONS.map((o) => (
                          <option key={o} value={o}>{o}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type="number"
                        min="1000"
                        step="1000"
                        value={runSettings[f.key]}
                        onChange={(e) => setRunSettings((s) => ({ ...s, [f.key]: e.target.value }))}
                      />
                    )}
                    <span className="run-settings-help">{f.help}</span>
                  </label>
                ))}
                <button
                  type="button"
                  className="run-settings-reset"
                  onClick={() => setRunSettings({ ...DEFAULT_RUN_SETTINGS })}
                >
                  Reset to defaults
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );

  if (!conversation) {
    return (
      <div className="chat-interface">
        {topbar}
        <div className="empty-state">
          <h2>Welcome to LLM Council</h2>
          <p>Create a new conversation to get started</p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-interface">
      {topbar}

      <div className="messages-container" ref={messagesContainerRef}>
        {conversation.messages.length === 0 ? (
          <div className="empty-state">
            <h2>Start a conversation</h2>
            <p>Ask a question to consult the LLM Council</p>
          </div>
        ) : (
          conversation.messages.map((msg, index) => (
            <div key={index} className="message-group">
              {msg.role === 'user' ? (
                <div className="user-message">
                  <div className="message-label">You</div>
                  <div className="message-content">
                    <div className="markdown-content">
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="assistant-message">
                  <div className="message-label">LLM Council</div>

                  {msg.error && (
                    <div className="stage-loading" style={{ color: '#c0392b' }}>
                      <span>⚠ {msg.error}</span>
                    </div>
                  )}

                  {/* Only a message reloaded from storage carries this. */}
                  {msg.incomplete && (
                    <div className="stage-loading" style={{ color: '#c0392b' }}>
                      <span>⚠ This run has not finished. These are the stages saved so far; if it was interrupted, the rest will not arrive.</span>
                    </div>
                  )}

                  {/* Stage 1 */}
                  {msg.loading?.stage1 && (
                    <div className="stage-loading">
                      <div className="spinner"></div>
                      <span>Running Stage 1: Collecting individual responses...</span>
                      <ProgressBar done={msg.progress?.[1]?.done} total={msg.progress?.[1]?.total} unit="seats answered" />
                    </div>
                  )}
                  {msg.stage1 && <Stage1 responses={msg.stage1} />}

                  {/* Stage 2 */}
                  {msg.loading?.stage2 && (
                    <div className="stage-loading">
                      <div className="spinner"></div>
                      <span>Running Stage 2: Peer rankings...</span>
                      <ProgressBar done={msg.progress?.[2]?.done} total={msg.progress?.[2]?.total} unit="seats ranked" />
                    </div>
                  )}
                  {msg.stage2 && (
                    <Stage2
                      rankings={msg.stage2}
                      labelToModel={msg.metadata?.label_to_model}
                      aggregateRankings={msg.metadata?.aggregate_rankings}
                    />
                  )}

                  {/* Stage 3 */}
                  {msg.loading?.stage3 && (
                    <div className="stage-loading">
                      <div className="spinner"></div>
                      <span>Running Stage 3: Final synthesis...</span>
                      <ProgressBar done={0} total={1} unit="chairman writing" />
                    </div>
                  )}
                  {msg.stage3 && <Stage3 finalResponse={msg.stage3} />}

                  {(msg.stage3 || msg.incomplete) && (
                    <button
                      type="button"
                      className="download-report-button"
                      onClick={() => downloadReport(msg, conversation.messages[index - 1]?.content)}
                    >
                      ⬇ Download report (.md)
                    </button>
                  )}

                  {/* Real (not estimated) cost — computed from actual token usage
                      the instant Stage 3 finishes, not the pre-send worst-case
                      guess from the Estimate button. The "calculating" gap only
                      applies to the message currently streaming in — older,
                      already-loaded messages either have actual_cost persisted
                      or predate this feature entirely (nothing to wait for). */}
                  {msg.stage3 && !msg.actual_cost && isLoading && index === conversation.messages.length - 1 && (
                    <div className="actual-cost-banner actual-cost-pending">Calculating actual cost…</div>
                  )}
                  {msg.actual_cost && (
                    <div className="actual-cost-banner">
                      Actual cost: ${msg.actual_cost.actual_cost_usd.toFixed(4)}
                      {msg.actual_cost.actual_cost_usd === 0 && ' (all seats served free / NVIDIA)'}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))
        )}

        {isLoading && (
          <div className="loading-indicator">
            <div className="spinner"></div>
            <span>Consulting the council...</span>
            <button
              type="button"
              className="stop-button"
              onClick={onStopMessage}
              title="Cancel this run — stops the backend from making further model calls too"
            >
              Stop
            </button>
          </div>
        )}

      </div>

      {conversation.messages.length > 0 && !isLoading && (
        <div className="run-finished-bar">
          <button type="button" className="send-button" onClick={onNewConversation}>
            + New conversation
          </button>
        </div>
      )}

      {conversation.messages.length === 0 && (
        <form className="input-form-wrapper" onSubmit={handleSubmit}>
          {attachments.length > 0 && (
            <div className="attachment-chips">
              {attachments.map((a) => (
                <span key={a.name} className={`attachment-chip${a.uploading ? ' attachment-chip-uploading' : ''}`}>
                  {a.name}
                  {a.uploading && <span className="attachment-chip-status"> — extracting…</span>}
                  {!a.uploading && (
                    <button
                      type="button"
                      className={`attachment-chip-prompt${a.promptFile ? ' attachment-chip-prompt-on' : ''}`}
                      onClick={() => togglePromptFile(a.name)}
                      disabled={isLoading}
                      title="Mark this file as the instructions the council must follow"
                    >
                      {a.promptFile ? 'PROMPT FILE' : 'use as prompt'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="attachment-chip-remove"
                    onClick={() => removeAttachment(a.name)}
                    disabled={isLoading}
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}
          {(() => {
            const extracted = attachments.filter((a) => a.kind === 'extracted');
            // Every attachment is sent to the seats, plain-text ones too.
            const extractedChars = attachments.reduce((n, a) => n + (a.textChars || a.content?.length || 0), 0);
            const cut = extracted.filter((a) => attachmentCutOff(a.textChars || 0, runSettings.max_office_extract_chars, a.truncated));
            const seatsCap = seatsCapTokens(selectedSeats.length, runSettings.stage1_max_tokens);
            return (
              <div className="run-estimate">
                <div>
                  Estimated input per seat: about {estimateInputTokens(extractedChars, input.length).toLocaleString()} tokens
                  {' '}(attached chars + prompt chars) / 3.6
                </div>
                <div>Largest possible output per seat = {runSettings.stage1_max_tokens || 'server default'} tokens</div>
                {selectedSeats.length > 0 && seatsCap !== null && (
                  <div>Seats x cap = {selectedSeats.length} x {runSettings.stage1_max_tokens} = {seatsCap.toLocaleString()} tokens</div>
                )}
                {cut.map((a) => (
                  <div key={a.name} className="cost-estimate-error">
                    {a.name} is longer than the {runSettings.max_office_extract_chars}-character limit, so the end of it was cut off. Raise "Attachment extract chars" and attach it again.
                  </div>
                ))}
              </div>
            );
          })()}
          {preflight && (
            <div className="preflight-panel">
              {preflight.error ? (
                <div className="cost-estimate-error">Preflight could not run: {preflight.error}</div>
              ) : (
                <>
                  {!preflight.ok && <div className="cost-estimate-error">{preflight.message}</div>}
                  {preflight.warnings?.map((w) => (
                    <div key={w} className="cost-estimate-note">{w}</div>
                  ))}
                  <table className="preflight-table">
                    <thead>
                      <tr><th>File</th><th>Bytes</th><th>SHA-256</th><th>Text chars</th><th>Status</th><th>Reason</th></tr>
                    </thead>
                    <tbody>
                      {preflight.rows.map((r) => (
                        <tr key={r.name}>
                          <td>{r.name}</td>
                          <td>{r.bytes ?? '?'}</td>
                          <td title={r.sha256 || r.text_sha256 || ''}>{(r.sha256 || r.text_sha256 || '').slice(0, 12) || '?'}…</td>
                          <td>{r.text_chars ?? '-'}</td>
                          <td>{r.status}</td>
                          <td>{r.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {preflight.typed_prompt_chars === 0 && (
                    <div className="cost-estimate-note">Nothing typed: the prompt reaches the seats only through the attached file(s).</div>
                  )}
                </>
              )}
            </div>
          )}
          <div className="input-form">
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              multiple
              style={{ display: 'none' }}
            />
            <button
              type="button"
              className="attach-button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isLoading}
              title="Attach file(s)"
            >
              📎
            </button>
            <textarea
              className="message-input"
              placeholder="Ask your question... (Shift+Enter for new line, Enter to send)"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading}
              rows={3}
            />
            <button
              type="button"
              className="estimate-button"
              onClick={handleEstimateCost}
              disabled={(!input.trim() && attachments.length === 0) || isLoading || estimating || attachmentsUploading || !ready}
              title="Estimate worst-case cost before sending"
            >
              {estimating ? '…' : '💲 Estimate'}
            </button>
            <button
              type="submit"
              className="send-button"
              disabled={(!input.trim() && attachments.length === 0) || isLoading || attachmentsUploading || !ready}
            >
              Send
            </button>
          </div>

          {!ready && (
            <div className="cost-estimate-row">
              <span className="cost-estimate-error">No models selected</span>
            </div>
          )}

          {costEstimate && (
            <div className="cost-estimate-row">
              {costEstimate.error ? (
                <span className="cost-estimate-error">{costEstimate.message || 'Could not estimate cost.'}</span>
              ) : (
                <>
                  <span className="cost-estimate-total">
                    Estimated max cost: ${costEstimate.estimated_cost_usd.toFixed(4)}
                  </span>
                  {costEstimate.priced_for && (
                    <span className="cost-estimate-note">Priced for: {costEstimate.priced_for}</span>
                  )}
                  {estimateRows(costEstimate).length > 0 && (
                    <table className="preflight-table">
                      <thead>
                        <tr><th>Role</th><th>Model</th><th>Input</th><th>Max output</th></tr>
                      </thead>
                      <tbody>
                        {estimateRows(costEstimate).map((r) => (
                          <tr key={`${r.role}-${r.model}`}>
                            <td>{r.role}</td><td>{r.model}</td><td>{r.input}</td><td>{r.output}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                  {costEstimate.caps && (
                    <span className="cost-estimate-note">
                      Caps: stage 1 {costEstimate.caps.stage1_max_tokens}, stage 2 {costEstimate.caps.stage2_max_tokens}
                      {costEstimate.includes_stage2 ? ' (included)' : ' (not included)'}, chairman {costEstimate.caps.chairman_max_tokens}
                      {costEstimate.reasoning && ` · reasoning: stage 1 ${costEstimate.reasoning.stage1}, chairman ${costEstimate.reasoning.chairman}`}
                    </span>
                  )}
                  <span className="cost-estimate-note">{costEstimate.note}</span>
                  {costEstimate.web_search && (
                    <span className="cost-estimate-note">
                      Web search: {costEstimate.web_search.enabled ? 'ON' : 'off'} ({costEstimate.web_search.reason})
                    </span>
                  )}
                  {attachments.filter((a) => a.content !== null).map((a) => (
                    <span key={a.name} className="cost-estimate-note">
                      {a.name}: {a.kind === 'extracted' ? 'text extracted' : 'read as plain text'}, {a.content.length.toLocaleString()} chars
                    </span>
                  ))}
                </>
              )}
            </div>
          )}
        </form>
      )}
    </div>
  );
}
