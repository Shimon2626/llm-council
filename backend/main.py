"""FastAPI backend for LLM Council."""

from fastapi import FastAPI, HTTPException, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator
from typing import List, Dict, Any, Optional
import os
import uuid
import json
import asyncio
import io
import re
import zipfile
import xml.etree.ElementTree as ET

from .web_search import resolve_web_search
from . import storage
from . import config
from . import pricing
from . import openrouter_catalog
from .preflight import build_preflight, refusal_message, run_record
from .run_settings import resolve_settings, parse_int, parse_reasoning, clamp, HARD_MAX_CHARS
from .council import run_full_council, generate_conversation_title, stage1_collect_responses, stage2_collect_rankings, stage3_synthesize_final, calculate_aggregate_rankings

# Zip-upload extraction limits (backend/main.py's /api/extract-zip).
# MAX_ZIP_ENTRY_BYTES: skip any single file over this size within the zip.
# MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES: zip-bomb guard — a tiny compressed file
# can declare a huge uncompressed size; stop reading further entries once
# the running total crosses this, before actually decompressing them.
# MAX_ZIP_FILES: stop after this many entries regardless of size.
# MAX_ZIP_EXTRACT_CHARS: final truncation of the concatenated text, sized
# to match this app's other attachment-as-context use (message input file
# attach, same order of magnitude as a few normal text-file attachments).
MAX_ZIP_ENTRY_BYTES = 2 * 1024 * 1024
MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_ZIP_FILES = 200
MAX_ZIP_EXTRACT_CHARS = 100_000

# Same truncation scale as the zip path, for the same reason (bounding how
# much attachment text rides along into the council prompt).
MAX_DOCX_EXTRACT_CHARS = 100_000

# A .docx is a zip of XML parts; this is the WordprocessingML namespace its
# text lives under (word/document.xml's <w:p> paragraphs / <w:t> runs).
DOCX_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Raised 2026-11-25: the T6 formulas workbook extracts to ~170k chars. The old
# 100k cap cut it mid row 38 and dropped the "Read me" sheet.
MAX_OFFICE_EXTRACT_CHARS = int(os.getenv("COUNCIL_MAX_OFFICE_EXTRACT_CHARS", "400000"))
XLSX_MAIN_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PPTX_DRAWING_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


class ClientStopped(Exception):
    """Raised when the browser side (Stop button or tab close) has gone
    away — lets send_message_stream bail out without doing more paid
    model calls for a run nobody is waiting on anymore."""


class StageProgress(dict):
    """Seats finished / asked so far in a stage, yielded by _run_with_heartbeat."""


async def _run_with_heartbeat(coro, request: Request, heartbeat_interval: float = 15.0, poll_interval: float = 2.0,
                              progress: Optional[dict] = None):
    """Await `coro`, yielding None periodically while it's still pending so
    the SSE stream keeps sending bytes (see the module docstring note on
    why: a silent stage that takes minutes was getting dropped mid-run),
    then yields the result.

    Also polls `request.is_disconnected()` every `poll_interval` seconds
    (independent of the heartbeat cadence, so Stop is responsive) and
    raises ClientStopped if the client is gone — cancelling `coro` so a
    Stop-button click actually stops further (paid) model calls instead
    of just closing the browser's end of the connection.
    """
    task = asyncio.ensure_future(coro)
    elapsed_since_heartbeat = 0.0
    last_progress = None
    try:
        while not task.done():
            if await request.is_disconnected():
                raise ClientStopped()
            done, _ = await asyncio.wait({task}, timeout=poll_interval)
            if progress is not None and progress != last_progress:
                last_progress = dict(progress)
                yield StageProgress(last_progress)
            if done:
                break
            elapsed_since_heartbeat += poll_interval
            if elapsed_since_heartbeat >= heartbeat_interval:
                elapsed_since_heartbeat = 0.0
                yield None
        yield task.result()
    finally:
        if not task.done():
            task.cancel()


app = FastAPI(title="LLM Council API")

# CORS: localhost for development; extra origins (e.g. a hosted hostname) via
# the COUNCIL_CORS_ORIGINS env var, comma-separated. A same-origin hosted
# deployment (nginx serving the UI and proxying /api) needs none.
_cors_origins = ["http://localhost:5173", "http://localhost:3000"] + [
    o.strip() for o in os.getenv("COUNCIL_CORS_ORIGINS", "").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _reject_binary_content(value: str) -> str:
    """Refuse a query whose text is really decoded binary (an attached
    .xlsx/.pdf/etc. read as text) before any paid model call is made."""
    sample = value[:200_000]
    if "\x00" in sample or sample.count("\ufffd") > 20:
        raise ValueError(
            "Query contains binary file data (an attachment was read as text). "
            "Remove the attachment, or attach a supported type (.docx, .xlsx, .pptx, .zip, text/CSV)."
        )
    return value


class CreateConversationRequest(BaseModel):
    """Request to create a new conversation."""
    pass


class _ContentRequest(BaseModel):
    content: str
    attachment_meta: Optional[List[Dict[str, Any]]] = None

    @field_validator("content")
    @classmethod
    def _content_not_binary(cls, v: str) -> str:
        return _reject_binary_content(v)


class _RunOverrides(BaseModel):
    """Per-run caps, reasoning and web mode: shared by a run and its cost estimate
    so the estimate prices exactly what a run would use."""

    # Optional per-request completion token cap overrides. If omitted, falls
    # back to openrouter.DEFAULT_MAX_TOKENS / CHAIRMAN_MAX_TOKENS (themselves
    # .env-configurable). No provider accepts a literal "unlimited" value.
    council_max_tokens: Optional[int] = None
    chairman_max_tokens: Optional[int] = None
    # "auto" (default), "on" or "off" - see backend/web_search.py
    web_search: Optional[str] = None
    # Optional per-run overrides (absent/null = env default). Parsed and clamped
    # by backend/run_settings.py; a non-integer is a 422 with a clear message.
    stage1_max_tokens: Optional[Any] = None
    retry_max_tokens_ceiling: Optional[Any] = None
    stage1_reasoning_effort: Optional[Any] = None
    chairman_reasoning_effort: Optional[Any] = None
    stage2_max_tokens: Optional[Any] = None
    max_office_extract_chars: Optional[Any] = None

    @field_validator("council_max_tokens", "chairman_max_tokens", mode="before")
    @classmethod
    def _legacy_tokens_whole(cls, v, info):
        return parse_int(v, info.field_name)

    @field_validator("stage1_max_tokens", "retry_max_tokens_ceiling", "stage2_max_tokens",
                     "max_office_extract_chars", mode="before")
    @classmethod
    def _override_whole_number(cls, v, info):
        return parse_int(v, info.field_name)

    @field_validator("stage1_reasoning_effort", "chairman_reasoning_effort", mode="before")
    @classmethod
    def _override_reasoning(cls, v, info):
        return parse_reasoning(v, info.field_name)

    def effective_settings(self) -> Dict[str, Any]:
        return resolve_settings(
            stage1_max_tokens=self.stage1_max_tokens,
            retry_max_tokens_ceiling=self.retry_max_tokens_ceiling,
            stage1_reasoning_effort=self.stage1_reasoning_effort,
            chairman_reasoning_effort=self.chairman_reasoning_effort,
            stage2_max_tokens=self.stage2_max_tokens,
            chairman_max_tokens=self.chairman_max_tokens,
            max_office_extract_chars=self.max_office_extract_chars,
            legacy_council_max_tokens=self.council_max_tokens,
            extract_default=MAX_OFFICE_EXTRACT_CHARS,
        )


class SendMessageRequest(_ContentRequest, _RunOverrides):
    """Request to send a message in a conversation."""

    # Optional per-request overrides — each a single-provider spec like
    # {"nvidia": "meta/llama-3.1-70b-instruct"} or {"openrouter": "openai/gpt-5.1"}.
    # If omitted, falls back to config.COUNCIL_MODELS / config.CHAIRMAN_MODEL.
    council_models: Optional[List[Dict[str, str]]] = None
    chairman_model: Optional[Dict[str, str]] = None



class EstimateCostRequest(_ContentRequest, _RunOverrides):
    """Request to estimate the cost of a council run before sending it."""

    council_models: Optional[List[Dict[str, str]]] = None
    chairman_model: Optional[Dict[str, str]] = None


class PreflightRequest(_ContentRequest):
    """The message as the UI would send it, plus what only the browser knows
    about each file it was given (size, SHA-256, and files it refused)."""

    files: Optional[List[Dict[str, Any]]] = None


class SaveApiKeysRequest(BaseModel):
    """Request from the Setup modal to save one or both provider API keys.
    Either field may be omitted/blank — an omitted key's existing .env
    value is left untouched (see config.update_api_keys)."""
    nvidia_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None


class AddCustomModelRequest(BaseModel):
    """Request to permanently add a custom-typed model slug to the picker."""
    provider: str
    model: str


class ConversationMetadata(BaseModel):
    """Conversation metadata for list view."""
    id: str
    created_at: str
    title: str
    message_count: int


class Conversation(BaseModel):
    """Full conversation with all messages."""
    id: str
    created_at: str
    title: str
    messages: List[Dict[str, Any]]


@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "LLM Council API"}


@app.post("/api/extract-zip")
async def extract_zip(file: UploadFile = File(...)):
    """Extracts readable text from every text file inside an uploaded
    .zip, concatenated with per-file headers, for the frontend's file-
    attach button to use as council-query context. Binary files (can't
    decode as UTF-8), oversized individual entries, and anything past the
    zip-bomb guard are skipped and reported back, not silently dropped."""
    raw = await file.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail=f"{file.filename!r} is not a valid zip file")

    parts = []
    skipped_binary = []
    skipped_oversized = []
    total_uncompressed = 0
    files_extracted = 0

    for info in zf.infolist():
        if info.is_dir():
            continue
        if files_extracted >= MAX_ZIP_FILES:
            break
        if info.file_size > MAX_ZIP_ENTRY_BYTES:
            skipped_oversized.append(info.filename)
            continue

        total_uncompressed += info.file_size
        if total_uncompressed > MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES:
            break  # zip-bomb guard — stop reading further entries entirely

        try:
            text = zf.read(info.filename).decode("utf-8")
        except Exception:
            skipped_binary.append(info.filename)
            continue

        files_extracted += 1
        parts.append(f"--- {info.filename} ---\n{text}")

    extracted_text = "\n\n".join(parts)
    truncated = len(extracted_text) > MAX_ZIP_EXTRACT_CHARS
    if truncated:
        extracted_text = extracted_text[:MAX_ZIP_EXTRACT_CHARS]

    return {
        "extracted_text": extracted_text,
        "files_extracted": files_extracted,
        "files_skipped_binary": skipped_binary,
        "files_skipped_oversized": skipped_oversized,
        "truncated": truncated,
    }


@app.post("/api/extract-docx")
async def extract_docx(file: UploadFile = File(...)):
    """Extracts readable text from an uploaded .docx for the frontend's
    file-attach button, by reading word/document.xml directly out of the
    docx's zip container — a .docx is a zip of XML parts, so this needs no
    extra dependency, same approach as /api/extract-zip above.

    Without this, a .docx attachment fell through to the frontend's
    generic FileReader.readAsText path, which reads the raw zip bytes as
    if they were text — the council would receive garbage binary content
    instead of the document, silently."""
    raw = await file.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
        xml_bytes = zf.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError):
        raise HTTPException(status_code=400, detail=f"{file.filename!r} is not a valid .docx file")

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        raise HTTPException(status_code=400, detail=f"Could not parse {file.filename!r} as a Word document")

    paragraphs = [
        "".join(run.text or "" for run in p.iter(f"{DOCX_WORD_NS}t"))
        for p in root.iter(f"{DOCX_WORD_NS}p")
    ]
    extracted_text = "\n".join(paragraphs)

    truncated = len(extracted_text) > MAX_DOCX_EXTRACT_CHARS
    if truncated:
        extracted_text = extracted_text[:MAX_DOCX_EXTRACT_CHARS]

    return {
        "extracted_text": extracted_text,
        "truncated": truncated,
    }


MAX_OFFICE_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_OFFICE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
OFFICE_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _read_xml(zf: zipfile.ZipFile, name: str):
    data = zf.read(name)
    if b"<!ENTITY" in data:  # entity-expansion guard; real Office XML never declares entities
        raise ValueError("DTD entities are not allowed")
    return ET.fromstring(data)


def _xlsx_sheets(zf: zipfile.ZipFile, names: set):
    """(sheet name, part path) in workbook order, resolved through workbook.xml.rels."""
    if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
        targets = {
            r.get("Id"): r.get("Target", "").lstrip("/")
            for r in _read_xml(zf, "xl/_rels/workbook.xml.rels")
        }
        out = []
        for sh in _read_xml(zf, "xl/workbook.xml").iter(f"{XLSX_MAIN_NS}sheet"):
            target = targets.get(sh.get(f"{OFFICE_REL_NS}id"), "")
            path = target if target.startswith("xl/") else f"xl/{target}"
            if path in names:
                out.append((sh.get("name", path), path))
        if out:
            return out
    files = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=_natural_key)
    return [(f, f) for f in files]


def _xlsx_to_text(zf: zipfile.ZipFile, names: set, cap: int = MAX_OFFICE_EXTRACT_CHARS) -> str:
    """Sheet-by-sheet tab-separated text from an .xlsx's XML parts."""
    shared = []
    if "xl/sharedStrings.xml" in names:
        for si in _read_xml(zf, "xl/sharedStrings.xml").iter(f"{XLSX_MAIN_NS}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{XLSX_MAIN_NS}t")))

    parts, total = [], 0
    for sheet_name, path in _xlsx_sheets(zf, names):
        rows = []
        for row in _read_xml(zf, path).iter(f"{XLSX_MAIN_NS}row"):
            cells = []
            for c in row.iter(f"{XLSX_MAIN_NS}c"):
                v = c.find(f"{XLSX_MAIN_NS}v")
                if c.get("t") == "s" and v is not None and v.text is not None:
                    i = int(v.text)
                    cells.append(shared[i] if i < len(shared) else "")
                elif c.get("t") == "inlineStr":
                    cells.append("".join(t.text or "" for t in c.iter(f"{XLSX_MAIN_NS}t")))
                else:
                    cells.append(v.text if v is not None and v.text is not None else "")
            if any(cells):
                line = "\t".join(cells)
                rows.append(line)
                total += len(line)
            if total > cap:
                break
        parts.append(f"--- Sheet: {sheet_name} ---\n" + "\n".join(rows))
        if total > cap:
            break
    return "\n\n".join(parts)


def _pptx_to_text(zf: zipfile.ZipFile, names: set, cap: int = MAX_OFFICE_EXTRACT_CHARS) -> str:
    """Slide-by-slide text from a .pptx's XML parts."""
    slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=_natural_key)
    parts, total = [], 0
    for fname in slides:
        n = int(re.search(r"slide(\d+)\.xml", fname).group(1))
        paras = [
            "".join(t.text or "" for t in p.iter(f"{PPTX_DRAWING_NS}t"))
            for p in _read_xml(zf, fname).iter(f"{PPTX_DRAWING_NS}p")
        ]
        body = "\n".join(p for p in paras if p)
        parts.append(f"--- Slide {n} ---\n{body}")
        total += len(body)
        if total > cap:
            break
    return "\n\n".join(parts)


def _extract_office_text(raw: bytes, filename: str, cap: int = MAX_OFFICE_EXTRACT_CHARS) -> str:
    """Blocking zip/XML work, run via asyncio.to_thread. Raises ValueError for a bad or oversized file."""
    lower = filename.lower()
    if not lower.endswith((".xlsx", ".pptx")):
        raise ValueError(f"{filename!r} is not an .xlsx or .pptx file")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
        if sum(i.file_size for i in zf.infolist()) > MAX_OFFICE_UNCOMPRESSED_BYTES:
            raise ValueError(f"{filename!r} expands to more than {MAX_OFFICE_UNCOMPRESSED_BYTES // (1024 * 1024)} MB")
        names = set(zf.namelist())
        return _xlsx_to_text(zf, names, cap) if lower.endswith(".xlsx") else _pptx_to_text(zf, names, cap)
    except (zipfile.BadZipFile, KeyError, ET.ParseError):
        raise ValueError(f"Could not read {filename!r} as an Office file")


@app.post("/api/extract-office")
async def extract_office(file: UploadFile = File(...), max_chars: Optional[str] = None):
    """Extracts readable text from an uploaded .xlsx or .pptx (zip of XML
    parts, stdlib only). Same reason as /api/extract-docx: readAsText on
    these returns raw zip bytes, which reached the council as garbage."""
    try:
        asked = parse_int(max_chars, "max_chars")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    cap = clamp(asked, HARD_MAX_CHARS) if asked is not None else MAX_OFFICE_EXTRACT_CHARS
    raw = await file.read()
    if len(raw) > MAX_OFFICE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{file.filename!r} is larger than {MAX_OFFICE_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        text = await asyncio.to_thread(_extract_office_text, raw, file.filename or "", cap)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    truncated = len(text) > cap
    return {"extracted_text": text[:cap], "truncated": truncated, "cap": cap}


@app.get("/api/config/status")
async def get_config_status():
    """Whether each provider's API key is currently configured — booleans
    only, for the Setup button. Key values themselves are never sent to
    the frontend, only written to (via /api/config/keys, below)."""
    return config.key_status()


@app.post("/api/config/keys")
async def save_api_keys(request: SaveApiKeysRequest):
    """Saves one or both API keys from the Setup modal, writes them to
    .env, and reloads them into this process immediately — no backend
    restart needed before the next council call picks them up."""
    return config.update_api_keys(request.nvidia_api_key, request.openrouter_api_key)


@app.get("/api/models")
async def list_available_models():
    """List selectable models per provider, for the model-picker UI —
    curated AVAILABLE_MODELS plus any permanently-added custom slugs."""
    return config.get_available_models()


@app.post("/api/models/custom")
async def add_custom_model(request: AddCustomModelRequest):
    """Permanently adds a custom-typed model slug (from the model picker's
    free-typed 'Add' field) so it shows up as a normal option in every
    future session instead of needing to be retyped each time. The
    frontend has already validated the slug against the live OpenRouter
    catalog before calling this — this endpoint just persists it."""
    try:
        return config.add_custom_model(request.provider, request.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/openrouter/models")
async def list_openrouter_catalog():
    """Full live OpenRouter model catalog (cached 10min), used to validate a
    free-typed custom model slug before it's added as a seat — not for
    rendering as a checkbox list (that's config.AVAILABLE_MODELS)."""
    try:
        ids = await openrouter_catalog.get_openrouter_model_ids()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch OpenRouter catalog: {e}")
    return {"models": ids}


@app.post("/api/preflight")
async def preflight(request: PreflightRequest):
    """Table of every attachment (name, bytes, SHA-256, accepted/skipped and why)
    and the files the prompt's MANIFEST names that are not attached."""
    result = build_preflight(request.content, request.files)
    if not result["ok"]:
        result["message"] = refusal_message(result)
    return result


def _refuse_if_manifest_mismatch(content: str) -> None:
    """Stop before any seat is called when the attachments and the prompt's
    MANIFEST differ: a listed file is absent (a silent gap made 7 of 8 seats
    review without it), or an unlisted file would be sent to outside models."""
    result = build_preflight(content)
    if not result["ok"]:
        raise HTTPException(status_code=422, detail=refusal_message(result))


@app.post("/api/estimate-cost")
async def estimate_cost(request: EstimateCostRequest):
    """Estimate the worst-case USD cost of running this query through the
    council, before actually sending it. NVIDIA seats are $0."""
    council_models = request.council_models or config.COUNCIL_MODELS
    chairman_model = request.chairman_model or config.CHAIRMAN_MODEL
    web = resolve_web_search(request.web_search, request.content)
    if not council_models or not chairman_model:
        raise HTTPException(status_code=422, detail="No models selected")
    settings = request.effective_settings()
    explicit = bool(request.council_models and request.chairman_model)
    label = (f"selected council ({len(council_models)} seats + chairman)" if explicit
             else f"default council ({len(council_models)} seats + chairman)")
    result = await pricing.estimate_cost(
        request.content, council_models, chairman_model, web["enabled"],
        stage1_max_tokens=settings["stage1_max_tokens"],
        stage2_max_tokens=settings["stage2_max_tokens"],
        chairman_max_tokens=settings["chairman_max_tokens"],
        stage1_reasoning_effort=settings["stage1_reasoning_effort"],
        chairman_reasoning_effort=settings["chairman_reasoning_effort"],
        priced_for=label,
    )
    result["web_search"] = web
    return result


@app.get("/api/conversations", response_model=List[ConversationMetadata])
async def list_conversations():
    """List all conversations (metadata only)."""
    return storage.list_conversations()


@app.post("/api/conversations", response_model=Conversation)
async def create_conversation(request: CreateConversationRequest):
    """Create a new conversation."""
    conversation_id = str(uuid.uuid4())
    conversation = storage.create_conversation(conversation_id)
    return conversation


@app.get("/api/conversations/{conversation_id}", response_model=Conversation)
async def get_conversation(conversation_id: str):
    """Get a specific conversation with all its messages."""
    conversation = storage.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.post("/api/conversations/{conversation_id}/message")
async def send_message(conversation_id: str, request: SendMessageRequest):
    """
    Send a message and run the 3-stage council process.
    Returns the complete response with all stages.
    """
    # Check if conversation exists
    conversation = storage.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    _refuse_if_manifest_mismatch(request.content)

    # Check if this is the first message
    is_first_message = len(conversation["messages"]) == 0

    # Add user message
    storage.add_user_message(conversation_id, request.content)

    # If this is the first message, generate a title
    if is_first_message:
        title = await generate_conversation_title(request.content)
        storage.update_conversation_title(conversation_id, title)

    # Run the 3-stage council process
    settings = request.effective_settings()
    stage1_results, stage2_results, stage3_result, metadata = await run_full_council(
        request.content, request.council_models, request.chairman_model,
        settings["stage1_max_tokens"], settings["chairman_max_tokens"],
        resolve_web_search(request.web_search, request.content)["enabled"],
        stage2_max_tokens=settings["stage2_max_tokens"],
        retry_ceiling=settings["retry_max_tokens_ceiling"],
        stage1_reasoning_effort=settings["stage1_reasoning_effort"],
        chairman_reasoning_effort=settings["chairman_reasoning_effort"],
    )

    metadata["run_record"] = run_record(request.content, resolve_web_search(request.web_search, request.content), settings, request.attachment_meta)

    # Add assistant message with all stages
    storage.add_assistant_message(
        conversation_id,
        stage1_results,
        stage2_results,
        stage3_result,
        metadata.get("actual_cost"),
        metadata or None
    )

    # Return the complete response with metadata
    return {
        "stage1": stage1_results,
        "stage2": stage2_results,
        "stage3": stage3_result,
        "metadata": metadata
    }


@app.post("/api/conversations/{conversation_id}/message/stream")
async def send_message_stream(conversation_id: str, body: SendMessageRequest, http_request: Request):
    """
    Send a message and stream the 3-stage council process.
    Returns Server-Sent Events as each stage completes.
    """
    # Check if conversation exists
    conversation = storage.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    _refuse_if_manifest_mismatch(body.content)

    # Check if this is the first message
    is_first_message = len(conversation["messages"]) == 0

    async def event_generator():
        try:
            # Add user message
            storage.add_user_message(conversation_id, body.content)

            # Start title generation in parallel (don't await yet)
            title_task = None
            if is_first_message:
                title_task = asyncio.create_task(generate_conversation_title(body.content))

            # Real per-response token usage accumulates here across all 3
            # stages, so the actual (not estimated) cost can be computed the
            # moment stage 3 finishes — see the cost_complete event below.
            cost_log = []
            web = resolve_web_search(body.web_search, body.content)
            settings = body.effective_settings()

            # Stage 1: Collect responses
            yield f"data: {json.dumps({'type': 'stage1_start', 'web_search': web})}\n\n"
            stage1_results = None
            progress1 = {"done": 0, "total": 0}
            async for item in _run_with_heartbeat(stage1_collect_responses(body.content, body.council_models, settings["stage1_max_tokens"], cost_log, web["enabled"], progress1, reasoning_effort=settings["stage1_reasoning_effort"], retry_ceiling=settings["retry_max_tokens_ceiling"]), http_request, progress=progress1):
                if item is None:
                    yield ": heartbeat\n\n"
                elif isinstance(item, StageProgress):
                    yield f"data: {json.dumps({'type': 'progress', 'stage': 1, **item})}\n\n"
                else:
                    stage1_results = item
            # Each stage is saved as it finishes, so a restart or dropped
            # connection keeps what has already been paid for.
            message_index = storage.add_assistant_message(
                conversation_id, stage1_results, None, None, incomplete=True,
                metadata={"run_record": run_record(body.content, web, settings, body.attachment_meta)}
            )
            yield f"data: {json.dumps({'type': 'stage1_complete', 'data': stage1_results})}\n\n"

            # Stage 2: Collect rankings
            yield f"data: {json.dumps({'type': 'stage2_start'})}\n\n"
            stage2_result_pair = None
            progress2 = {"done": 0, "total": 0}
            async for item in _run_with_heartbeat(stage2_collect_rankings(body.content, stage1_results, body.council_models, None, cost_log, progress2, stage2_max_tokens=settings["stage2_max_tokens"], retry_ceiling=settings["retry_max_tokens_ceiling"]), http_request, progress=progress2):
                if item is None:
                    yield ": heartbeat\n\n"
                elif isinstance(item, StageProgress):
                    yield f"data: {json.dumps({'type': 'progress', 'stage': 2, **item})}\n\n"
                else:
                    stage2_result_pair = item
            stage2_results, label_to_model = stage2_result_pair
            aggregate_rankings = calculate_aggregate_rankings(stage2_results, label_to_model)
            stage_metadata = {"label_to_model": label_to_model, "aggregate_rankings": aggregate_rankings, "run_record": run_record(body.content, web, settings, body.attachment_meta)}
            storage.add_assistant_message(
                conversation_id, stage1_results, stage2_results, None,
                metadata=stage_metadata, message_index=message_index, incomplete=True
            )
            yield f"data: {json.dumps({'type': 'stage2_complete', 'data': stage2_results, 'metadata': stage_metadata})}\n\n"

            # Stage 3: Synthesize final answer
            yield f"data: {json.dumps({'type': 'stage3_start'})}\n\n"
            stage3_result = None
            async for item in _run_with_heartbeat(stage3_synthesize_final(body.content, stage1_results, stage2_results, body.chairman_model, settings["chairman_max_tokens"], cost_log, web["enabled"], retry_ceiling=settings["retry_max_tokens_ceiling"], reasoning_effort=settings["chairman_reasoning_effort"]), http_request):
                if item is None:
                    yield ": heartbeat\n\n"
                else:
                    stage3_result = item
            # Saved before the cost lookup, which can fail or be cut off.
            storage.add_assistant_message(
                conversation_id, stage1_results, stage2_results, stage3_result,
                metadata=stage_metadata, message_index=message_index
            )
            yield f"data: {json.dumps({'type': 'stage3_complete', 'data': stage3_result})}\n\n"

            # Actual cost — real token usage from every response actually
            # received this run, not the pre-send worst-case estimate.
            actual_cost = await pricing.compute_actual_cost(cost_log)
            yield f"data: {json.dumps({'type': 'cost_complete', 'data': actual_cost})}\n\n"

            # Save before waiting on the title, so a dropped connection during
            # that wait cannot lose a finished (and already paid for) run.
            storage.add_assistant_message(
                conversation_id,
                stage1_results,
                stage2_results,
                stage3_result,
                actual_cost,
                stage_metadata,
                message_index=message_index
            )

            # Wait for title generation if it was started
            if title_task:
                title = None
                async for item in _run_with_heartbeat(title_task, http_request):
                    if item is None:
                        yield ": heartbeat\n\n"
                    else:
                        title = item
                storage.update_conversation_title(conversation_id, title)
                yield f"data: {json.dumps({'type': 'title_complete', 'data': {'title': title}})}\n\n"

            # Send completion event
            yield f"data: {json.dumps({'type': 'complete'})}\n\n"

        except ClientStopped:
            # Client already gone (Stop button or tab close) — nothing to
            # send, and the in-flight stage's task has been cancelled by
            # _run_with_heartbeat, so no further paid model calls happen.
            return

        except Exception as e:
            # Send error event
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


if __name__ == "__main__":
    import uvicorn
    # reload=True requires the app passed as an import string (not the `app`
    # object) — uvicorn's reloader runs in a subprocess and re-imports the
    # module on file changes; a direct object reference can't be re-imported.
    # reload_dirs scoped to backend/ only: this process's cwd is the repo
    # root (start.sh runs `uv run python -m backend.main` without cd'ing),
    # so an unscoped default reload watch would also pick up frontend/ and
    # data/conversations/*.json writes (every message) and reload on those.
    uvicorn.run(
        "backend.main:app",
        # Loopback by default: the API has no auth, so binding all interfaces
        # exposes it to the LAN (seen being probed 2026-11-03). Set
        # COUNCIL_HOST=0.0.0.0 only deliberately. Hosted: COUNCIL_RELOAD=0 too.
        host=os.getenv("COUNCIL_HOST", "127.0.0.1"),
        port=int(os.getenv("COUNCIL_PORT", "8001")),
        reload=os.getenv("COUNCIL_RELOAD", "1") == "1",
        reload_dirs=["backend"],
    )
