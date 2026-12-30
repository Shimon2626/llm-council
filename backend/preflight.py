"""Preflight for a council query: list every attachment, and stop when the
prompt's own MANIFEST names a file that is not attached.

A skipped attachment is never silent: the table shows each file with its size,
SHA-256, whether it was accepted, and why not when it was not.
"""
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

PROMPT_FILE_MARK = " [PROMPT FILE]"
_BLOCK_RE = re.compile(r"\*\*Attached file: ([^\n]*?)( \[PROMPT FILE\])?\*\*\n```\n([\s\S]*?)\n```")
_NAME_RE = re.compile(r"^[\w][\w .()\-]*\.(?:docx|txt|xlsx|xls|pptx|zip|csv|md|pdf|json|png|jpe?g)$", re.I)
_BYTES_RE = re.compile(r"^\d+$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$", re.I)
_HEADER_CELLS = {"file", "bytes", "sha-256", "sha256", "version", "name", "size"}
_HEADING_RE = re.compile(r"^\W*(?:\d+[.)][ \t]+)?manifest\W*$", re.I | re.M)
# "Document x_v3.docx" or "File: a.docx"; a bare space only before a name that cannot be the label's own words.
_LABEL_RE = re.compile(r"^(?:document|source check file|source file|file|attachment)(?::\s*|\s+(?=[^\s]*[_-][^\s]*$))", re.I)
_ITEM_RE = re.compile(r"^\d+[.)]\s+")
_NUMBERED_RE = re.compile(r"^(?:#+\s*)?\d+[.)]\s+\S")
_CONVERTED_RE = re.compile(r"(\.(?:docx|xlsx|pptx|pdf))\.(?:md|txt)$", re.I)
_VERSION_RE = re.compile(r"^v\d[\w.]*$", re.I)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_query(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    """(typed prompt, attachment blocks) from the message the UI builds."""
    typed = content.split("\n\n**Attached file:", 1)[0] if "**Attached file:" in content else content
    blocks = [{"name": m.group(1), "text": m.group(3), "prompt_file": bool(m.group(2))} for m in _BLOCK_RE.finditer(content)]
    return typed, blocks


def _listed_name(attached: str) -> str:
    """A text copy of a listed document (x.docx.md) counts as that document."""
    return _CONVERTED_RE.sub(r"\1", attached.lower())


def manifest_entries(text: str) -> List[Dict[str, Optional[str]]]:
    """Files listed under a MANIFEST heading. The table arrives as one cell per
    line (file, bytes, sha256, version, next file ...); reading stops at the
    first line that is not a table cell."""
    # A table arrives one cell per line or one tab-separated row per line.
    lines = [c.strip() for l in text.splitlines() for c in l.split("\t")]
    try:
        start = next(i for i, l in enumerate(lines) if _HEADING_RE.match(l))
    except StopIteration:
        return []
    entries: List[Dict[str, Optional[str]]] = []
    for line in lines[start + 1:]:
        if not line:
            continue
        line = _ITEM_RE.sub("", line)
        if line.lower() in _HEADER_CELLS:
            continue
        if _NAME_RE.match(line):
            entries.append({"name": line, "sha256": None})
        elif entries and _SHA_RE.match(line):
            entries[-1]["sha256"] = line.lower()
        elif _BYTES_RE.match(line) or _VERSION_RE.match(line):
            continue
        else:
            break
    return entries or _section_entries(lines, start)


def _section_entries(lines: List[str], start: int) -> List[Dict[str, Optional[str]]]:
    """A numbered "1. Manifest" section holding an item/value table: every file
    name up to the next numbered heading is listed."""
    if not _NUMBERED_RE.match(lines[start]):
        return []
    names: Dict[str, None] = {}
    for line in lines[start + 1:]:
        name = _LABEL_RE.sub("", _ITEM_RE.sub("", line))
        if _NAME_RE.match(name):
            names[name] = None
        elif _NUMBERED_RE.match(line):
            break
    return [{"name": n, "sha256": None} for n in names]


def _is_numbered(text: str) -> bool:
    return bool(_NUMBERED_RE.match(_HEADING_RE.search(text).group().strip()))


def _has_manifest(block: Dict[str, Any]) -> bool:
    """A numbered "3. Manifest" in an ordinary attached document is just a chapter."""
    found = _HEADING_RE.search(block["text"])
    return bool(found) and (block["prompt_file"] or not _is_numbered(block["text"]))


def _unlisted(typed: str, blocks: List[Dict[str, Any]]) -> Tuple[List[str], bool]:
    """(attachments that may not be sent, MANIFEST unreadable).

    A MANIFEST is also the full list of what may be sent. Only one source is
    trusted, so another attachment cannot authorise itself: the typed prompt,
    else the PROMPT FILE, else the single attachment that has a MANIFEST. A
    MANIFEST that cannot be read refuses the run instead of allowing everything."""
    if _HEADING_RE.search(typed) and (manifest_entries(typed) or not _is_numbered(typed)):
        source, own = typed, None
    else:
        carriers = [b for b in blocks if _has_manifest(b)]
        carriers = [b for b in carriers if b["prompt_file"]] or carriers
        if not carriers:
            return [], False
        if len(carriers) > 1:
            return [], True
        source, own = carriers[0]["text"], carriers[0]
    allowed = {_listed_name(e["name"]) for e in manifest_entries(source)}
    if not allowed:
        return [], True
    extra, used = [], set()
    for b in blocks:
        name = _listed_name(b["name"])
        if b is own or (b["prompt_file"] and own is None):
            continue
        if name not in allowed or name in used:
            extra.append(b["name"])
        used.add(name)
    return extra, False


def build_preflight(content: str, client_files: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Table of every attachment plus the missing-from-MANIFEST list.

    client_files: what the browser knows and the server cannot: per file
    {name, bytes, sha256, status, reason}. Files the browser refused (binary,
    extraction failed) arrive here with status "skipped" and a reason.
    """
    typed, blocks = split_query(content)
    client = {f["name"]: f for f in (client_files or []) if f.get("name")}
    rows: List[Dict[str, Any]] = []
    seen = set()
    for b in blocks:
        c = client.get(b["name"], {})
        rows.append({
            "name": b["name"], "bytes": c.get("bytes"), "sha256": c.get("sha256"),
            "text_chars": len(b["text"]), "text_sha256": sha256_text(b["text"]),
            "status": "accepted", "reason": "",
        })
        seen.add(b["name"])
    for name, c in client.items():
        if name in seen:
            continue
        rows.append({"name": name, "bytes": c.get("bytes"), "sha256": c.get("sha256"),
                     "text_chars": None, "text_sha256": None,
                     "status": c.get("status") or "skipped", "reason": c.get("reason") or "not sent to the council"})

    accepted = {_listed_name(r["name"]): r for r in rows if r["status"] == "accepted"}
    listed: List[Dict[str, Optional[str]]] = []
    for text in [typed] + [b["text"] for b in blocks if _has_manifest(b)]:
        for e in manifest_entries(text):
            if _listed_name(e["name"]) not in {_listed_name(l["name"]) for l in listed}:
                listed.append(e)
    missing, warnings = [], []
    for e in listed:
        row = accepted.get(_listed_name(e["name"]))
        if row is None:
            skipped = next((r for r in rows if _listed_name(r["name"]) == _listed_name(e["name"])), None)
            why = f"skipped: {skipped['reason']}" if skipped else "not attached"
            missing.append({"name": e["name"], "why": why})
        elif e["sha256"] and row.get("sha256") and row["name"].lower() == e["name"].lower() and e["sha256"] != row["sha256"].lower():
            warnings.append(f"{e['name']}: attached file's SHA-256 differs from the MANIFEST (a different version?)")
    extra, unreadable = _unlisted(typed, blocks)
    no_instructions = bool(blocks) and not typed.strip() and not any(b["prompt_file"] or _has_manifest(b) for b in blocks)
    return {
        "typed_prompt_chars": len(typed.strip()),
        "rows": rows,
        "manifest": [e["name"] for e in listed],
        "missing": missing,
        "extra": extra,
        "unreadable_manifest": unreadable,
        "warnings": warnings,
        "no_instructions": no_instructions,
        "ok": not missing and not extra and not unreadable and not no_instructions,
    }


def refusal_message(result: Dict[str, Any]) -> str:
    parts = []
    if result["no_instructions"]:
        parts.append("There are no instructions. Type your question, or mark the prompt attachment PROMPT FILE.")
    if result["unreadable_manifest"]:
        parts.append("The MANIFEST could not be read, or more than one attachment has one. "
                     "Use one heading line MANIFEST followed by one file per line.")
    if result["missing"]:
        names = "; ".join(f"{m['name']} ({m['why']})" for m in result["missing"])
        parts.append(f"The prompt's MANIFEST lists files that are not attached: {names}. Attach them.")
    if result["extra"]:
        parts.append(f"Attached files that the MANIFEST does not list: {'; '.join(result['extra'])}. "
                     "Remove them, or add them to the MANIFEST if the models may see them.")
    return "No seat was asked. " + " ".join(parts)


def run_record(content: str, web_search: Optional[Dict[str, Any]] = None,
               settings: Optional[Dict[str, Any]] = None,
               attachment_meta: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """What the council was actually given, saved with the run: the full typed
    prompt, the effective token/reasoning settings and, per attachment, its full
    extracted length, the extract cap and SHA-256 (the text itself stays in the
    conversation's user message). cut_off comes from the extractor's own
    `truncated` flag when the browser passed it in attachment_meta; otherwise it
    falls back to the heuristic text_chars >= cap (cut_off_source says which)."""
    typed, blocks = split_query(content)
    cap = (settings or {}).get("max_office_extract_chars")
    meta = {m.get("name"): m for m in (attachment_meta or []) if isinstance(m, dict)}

    def cut(b):
        t = meta.get(b["name"], {}).get("truncated")
        if isinstance(t, bool):
            return t, "extractor"
        return ((len(b["text"]) >= cap) if cap else None), "heuristic"

    attachments = []
    for b in blocks:
        cut_off, source = cut(b)
        attachments.append({
            "name": b["name"], "text_chars": len(b["text"]), "text_sha256": sha256_text(b["text"]),
            "cap": cap, "cut_off": cut_off, "cut_off_source": source, "prompt_file": b["prompt_file"],
        })
    return {
        "web_search": web_search,
        "typed_prompt": typed.strip(),
        "settings": settings,
        "attachments": attachments,
    }
