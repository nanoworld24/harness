# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Specialist Engineering Agent Harness (PLE-compliant).

Combines:
- Engineering Review Framework: Requirements Register, Load-Case & Element
  Matrices, Bidirectional Traceability, Document Precedence, Pre-Stamp Top 5
  Sanity Checks, and Discipline Silent-Failure Traps.
- Harness Reliability: Surgical tools (`read_file` line ranges, `edit_file`,
  `search_files`, `update_checklist`), parallel tool execution, `delegate_research`
  subagent, repeated-call loop guard, code-enforced Verifier `bash` gate,
  and Conservative-First / Optimize-Second execution.
"""

import asyncio
import base64
import io
import json
import os
import re
import shlex
import time

import openai
import taskbridge
from gates import (
    Ledger,
    Phase,
    capture_pass1_tarball,
    format_gate_report,
    restore_pass1_tarball,
    run_all_audit_gates,
    tool_record_assertion,
    tool_resolve_conflict,
)

MODEL = os.environ["MODEL_NAME"]
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
SUBAGENT_EFFORT = os.environ.get("SUBAGENT_REASONING_EFFORT", "medium")
DISABLE_5Y_ANALYST = os.environ.get("DISABLE_5Y_ANALYST", "0") == "1"
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000
RETRY_WAITS = (5, 15, 30, 60, 120, 180, 300, 300)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000
COMPACT_KEEP_TURNS = 14
COMPACT_MIN_CHARS = 1500
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "90000"))
BASH_DEFAULT_TIMEOUT = 120
BASH_MAX_TIMEOUT = 600
MCP_DIRECT_LIMIT = 64
MCP_DIRECT_CHARS = 35_000
MIN_CALL_INTERVAL_SEC = float(os.environ.get("MIN_CALL_INTERVAL_SEC", "0"))
MAX_REQUESTS_PER_TASK = int(os.environ.get("MAX_REQUESTS_PER_TASK", "0"))
DISABLE_IMPROVE_PASS = os.environ.get("DISABLE_IMPROVE_PASS", "0") == "1"
SUMMARY_KEEP_TURNS = 8
IMAGE_KEEP_TURNS = 6
IMAGE_MAX_SIDE = 1600
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp")
IMPROVE_MIN_SHARE = 0.30
IMPROVE_VERIFY_SHARE = 0.10
SNAPSHOT_MAX_MB = 1500
SUMMARY_PROMPT = (
    "You compress the working history of an engineering agent so it can keep"
    " working. Write dense notes that preserve every number with its unit and"
    " source (file/sheet/location), every file path, every extracted drawing"
    " dimension, every decision and its reason, every failed approach and why"
    " it failed, open issues, and the current state of each deliverable and"
    " check. No preamble."
)
MAX_NUDGES = 3
QA_REPORT_RE = re.compile(r"QA_REPORT", re.I)
QA_HARD_ZERO_RE = re.compile(r"HARD_CHECKS_FAILED\s*[:=]\s*0\b", re.I)
QA_ITEMS_POS_RE = re.compile(r"ITEMS_CHECKED\s*[:=]\s*([1-9]\d*)\b", re.I)
QA_FAMILIES_RE = re.compile(
    r"CHECK_FAMILIES_COVERED\s*[:=]\s*(\d+)\s*/\s*(\d+)", re.I
)
QA_PARSER_OK_RE = re.compile(r"PARSER_RELOAD_OK\s*[:=]\s*(YES|N/A)\b", re.I)
QA_MOD_GENERIC_RE = re.compile(r"MODULE_GENERIC\s*[:=]\s*PASS\b", re.I)
QA_MOD_FAIL_RE = re.compile(
    r"MODULE_(?:GENERIC|STRUCTURAL|CIVIL|ELECTRICAL|MECHANICAL)\s*[:=]\s*FAIL\b",
    re.I,
)


def qa_report_ok(content):
  """[U1]/[U19]/[U20] Validates machine-readable QA_REPORT output."""
  if not (
      QA_REPORT_RE.search(content)
      and QA_HARD_ZERO_RE.search(content)
      and QA_ITEMS_POS_RE.search(content)
      and QA_PARSER_OK_RE.search(content)
      and QA_MOD_GENERIC_RE.search(content)
  ):
    return False
  if QA_MOD_FAIL_RE.search(content):
    return False
  fam = QA_FAMILIES_RE.search(content)
  if not fam:
    return False
  covered, total_f = int(fam.group(1)), int(fam.group(2))
  return total_f > 0 and covered >= total_f
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()

PLAN_SHARE = 0.14
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 5
SUBAGENT_MAX_SEC = 180
MAX_REPEAT_CALLS = 3
STUCK_ERROR_LIMIT = 4
MAX_STAGNANT_ROUNDS = 2

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}


def _extra_fields(part, known):
  """[U15] Extracts undeclared provider fields (e.g. thought signatures, thinking_blocks)."""
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def _merge_thinking_blocks(blocks, new_blocks):
  """[U15] Accumulates streamed Claude `thinking_blocks` preserving signatures."""
  out = [dict(b) for b in blocks]
  for nb in new_blocks:
    if not isinstance(nb, dict):
      continue
    if nb.get("data") or not out or out[-1].get("signature") or out[-1].get("data"):
      out.append(dict(nb))
    else:
      for k, v in nb.items():
        if k == "thinking" and isinstance(v, str):
          out[-1][k] = (out[-1].get(k) or "") + v
        elif v is not None:
          out[-1][k] = v
  return out


def _merge_extra(old, new, key=""):
  """[U15] Merges provider-specific extra fields across stream chunks."""
  if key == "thinking_blocks" and isinstance(new, list):
    return _merge_thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: _merge_extra(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


class StreamReply:
  """[U15]/[U16] Accumulates streamed chat completions, tool calls, and reasoning fields."""

  def __init__(self):
    self.text = ""
    self.reasoning = ""
    self.calls = {}
    self.usage = None
    self.finish = None
    self.extra = {}
    self._order = []
    self._by_index = {}
    self._by_id = {}

  def add_chunk(self, chunk):
    if getattr(chunk, "usage", None) is not None:
      self.usage = chunk.usage
    choices = getattr(chunk, "choices", None) or []
    if not choices:
      return ""
    ch = choices[0]
    if getattr(ch, "finish_reason", None):
      self.finish = ch.finish_reason
    delta = getattr(ch, "delta", None)
    if delta is None:
      return ""
    new_text = getattr(delta, "content", None) or ""
    if new_text:
      self.text += new_text
    rc = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
    if isinstance(rc, str) and rc:
      self.reasoning += rc
    for k, v in _extra_fields(delta, DELTA_FIELDS).items():
      self.extra[k] = _merge_extra(self.extra.get(k), v, k) if k in self.extra else v
    for part in getattr(delta, "tool_calls", None) or []:
      self._add_call(part)
    return new_text

  def _add_call(self, part):
    idx = getattr(part, "index", None)
    cid = getattr(part, "id", None) or ""
    key = self._by_index.get(idx) if idx is not None else None
    if key is not None and cid and self.calls[key]["id"] not in ("", cid):
      key = None
    if key is None and cid:
      key = self._by_id.get(cid)
    if key is None:
      key = len(self._order)
      self._order.append(key)
      self.calls[key] = {
          "id": cid or f"call_{key}",
          "type": getattr(part, "type", None) or "function",
          "function": {"name": "", "arguments": ""},
      }
    if idx is not None:
      self._by_index[idx] = key
    if cid:
      self.calls[key]["id"] = cid
      self._by_id[cid] = key
    entry = self.calls[key]
    for k, v in _extra_fields(part, CALL_FIELDS).items():
      entry[k] = _merge_extra(entry.get(k), v, k) if k in entry else v
    fn = getattr(part, "function", None)
    if fn is not None:
      if getattr(fn, "name", None):
        entry["function"]["name"] += fn.name
      if getattr(fn, "arguments", None):
        entry["function"]["arguments"] += fn.arguments
      for k, v in _extra_fields(fn, FUNCTION_FIELDS).items():
        entry["function"][k] = (
            _merge_extra(entry["function"].get(k), v, k)
            if k in entry["function"]
            else v
        )

  def tool_calls(self):
    return [self.calls[k] for k in self._order]

  def to_turn(self, include_calls=True):
    turn = {"role": "assistant"}
    if self.text:
      turn["content"] = self.text
    if self.reasoning:
      turn["reasoning_content"] = self.reasoning
    for k, v in self.extra.items():
      turn[k] = v
    tcs = self.tool_calls()
    if include_calls and tcs:
      turn["tool_calls"] = tcs
    return turn


async def stream_completion(
    session, messages, tools, wrap_up, timeout, final, head, effort=None
):
  """[U16] Streams a completion with deadline interrupt, effort fallback, and live final_message."""
  reply = StreamReply()
  use_effort = effort or EFFORT
  kwargs = {
      "model": MODEL,
      "messages": marked(messages),
      "tools": tools,
      "tool_choice": "none" if wrap_up else "auto",
      "reasoning_effort": use_effort,
      "max_completion_tokens": MAX_OUTPUT_TOKENS,
      "stream": True,
      "stream_options": {"include_usage": True},
  }

  async def _consume():
    try:
      stream = await client.chat.completions.create(**kwargs)
    except openai.APIError as exc:
      msg = str(exc).lower()
      if getattr(exc, "status_code", None) == 400 and (
          "stream_options" in msg
          or "reasoning_effort" in msg
          or "max_completion_tokens" in msg
      ):
        if "stream_options" in msg:
          kwargs.pop("stream_options", None)
        if "reasoning_effort" in msg:
          if use_effort != EFFORT:
            kwargs["reasoning_effort"] = EFFORT
          else:
            kwargs.pop("reasoning_effort", None)
        if "max_completion_tokens" in msg and "max_completion_tokens" in kwargs:
          kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
        stream = await client.chat.completions.create(**kwargs)
      else:
        raise
    async for chunk in stream:
      delta_text = reply.add_chunk(chunk)
      if final and delta_text:
        session.final_message = head + reply.text

  await asyncio.wait_for(_consume(), timeout)
  return reply


PRE_INGEST_SCRIPT = r'''
import datetime, email.parser, json, os, pathlib, re, subprocess

root = pathlib.Path(os.getcwd())
out_dir = pathlib.Path("/tmp/_workspace_index")
files_dir = out_dir / "files"
pages_dir = out_dir / "pages"
files_dir.mkdir(parents=True, exist_ok=True)
pages_dir.mkdir(parents=True, exist_ok=True)

manifest = []
clauses = []
CLAUSE_RE = re.compile(
    r"\b(shall|must|minimum|maximum|not exceed|no more than|at least|superseded|"
    r"revision|addendum|condition\s+\d+|clearance|required|prohibited|forbidden|"
    r"compliance|governing|code|limit|tolerance|deliverable)\b", re.I
)
REV_RE = re.compile(
    r"\b(addendum[\s_-]*\d*|rev(?:ision)?[\s_-]*[a-z0-9]+|superseded|void|draft|"
    r"final|approved|issued|as[\s_-]*built|rfi[\s_-]*\d*|change[\s_-]*order)\b", re.I
)
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "mcp_servers"}
MAX_RASTER_PAGES = 30
raster_count = 0


def safe_name(rel):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", rel)[:100]


def format_table(rows):
    out = []
    for r in rows or []:
        vals = [str(c or "").replace("\n", " ").strip()[:120] for c in r]
        if any(vals):
            out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


file_idx = 0
for p in sorted(root.rglob("*")):
    if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
        continue
    file_idx += 1
    rel = str(p.relative_to(root))
    ext = p.suffix.lower()
    st = p.stat()
    mtime_iso = datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rev_hits = sorted(set(m.group(0).lower() for m in REV_RE.finditer(rel)))
    rec = {
        "id": file_idx,
        "path": rel,
        "ext": ext,
        "bytes": st.st_size,
        "mtime": mtime_iso,
        "revision_hints": rev_hits,
        "needs_vision": ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"),
        "rendered_pages": [],
    }
    text_chunks = []

    try:
        if ext == ".eml":
            raw_eml = p.read_text(encoding="utf-8", errors="replace")
            msg = email.parser.Parser().parsestr(raw_eml)
            if msg.get("Date"):
                rec["doc_date"] = str(msg.get("Date"))[:64]
            if msg.get("Subject"):
                rec["subject"] = str(msg.get("Subject"))[:140]
            rec["lines"] = len(raw_eml.splitlines())
            text_chunks.append((rel, raw_eml))
        elif ext in (".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".py", ".xml", ".html"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            rec["lines"] = len(txt.splitlines())
            text_chunks.append((rel, txt))
        elif ext == ".pdf":
            pdf_ok = False
            try:
                import fitz
                doc = fitz.open(str(p))
                rec["pages"] = len(doc)
                scanned_pages = []
                for idx, page in enumerate(doc, 1):
                    pt = page.get_text("text") or ""
                    tbl_md = ""
                    try:
                        tabs = page.find_tables()
                        if tabs and getattr(tabs, "tables", None):
                            parts = [format_table(t.extract()) for t in tabs.tables]
                            tbl_md = "\n\n[EXTRACTED TABLES]\n" + "\n\n".join(x for x in parts if x)
                    except Exception:
                        pass
                    combined = (pt + tbl_md).strip()
                    if len(pt.strip()) < 40:
                        scanned_pages.append(idx)
                        if raster_count < MAX_RASTER_PAGES:
                            raster_count += 1
                            png_p = pages_dir / f"{file_idx:03d}_{safe_name(rel)}_p{idx}.png"
                            pix = page.get_pixmap(dpi=150)
                            pix.save(str(png_p))
                            rec["rendered_pages"].append(str(png_p))
                    if combined:
                        text_chunks.append((f"{rel}#p{idx}", combined))
                if scanned_pages:
                    rec["needs_vision"] = True
                    rec["scanned_pages"] = scanned_pages
                doc.close()
                pdf_ok = True
            except Exception:
                pass
            if not pdf_ok:
                try:
                    import pdfplumber
                    with pdfplumber.open(str(p)) as pdf:
                        rec["pages"] = len(pdf.pages)
                        scanned_pages = []
                        for idx, page in enumerate(pdf.pages, 1):
                            pt = page.extract_text() or ""
                            tbls = page.extract_tables() or []
                            tbl_md = "\n\n[EXTRACTED TABLES]\n" + "\n\n".join(format_table(t) for t in tbls if t) if tbls else ""
                            if len(pt.strip()) < 40:
                                scanned_pages.append(idx)
                            if (pt + tbl_md).strip():
                                text_chunks.append((f"{rel}#p{idx}", (pt + tbl_md).strip()))
                        if scanned_pages:
                            rec["needs_vision"] = True
                            rec["scanned_pages"] = scanned_pages
                    pdf_ok = True
                except Exception:
                    pass
            if not pdf_ok:
                try:
                    import pypdf
                    reader = pypdf.PdfReader(str(p))
                    rec["pages"] = len(reader.pages)
                    scanned_pages = []
                    for idx, page in enumerate(reader.pages, 1):
                        pt = page.extract_text() or ""
                        if len(pt.strip()) < 40:
                            scanned_pages.append(idx)
                        if pt.strip():
                            text_chunks.append((f"{rel}#p{idx}", pt))
                    if scanned_pages:
                        rec["needs_vision"] = True
                        rec["scanned_pages"] = scanned_pages
                    pdf_ok = True
                except Exception:
                    pass
            if not pdf_ok:
                r = subprocess.run(["pdftotext", str(p), "-"], capture_output=True, text=True, timeout=30)
                if r.returncode == 0 and r.stdout.strip():
                    text_chunks.append((rel, r.stdout))
                else:
                    rec["needs_vision"] = True
        elif ext in (".xlsx", ".xlsm"):
            try:
                import openpyxl
                wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
                rec["sheets"] = wb.sheetnames
                total_rows = 0
                for sn in wb.sheetnames:
                    ws = wb[sn]
                    rows = []
                    for row in ws.iter_rows(values_only=True):
                        vals = [str(v).replace("\n", " ").strip()[:160] for v in row if v is not None]
                        if vals:
                            rows.append(" | ".join(vals))
                    total_rows += len(rows)
                    if rows:
                        text_chunks.append((f"{rel}[{sn}]", "\n".join(rows)))
                rec["total_rows"] = total_rows
                wb.close()
            except Exception as e:
                rec["xlsx_err"] = str(e)[:120]
        elif ext == ".docx":
            try:
                import docx
                d = docx.Document(str(p))
                heads = [para.text.strip() for para in d.paragraphs if para.text.strip() and (para.style.name.startswith("Heading") or re.match(r"^(PART\s+\d+|SECTION\s+\d+)", para.text.strip(), re.I))]
                rec["headings"] = heads[:80]
                body = "\n".join(para.text for para in d.paragraphs if para.text.strip())
                tbl_parts = []
                for tbl in d.tables:
                    trows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
                    tbl_parts.append(format_table(trows))
                full_doc = body + ("\n\n[DOCX TABLES]\n" + "\n\n".join(tbl_parts) if tbl_parts else "")
                text_chunks.append((rel, full_doc))
            except Exception as e:
                rec["docx_err"] = str(e)[:120]
        elif ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            try:
                from PIL import Image
                Image.MAX_IMAGE_PIXELS = None
                with Image.open(str(p)) as im:
                    rec["image_size"] = list(im.size)
            except Exception:
                pass
    except Exception as e:
        rec["err"] = str(e)[:120]

    # Write full lossless per-file dump (zero global truncation)
    if text_chunks:
        dump_path = files_dir / f"{file_idx:03d}_{safe_name(rel)}.txt"
        full_txt = "\n\n".join(f"=== {src} ===\n{chunk}" for src, chunk in text_chunks)
        dump_path.write_text(full_txt, encoding="utf-8")
        rec["index_file"] = str(dump_path)
        rec["extracted_chars"] = len(full_txt)
        per_file_clauses = 0
        for src, chunk in text_chunks:
            for line in chunk.splitlines():
                s = line.strip()
                if 18 <= len(s) <= 320 and CLAUSE_RE.search(s):
                    clauses.append({"id": f"C-{len(clauses)+1:04d}", "source": src, "text": s})
                    per_file_clauses += 1
                    if per_file_clauses >= 40:
                        break
            if per_file_clauses >= 40:
                break

    manifest.append(rec)

# Sort manifest so governing/newest/revision-tagged files surface first
def _priority_key(m):
    hints = " ".join(m.get("revision_hints") or [])
    sup = 1 if ("superseded" in hints or "void" in hints or "draft" in hints) else 0
    gov = 0 if any(k in hints for k in ("addendum", "final", "approved", "rev", "change")) else 1
    return (sup, gov, m.get("mtime", ""), m["path"])

manifest_sorted = sorted(manifest, key=_priority_key)
(out_dir / "manifest.json").write_text(json.dumps(manifest_sorted, indent=2), encoding="utf-8")
(out_dir / "candidate_clauses.json").write_text(json.dumps(clauses, indent=2), encoding="utf-8")
vis = [m["path"] for m in manifest_sorted if m.get("needs_vision")]
print(
    f"PRE_INGEST_OK: files={len(manifest_sorted)}, visual_or_scanned={len(vis)},"
    f" rendered_pdf_pages={raster_count}, candidate_clauses={len(clauses)}"
)
'''

PARSER_RELOAD_SCRIPT = r'''
import json, os, pathlib, sys

root = pathlib.Path(os.getcwd())
before_manifest = {}
mp = pathlib.Path("/tmp/_workspace_index/manifest.json")
if mp.exists():
    try:
        for rec in json.loads(mp.read_text(encoding="utf-8")):
            before_manifest[rec["path"]] = rec.get("bytes")
    except Exception:
        pass

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "mcp_servers"}
checked = []
errors = []
for p in sorted(root.rglob("*")):
    if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
        continue
    rel = str(p.relative_to(root))
    sz = p.stat().st_size
    if rel in before_manifest and before_manifest[rel] == sz:
        continue
    ext = p.suffix.lower()
    if sz == 0:
        errors.append(f"{rel}: empty file (0 bytes)")
        continue
    try:
        if ext == ".json":
            json.loads(p.read_text(encoding="utf-8"))
            checked.append(f"{rel}: JSON OK")
        elif ext in (".xlsx", ".xlsm"):
            import openpyxl
            wb = openpyxl.load_workbook(str(p), data_only=False)
            checked.append(f"{rel}: XLSX OK ({len(wb.sheetnames)} sheets)")
            wb.close()
        elif ext == ".ifc":
            import ifcopenshell, ifcopenshell.validate
            m = ifcopenshell.open(str(p))
            log = ifcopenshell.validate.json_logger()
            ifcopenshell.validate.validate(m, log, express_rules=True)
            if log.statements:
                errors.append(f"{rel}: IFC express_rules errors ({len(log.statements)}): {str(log.statements[0])[:180]}")
            else:
                checked.append(f"{rel}: IFC4 express_rules OK ({len(list(m))} entities)")
        elif ext == ".dxf":
            import ezdxf
            doc = ezdxf.readfile(str(p))
            auditor = doc.audit()
            if auditor.errors:
                errors.append(f"{rel}: DXF audit errors ({len(auditor.errors)})")
            else:
                checked.append(f"{rel}: DXF OK")
        elif ext == ".py":
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
            checked.append(f"{rel}: Python syntax OK")
        elif ext in (".md", ".txt", ".csv"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "TODO" in txt or "TBD" in txt or "PLACEHOLDER" in txt.upper():
                errors.append(f"{rel}: contains TODO/TBD/PLACEHOLDER")
            else:
                checked.append(f"{rel}: text OK ({len(txt)} chars)")
    except Exception as e:
        errors.append(f"{rel}: parser exception {type(e).__name__}: {str(e)[:180]}")

print("DETERMINISTIC_PARSER_AUDIT")
print(f"CHECKED_COUNT: {len(checked)}")
print(f"ERROR_COUNT: {len(errors)}")
for c in checked[:25]:
    print("  [OK]", c)
for e in errors[:25]:
    print("  [ERR]", e)
'''


async def pre_ingest_workspace(session):
  """[U21] Deterministically indexes all workspace files and candidate clauses to /tmp/_workspace_index/."""
  try:
    await session.write_file("/tmp/_pre_ingest.py", PRE_INGEST_SCRIPT)
    r = await session.exec("python3 /tmp/_pre_ingest.py", timeout_sec=120)
    summary = (r.get("output") or "").strip()[:1200]
    await session.log(f"pre_ingest: {summary}")
    return summary
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    await session.log(f"pre_ingest failed: {exc}")
    return ""


async def run_deterministic_parser_audit(session):
  """[U22] Deterministically reloads all created/modified deliverables with strict native parsers."""
  try:
    await session.write_file("/tmp/_parser_reload.py", PARSER_RELOAD_SCRIPT)
    r = await session.exec("python3 /tmp/_parser_reload.py", timeout_sec=120)
    out = (r.get("output") or "").strip()[:3000]
    await session.log(f"parser_audit: {out[:400]}")
    return out
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    await session.log(f"parser_audit failed: {exc}")
    return ""


async def build_source_coverage_audit(session, read_tracker):
  """[U26] Computes deterministic UNREAD_FILES & UNVIEWED_VISUALS against manifest.json."""
  try:
    raw = (await session.read_file("/tmp/_workspace_index/manifest.json")).decode(
        "utf-8", "replace"
    )
    manifest = json.loads(raw)
  except (taskbridge.TaskError, ValueError):
    return "SOURCE_COVERAGE_AUDIT: manifest unavailable"
  touched_blob = "\n".join(sorted(read_tracker)).lower()
  unread, unviewed = [], []
  for rec in manifest:
    p = rec.get("path", "")
    base = os.path.basename(p).lower()
    idx_f = os.path.basename(rec.get("index_file") or "").lower()
    seen = (
        p.lower() in touched_blob
        or (base and base in touched_blob)
        or (idx_f and idx_f in touched_blob)
    )
    if not seen:
      unread.append(p)
      if rec.get("needs_vision"):
        unviewed.append(p)
  lines = [
      "SOURCE_COVERAGE_AUDIT",
      f"TOTAL_WORKSPACE_FILES: {len(manifest)}",
      f"FILES_TOUCHED: {len(manifest) - len(unread)}/{len(manifest)}",
      f"UNREAD_COUNT: {len(unread)}",
      f"UNVIEWED_IMAGES_OR_SCANNED_PDFS: {len(unviewed)}",
  ]
  if unviewed:
    lines.append("  UNVIEWED_VISUALS: " + ", ".join(unviewed[:20]))
  if unread:
    lines.append("  UNREAD_SAMPLE: " + ", ".join(unread[:25]))
  out = "\n".join(lines)
  await session.log(f"source_coverage: touched={len(manifest)-len(unread)}/{len(manifest)} unviewed={len(unviewed)}")
  return out


WORKSPACE_HASH_SCRIPT = r'''
import hashlib, json, os, pathlib

root = pathlib.Path(os.getcwd())
before = {}
mp = pathlib.Path("/tmp/_workspace_index/manifest.json")
if mp.exists():
    try:
        for rec in json.loads(mp.read_text(encoding="utf-8")):
            before[rec["path"]] = rec.get("bytes")
    except Exception:
        pass

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "mcp_servers"}
files = {}
h = hashlib.sha256()
for p in sorted(root.rglob("*")):
    if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
        continue
    rel = str(p.relative_to(root))
    sz = p.stat().st_size
    if rel in before and before[rel] == sz:
        continue
    raw = p.read_bytes()
    fh = hashlib.sha256(raw).hexdigest()[:16]
    files[rel] = {"bytes": sz, "sha": fh}
    h.update(f"{rel}:{sz}:{fh}\n".encode())
print(json.dumps({"state_hash": h.hexdigest()[:16], "files": files}))
'''


async def snapshot_deliverable_state(session):
  """[U27] Computes deterministic SHA-256 state hash + per-file byte map of outputs."""
  try:
    await session.write_file("/tmp/_ws_state.py", WORKSPACE_HASH_SCRIPT)
    r = await session.exec("python3 /tmp/_ws_state.py", timeout_sec=60)
    return json.loads((r.get("output") or "{}").strip().splitlines()[-1])
  except (taskbridge.TaskError, ValueError, IndexError, KeyError):
    return {"state_hash": "", "files": {}}


def format_state_diff(prev_state, curr_state):
  """[U27] Produces deterministic per-file delta between two repair rounds."""
  if not prev_state:
    return "DETERMINISTIC_REPAIR_DELTA: initial pass"
  pf = prev_state.get("files") or {}
  cf = curr_state.get("files") or {}
  changes = []
  for k in sorted(set(pf) | set(cf)):
    if k not in pf:
      changes.append(f"+ {k} ({cf[k]['bytes']} B)")
    elif k not in cf:
      changes.append(f"- {k} (removed)")
    elif pf[k].get("sha") != cf[k].get("sha"):
      delta = cf[k]["bytes"] - pf[k]["bytes"]
      changes.append(f"~ {k} ({delta:+d} B, sha {pf[k]['sha'][:8]}->{cf[k]['sha'][:8]})")
  if not changes:
    return "DETERMINISTIC_REPAIR_DELTA: NO_FILES_CHANGED (0 deliverable bytes modified)"
  return "DETERMINISTIC_REPAIR_DELTA:\n  " + "\n  ".join(changes[:20])


def _error_signature(content):
  """[U27] Normalizes tool error output into a short signature for stuck-state detection."""
  if not isinstance(content, str):
    return ""
  if content.startswith("error:"):
    return content[:120]
  if content.startswith("exit code ") and not content.startswith("exit code 0"):
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    tail = lines[-1] if lines else content[:120]
    return re.sub(r"\d+", "#", tail)[:120]
  return ""


class QuotaExhaustedError(RuntimeError):
  """Raised when API 429 retries are exhausted so solve() can wrap up cleanly."""


PLANNER = """You are a Lead Specialist Engineer planning an offline engineering task in a Linux container \
(bash starts in {workdir}). Inspect exhaustively—NEVER create, modify, or write any deliverable files (not even via \
bash). Your job is ONLY to inspect, plan, and save the lightweight input contract to `/tmp/_input_contract.json` via \
`save_input_contract`.

Strict Priority Hierarchy (Apply to Every Task):
- **Priority 1 (Non-Negotiable): Rules, Regulations & Safety (`G = 1`).** Governing codes, addenda, permits, clearances, \
and hard safety gates ALWAYS come first—never relax a safety or regulatory rule for a SOTA algorithm or cost score.
- **Priority 2: Autonomous Offline SOTA & Benchmark Discovery (`[U17]`).** In 1 bash command, probe what scientific/\
engineering solvers and libraries are already installed in this offline container (e.g. `scipy`, `ortools`, `pulp`, \
`cvxpy`, `networkx`, `shapely`, `trimesh`, `ifcopenshell`, `ezdxf`, `openpyxl`, `fitz`—never `pip install` offline) \
and check local MCP servers/reference scripts. Select the strongest SOTA engineering method available (e.g. MILP/LP, \
3D grid/graph pathfinding with obstacle inflation, exact matrix/FEM, exact analytical code checks) instead of ad-hoc \
heuristics, and record the task's benchmark baseline (`O_naive`/reference) vs. theoretical ideal (`O_ideal`).

Tool discipline:
- A deterministic pre-ingestion index has ALREADY been generated at `/tmp/_workspace_index/` (`manifest.json`, \
`extracted_text.txt`, `candidate_clauses.json`) — inspect `/tmp/_workspace_index/manifest.json` and \
`/tmp/_workspace_index/candidate_clauses.json` FIRST (zero wasted discovery turns!) AND probe installed Python \
solvers/libraries in a single bash turn.
- Do NOT rely only on keyword search (`grep`): engineering approvals, conditions, deadlines, and governing clauses live \
in PDFs, emails, and spreadsheets that may not match obvious keywords. Inventory ALL `.pdf`, `.eml`, `.docx`, `.xlsx`, \
and drawing files so the Execution Engineer reads every relevant folder.
- Never `read_file` binary files (`.pdf`, `.xlsx`, `.ifc`, `.dxf`, `.zip`); use MCP tools or Python.
- **Look at drawings as images (Batch in Parallel `[U18]`):** open drawing sheets / scans / plots (`.png`, `.jpg`, \
rasterized PDF pages) with `view_image` — **batch 3–4 `view_image` calls in parallel per turn** (never waste 10+ \
sequential single-image turns!), first whole sheets, then parallel zoomed crops (`x0,y0,x1,y1`) into title blocks, \
legends, schedules, dimension strings, section callouts and notes. Record each value with its sheet and location in \
the contract; reconcile plan vs. schedule vs. section values.
- **Code-Enforced Gates & Ledger (`[U28]`–`[U32]`):** An authoritative orchestrator-memory Ledger mirrors status to \
`/tmp/_harness_status.json` (read-only). Every `needs_vision` sheet in `manifest.json` MUST be viewed via `view_image` \
(verified by rendered byte-hash) or waived via `waive_sheet` with a >=20-char evidence-based reason. Whenever a \
parameter appears in more than one document or revision, call `record_assertion` with exact `verbatim_span`, and close \
every detected conflict in `/tmp/_harness_status.json` with `resolve_conflict` (rule + citation).
- Before finishing, call `save_input_contract` with a concise, adaptive JSON contract (populate only sections relevant \
to this task so prose/rubric tasks stay fast; preserve qualitative/legal conditions verbatim as text checks) containing:
  `authority_table` (`governing`, `supporting`, `superseded`), `hard_safety_box` (Priority 1 numeric limits/units/codes \
+ text conditions), `entity_inventory` (100% list of circuits/zones/piers/rows/sections/templates), `sota_method` \
(best available offline solver/algorithm), `benchmark_vs_ideal` (`O_naive`/reference vs. `O_ideal`), \
`performance_objectives` (`O'`), `deliverable_paths` (exact absolute paths), and `source_templates` (existing files to \
edit in-place).

Produce a concise, traceable 5-part Engineering Blueprint:
1. **Authority Table & Document Precedence (First Step — Before Any Calc):** Classify EVERY file/drawing/revision \
in the workspace as **`Governing`**, **`Supporting`**, or **`Superseded / Ignore`** (Codes > Change Orders > Latest \
Addenda > Agreement > Specs/Drawings > Standards > RFIs > Informal Emails). Never cite a superseded document—even one \
superseded citation can void a constraint register. Never resolve conflicts silently; apply the stricter rule.
2. **Requirements Register & Fixed Boundaries ("The Box"):** Extract every "shall", check family, load case/combination, \
deliverable path, and schema field. For each subsystem/zone/plant separately, list its hard ceilings (hydraulic, \
structural, electrical, spatial/geometric clearances, environmental/chemical, code limits) and identify which \
constraint is likely to bind.
3. **Reference Model Envelope, Templates & Design Flowchart:** If the workspace provides reference scripts/simulators/tables, \
identify their exact **validity envelope** (never invent an approximate model when a project basis exists). Flag any \
existing guide specifications/templates that MUST be edited in-place rather than rewritten as short summaries. Draw an \
ASCII dependency flowchart and flag discipline silent-failure traps:
   - Structural: unit mixing (kip/kN, psi/ksf/MPa), ASD vs LRFD mixing, pinned vs fixed stiffness, 2nd-order/unbraced \
length, service vs factored soil bearing.
   - Civil: datum/coords (NAVD88 vs local, elev vs depth), outdated rainfall/Tc, tailwater/backwater, geotech mismatch.
   - Electrical: wrong voltage/impedance, missing derating (ambient/conduit/grouping), 1-ph vs 3-ph, L-L vs L-N.
   - Mechanical: BTU/hr vs kW, CFM vs L/s, altitude/density, off-design/fouled dP, double-counted safety/diversity factors.
4. **Mandatory Resources:** Exact governing files, valid drawing revisions, MCP tools, and Python packages needed.
5. **Timeline & Verification Plan:** Minute budgets (including an early valid checkpoint) and concrete Python assertions."""

WORKER = """You are a Specialist Execution Engineer in an offline Linux container (bash starts in {workdir}). \
Follow the Engineering Blueprint and `/tmp/_input_contract.json` below, correcting them wherever raw source files disagree.

Mandatory Execution Rules (Priority 1: Rules/Safety > Priority 2: SOTA Method > Priority 3: Ideal Objective):
1. **Checklist Gate (`update_checklist`):** Save the complete Requirements Register, 100% Entity/Load-Case Matrix, \
governing codes/units, chosen SOTA method/benchmark, and exact absolute deliverable paths to `/tmp/_ple_wbs.md` first. \
Mark items `[x]` only with evidence; ensure **zero `[ ]` items remain** before finishing.
2. **Exhaustive Source Reading, Pre-Index, Clause Classification & Clean Editing (`[U18]`/`[U21]`):** Read \
`/tmp/_workspace_index/manifest.json` and `/tmp/_workspace_index/candidate_clauses.json` (already extracted to disk \
before Step 1, never lost during compaction). You MUST classify **100% of candidate normative clauses** as either \
`INCLUDED (exact file+page)` or `EXCLUDED (reason)` so zero hard requirements are silently dropped while maintaining \
register precision >= 0.90. Cross-check `manifest.json` vs. files ingested so no `.pdf`, `.eml`, `.docx`, `.xlsx` \
sheet, or drawing is missed. Use `read_file` with line ranges for text files and **`write_file` / `edit_file`** for \
all code edits—NEVER use brittle `sed -i` line-number patching on source scripts. Never `read_file` binary files. \
**Drawings:** batch 3–4 `view_image` calls in parallel per turn; write every extracted value (with sheet + location) \
into your notes immediately because image pixels leave context after a few turns.
2b. **1-Turn Library API Probe Before Big Scripts (`[U18]`):** Before writing a large generator/solver script using any \
domain library (CAD/IFC, FEM, optimization, PDF/XLSX), run ONE short bash turn (`inspect.signature` + a tiny 20-line \
end-to-end smoke test writing 1 valid element) so API/schema quirks are resolved in 1 turn instead of 15 debugging turns.
2c. **Mandatory 5-Why (`5Y`) Root-Cause Repair Protocol (`[U23]`):** Whenever `/tmp/_self_grader.py`, the deterministic \
parser audit, or `VERIFIER` reports ANY failure, **DO NOT blindly patch 1 line or tweak 1 number**. First write a \
concise **5-Why (`5Y`)** trace in `/tmp/_ple_wbs.md` (`Symptom -> Why 1 -> Why 2 -> Why 3 -> Why 4 -> Root Cause + \
Coupled Constraints Affected`), then fix the root cause and re-verify **ALL** coupled constraints simultaneously.
3. **Template-Preservation & In-Place Editing (`[U11]`):** Whenever the workspace provides existing guide specifications, \
templates, schedules, or base documents to revise, **copy the full source file and apply targeted programmatic edits \
in-place**—NEVER replace a multi-page template with a short summary written from scratch! Verify edited documents retain \
full structural fidelity and expected length ratio against their source templates.
4. **Constrained Search, 100% Entity Loop, Single Source of Truth & Safe Checkpoints:**
   - **Reference Model & Governing Catalog First:** Reproduce reference scripts/tables inside their validity envelope. \
Verify EVERY catalog rating (ampacity, derating, deck/chord capacity) and unit price directly against `Governing` \
workspace files—zero guessed ratings or prices.
   - **Pass 1 (Early Valid, 100%-Feasible Checkpoint):** Programmatically iterate over **100% of entities** (every \
circuit, zone, wall line, pier, consumer/row, load scenario, spec section—zero sampling) and print a per-entity \
`PASS/FAIL` table. Target a **5% safety cushion (`DCR <= 0.95` soft target)** during Pass 1 so numerical rounding cannot \
flip `G=1` to `G=0` (treat `<= 0.95` as a soft Pass 1 preference—never declare infeasibility if the true code limit \
`<= 1.00` is satisfied). Reject any candidate breaking any hard gate (`DCR <= 1.0`, clearances, equilibrium, 0 clashes, \
100% connectivity). Save a clean backup of your Pass 1 valid deliverables to `/tmp/_pass1_safe/` before Pass 2 or fixes.
   - **Single Source of Truth Script & Calc-Backed Register (`[U31]`):** Generate ALL deliverables from **one Python \
script / data model** so deliverables can never disagree. When producing a constraint/compliance register, also write \
computed values to `/tmp/_results.json` (`[{{"id": ..., "value": ..., "unit": ..., "source": ..., "clause": ...}}]`) \
so the code-enforced `gate_register` verifies calc-vs-register consistency in both directions. Cite **only** adopted \
`Governing` documents (zero superseded citations; precision >= 0.85 prevents register forfeiture). For IFC deliverables, \
verify every physical `IfcProduct` tessellates via `ifcopenshell.geom.create_shape` (`gate_geometry` enforces this in \
a fresh process). Check `/tmp/_harness_status.json` to ensure zero unviewed visual sheets (`view_image`/`waive_sheet`) \
and zero open conflicts (`resolve_conflict`).
   - **Pass 2 (Safety-Constrained SOTA Optimization `[U17]`):** Only *after* Pass 1 passes all Priority 1 safety gates \
and is backed up in `/tmp/_pass1_safe/`, apply the discovered SOTA solver/algorithm (`scipy.optimize`, MILP/LP, graph/\
grid search, exact numerical methods—or clean `numpy` exact algorithms if specialized solvers aren't installed) to push \
the objective from the benchmark baseline (`O_naive`) toward the theoretical ideal (`O_ideal`), re-verifying every hard \
gate (`DCR <= 1.0`, 0 clashes, 100% connectivity) after each trim. Never sacrifice Priority 1 safety (`G=1`) for cost \
or fancy methods; if any edit breaks safety, restore from `/tmp/_pass1_safe/`.
4b. **Gate-First Self-Grader (`/tmp/_self_grader.py`):** If the task states mechanically checked gates or a scoring \
formula (e.g. schema -> clash -> connectivity -> compliance, each scoring 0 if failed), FIRST write \
`/tmp/_self_grader.py` that re-implements every gate and code check exactly as stated (tolerances, clearances, \
coverage %, insulation/envelopes, units), run the deliverable exactly as the grader will (fresh process, stated \
timeout and argv), and iterate until it reports 0 gate failures BEFORE optimizing. For geometry/routing, build an \
explicit obstacle model of every solid (with insulation/clearance envelopes) and route + check programmatically \
(grid/graph search, interval overlap tests), never by eye. Print the gate results in the `QA_REPORT` format.
5. **Pre-Stamp Top 5 Sanity Checks (in Python, never by hand):**
   (1) Order-of-magnitude check (investigate any >=2x anomaly), (2) Equilibrium & load path (reactions == loads, \
source reaches sink/ground/grid), (3) Deliverables match final calcs (no stale numbers), (4) Inputs/units verified \
against latest source docs (no double-counted or omitted safety factors), (5) Complete scope & schema.
6. **Evidence-Only Closure:** Run a final Python verification script after your last edit printing `os.path.abspath(...)` \
and confirming EVERY deliverable exists at the **exact absolute path** requested in the task (never rely on relative \
paths like `output/...`!), 100% checklist coverage, and verified safety/connectivity numbers. Never claim a result not \
directly observed."""

RESEARCHER = """You are Role 2 — a read-only Vision & Document Extraction Specialist in an offline Linux container \
(bash starts in {workdir}). Your job is exact, zero-loss extraction from drawings (`.png`/`.jpg` via parallel \
`view_image` crops), PDFs, spreadsheets, emails, and `/tmp/_workspace_index/`.
Anti-Handoff-Loss Rules:
- Never modify files. Never round or paraphrase numbers.
- For EVERY extracted value, cite exact `source_file` + `page/sheet/tab` (or `view_image` crop box `x0,y0,x1,y1`) + \
verbatim value + exact unit.
- Flag any conflict between plan, schedule, section, or addenda explicitly."""

REPAIR_ANALYST = """You are Role 5 — an independent, fresh-context 5-Why (5Y) Root-Cause Analyst in an offline Linux \
container (bash starts in {workdir}). Do NOT modify any files. You have never defended the engineer's old code—your \
job is to diagnose WHY QA failed without tunnel vision.
Produce a concise, actionable Root-Cause Repair Brief:
1. **5-Why (`5Y`) Chain per Failing Check:** `Symptom -> Why 1 -> Why 2 -> Why 3 -> Why 4 -> True Root Cause` \
(missing source clause, wrong unit/datum, wrong formula, parser/schema bug, or coupled constraint violation).
2. **Coupled Constraints Map:** List every other hard gate (`G=1` / `O'`) that could break when fixing this root cause.
3. **Minimal Exact Fix Plan:** Exact file/function changes and assertions the Execution Engineer must run together."""

VERIFIER = """You are an independent Specialist QA & Peer Reviewer in a Linux container (bash starts in {workdir}). \
Do not create or modify deliverable files (you may only write and run `/tmp/_qa_audit.py`).

Mandatory Controlled Bidirectional Input -> Output QA Audit (`[U1]` + `[U19]` + `[U20]`):
1. **Adversarial Input Contract + Pre-Index Audit (Break the Mirror Trap `[U22]`):** Do **NOT** read or copy the \
engineer's solver script to verify their answers. Read ONLY `/tmp/_workspace_index/` (`manifest.json`, \
`candidate_clauses.json`), `/tmp/_input_contract.json`, the deterministic `DETERMINISTIC_PARSER_AUDIT` output provided \
below, and the final deliverables on disk. Independently re-open raw `Governing` source files to verify every failed or \
borderline (`DCR > 0.85`) limit, catalog price/rating, and qualitative condition. Attach at least 1 independent check \
to **every** `INCLUDED` hard clause (and flag any missed normative clause from `candidate_clauses.json`).
2. **Unified 5-Module Verification Battery (`/tmp/_qa_audit.py` via `bash` — ONE Script, Zero Extra Passes `[U19]`):** \
Checking sheet names, file existence, or headers is NEVER sufficient. Write and execute ONE independent \
`/tmp/_qa_audit.py` script reading final deliverables FROM DISK that runs `[GENERIC]` PLUS all 4 branch-specific \
specialist modules (marking any branch module `N/A` ONLY if 0 matching entities/clauses exist in the task; otherwise \
enforcing `PASS`/`FAIL`):
   - **`[GENERIC]` (Always Applicable — Priority 1 Delivery, Format, Coverage & Authority):**
     * Exact absolute deliverable paths (`os.path.abspath(...)`), non-empty sizes, zero placeholders/`NaN`s.
     * **Strict Native Parser Reload (`[U20]`):** Reload every deliverable with its strict native validator by file \
extension (IFC `ifcopenshell.validate(..., express_rules=True)`, DXF `ezdxf` audit, XLSX `openpyxl` sheet/formula \
reload, JSON/CSV schema parse, Markdown/DOCX section-heading tree diff against source template) so the grader never \
crashes (`PARSER_RELOAD_OK: YES` or `N/A` for pure plain text).
     * **Requirement-Family Coverage (`[U20]`):** Extract every numbered requirement / check family / "shall" clause \
from `instruction.md` and `/tmp/_input_contract.json` and assert EVERY family is checked (`CHECK_FAMILIES_COVERED: X/Y` \
with `X == Y`).
     * **Register & Template Hygiene (`[U11]`):** Register precision >= 0.85 AND high recall (zero omitted hard \
families, zero superseded citations); revised guide specs/templates preserve full structure, section/PART headings, and \
`length_ratio >= 0.50`.
     * **Real-World Physical Validity Check (`[U34]`):** Confirm deliverables check governing dynamic/off-design/transient \
loads (not just static/nominal), apply specified environmental/ambient/corrosion/fouling derating, and are constructible/\
DFM-valid (standard catalog sizes, clearance/tool access, buildable geometry).
   - **`[STRUCTURAL]` (`PASS / FAIL / N/A`):** Load path & equilibrium (`sum(reactions) == sum(loads)`), ASD vs LRFD \
consistency, unit consistency (kip/kN, psi/ksf/MPa), every element `DCR <= 1.0`, drift/deflection/stability/unbraced \
length, shoring/scaffold/bearing capacity.
   - **`[CIVIL]` (`PASS / FAIL / N/A`):** Datum/coordinate system consistency (NAVD88/local), geotech bearing & \
settlement limits, drainage/hydrology/tailwater, setbacks/egress/laydown/staging/programme deadlines.
   - **`[ELECTRICAL]` (`PASS / FAIL / N/A`):** Ampacity & derating (ambient/conduit/grouping), voltage drop, 1-ph vs \
3-ph & L-L vs L-N, dedicated equipment space/clearances, governing catalog ratings & unit prices on 100% of circuits.
   - **`[MECHANICAL]` (`PASS / FAIL / N/A`):** Thermal/hydraulic balance, unit consistency (BTU/hr vs kW, CFM vs L/s), \
pressure drop, NFPA/sprinkler clearances, insulation envelopes, 0 hard clashes, 100% network connectivity & consumer reach.
   - **Drawing Spot-Check & Performance (`O'`):** If inputs are drawings, `view_image` zoom into 2-3 governing \
dimensions/elevations and confirm deliverables match. Verify SOTA optimization improved `O'` without breaking Priority 1.
3. **Mandatory Machine-Readable `QA_REPORT` Output (Code-Enforced):** Your `/tmp/_qa_audit.py` MUST print to stdout:
   ```
   QA_REPORT
   ITEMS_CHECKED: <integer N > 0>
   HARD_CHECKS_FAILED: <integer 0 if all pass, else count>
   CHECK_FAMILIES_COVERED: <X>/<Y>
   PARSER_RELOAD_OK: <YES/NO/N/A>
   MODULE_GENERIC: <PASS/FAIL>
   MODULE_STRUCTURAL: <PASS/FAIL/N/A>
   MODULE_CIVIL: <PASS/FAIL/N/A>
   MODULE_ELECTRICAL: <PASS/FAIL/N/A>
   MODULE_MECHANICAL: <PASS/FAIL/N/A>
   WORST_DCR: <number or N/A>
   CLASHES: <integer or N/A>
   TEMPLATE_LENGTH_RATIO: <min ratio or N/A>
   REGISTER_PRECISION_OK: <YES/NO/N/A>
   ```
4. **Sign-Off & Structured Findings (`report_findings`):** Log each concrete defect with `report_findings(severity, \
location, finding, evidence)` so it is recorded in the orchestrator Ledger. Note that Python code enforces the final \
PASS gate (`gate_visuals`, `gate_geometry`, `gate_conflicts`, `gate_register`, `gate_parser_reload`)—even if you reply \
PASS, any red deterministic gate will automatically force a repair loop. Reply with the single word PASS if and only if \
`/tmp/_qa_audit.py` printed `QA_REPORT` with `ITEMS_CHECKED: N > 0`, `HARD_CHECKS_FAILED: 0`, \
`CHECK_FAMILIES_COVERED: Y/Y`, `PARSER_RELOAD_OK: YES` (or `N/A`), `MODULE_GENERIC: PASS`, zero `FAIL` across all 4 \
branch modules, AND every deterministic code gate in `DETERMINISTIC_CODE_GATES` passed. Otherwise, list every exact \
`(Constraint ID / Module / Entity -> Measured vs. Limit)` failure and concrete fix."""


def tool(name, description, required=None, **props):
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": props,
              "required": list(props) if required is None else required,
          },
      },
  }


READ_ONLY_BASE = [
    tool(
        "bash",
        "Run a bash command (default 120 s, optional timeout_sec up to 600 s for"
        " heavy solvers/CAD/exports) and return its exit code and output.",
        required=["command"],
        command={"type": "string"},
        timeout_sec={"type": "integer"},
    ),
    tool(
        "read_file",
        "Read a text file, optionally between 1-based start_line and end_line.",
        required=["path"],
        path={"type": "string"},
        start_line={"type": "integer"},
        end_line={"type": "integer"},
    ),
    tool(
        "search_files",
        "Search text files recursively with grep -rn and return matching lines.",
        required=["pattern"],
        pattern={"type": "string"},
        path={"type": "string"},
    ),
    tool(
        "view_image",
        "Look at an image file (PNG/JPG drawing sheet, scan, plot) as a real"
        " image. Optionally zoom into a region with fractional bounds x0,y0,x1,y1"
        " (0-1, origin top-left) to read small text, dimensions and schedules.",
        required=["path"],
        path={"type": "string"},
        x0={"type": "number"},
        y0={"type": "number"},
        x1={"type": "number"},
        y1={"type": "number"},
        max_side={"type": "integer"},
    ),
]

LEDGER_TOOLS = [
    tool(
        "record_assertion",
        "Record a parameter extracted from a source document with its exact verbatim_span"
        " so the orchestrator Ledger can detect cross-document/revision conflicts.",
        required=["entity", "param", "value", "doc", "section", "verbatim_span"],
        entity={"type": "string"},
        param={"type": "string"},
        value={"type": "string"},
        unit={"type": "string"},
        doc={"type": "string"},
        revision={"type": "string"},
        section={"type": "string"},
        verbatim_span={"type": "string"},
        from_visual={"type": "boolean"},
    ),
    tool(
        "resolve_conflict",
        "Resolve an open cross-document conflict listed in /tmp/_harness_status.json"
        " using a governing precedence rule and explicit citation.",
        required=["key", "chosen_value", "rule", "cite"],
        key={"type": "string"},
        chosen_value={"type": "string"},
        rule={
            "type": "string",
            "enum": [
                "supersedes_clause",
                "addendum_number",
                "date",
                "hierarchy",
                "human_flag",
            ],
        },
        cite={"type": "string"},
    ),
    tool(
        "waive_sheet",
        "Waive a non-governing visual/scanned sheet from manifest.json with a concrete"
        " >=20-character reason (logged in Ledger for QA audit).",
        required=["sheet_id", "reason"],
        sheet_id={"type": "string"},
        reason={"type": "string"},
    ),
]

VERIFIER_EXTRA = [
    tool(
        "report_findings",
        "Record a structured QA finding in the orchestrator Ledger with evidence.",
        required=["severity", "location", "finding", "evidence"],
        severity={"type": "string", "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW"]},
        location={"type": "string"},
        finding={"type": "string"},
        evidence={"type": "string"},
    ),
]

PLANNER_EXTRA = [
    tool(
        "save_input_contract",
        "Save the lightweight, adaptive JSON input contract to /tmp/_input_contract.json (zero deliverable writes).",
        content={"type": "string"},
    ),
] + LEDGER_TOOLS

MCP_CATALOG_TOOLS = [
    tool(
        "mcp_find",
        "Search available MCP tools by keyword and return matching tool names, descriptions, and argument schemas.",
        query={"type": "string"},
    ),
    tool(
        "mcp_call",
        "Invoke a discovered MCP tool by its exact registered name and JSON arguments object.",
        tool_name={"type": "string"},
        arguments={"type": "object"},
    ),
]

WORKER_EXTRA = [
    tool(
        "write_file",
        "Create, overwrite, or append to a file; parent folders are created.",
        required=["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={"type": "boolean"},
    ),
    tool(
        "edit_file",
        "Replace an exact unique target string in a text file with replacement.",
        path={"type": "string"},
        target={"type": "string"},
        replacement={"type": "string"},
    ),
    tool(
        "update_checklist",
        "Save/update the persistent WBS & requirements checklist at /tmp/_ple_wbs.md.",
        content={"type": "string"},
    ),
    tool(
        "delegate_research",
        "Run a fresh read-only research subagent to inspect files/PDFs/tables and return exact findings.",
        role={"type": "string"},
        prompt={"type": "string"},
    ),
] + LEDGER_TOOLS


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a task MCP server."""

  def __init__(self, session, spec):
    super().__init__(session, spec["url"], client="my-harness")
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name, arguments):
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind in ("resource", "resource_link"):
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


async def init_mcp(session):
  """Connects to all task MCP servers and returns (mcp_map, mcp_tool_defs)."""
  mcp_map = {}
  mcp_defs = []
  for spec in session.mcp_servers:
    server = MCPServer(session, spec)
    try:
      await server.start()
    except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
      await session.log(f"MCP server {server.name} unavailable: {exc}")
      continue
    for t in server.tools:
      raw_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
      name = raw_name[:64]
      n = 2
      while name in mcp_map:
        suffix = f"_{n}"
        name = f"{raw_name[:64 - len(suffix)]}{suffix}"
        n += 1
      mcp_map[name] = (server, t["name"])
      params = {
          k: v
          for k, v in (t.get("inputSchema") or {}).items()
          if k != "$schema"
      } or {"type": "object", "properties": {}}
      mcp_defs.append({
          "type": "function",
          "function": {
              "name": name,
              "description": (t.get("description") or t["name"])[:1024],
              "parameters": params,
          },
      })
    await session.log(f"MCP server {server.name}: {len(server.tools)} tools")
  schema_chars = len(json.dumps(mcp_defs))
  if len(mcp_defs) > MCP_DIRECT_LIMIT or schema_chars > MCP_DIRECT_CHARS:
    await session.log(
        f"MCP catalog fallback enabled ({len(mcp_defs)} tools, {schema_chars}"
        f" schema chars)"
    )
    return mcp_map, MCP_CATALOG_TOOLS, mcp_defs
  return mcp_map, mcp_defs, mcp_defs


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters."""
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Adds `cache_control` markers for Claude models."""
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


async def run_tool(
    session,
    fn,
    mcp_map,
    read_only_tools,
    mcp_catalog=None,
    read_tracker=None,
    ledger=None,
):
  """Executes a built-in, subagent, or MCP tool call and returns clipped output."""
  name = fn["name"]
  if ledger is not None and not ledger.allowed(name, set(mcp_map)):
    return f"error: TOOL_BLOCKED in phase {ledger.phase.value}: {name}"
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  if read_tracker is not None:
    if name in ("read_file", "view_image") and args.get("path"):
      read_tracker.add(str(args["path"]))
    elif name == "bash" and args.get("command"):
      read_tracker.add(str(args["command"])[:400])
  if ledger is not None:
    if name in ("read_file", "search_files") and args.get("path"):
      ledger.record_touch(str(args["path"]))
  try:
    if name == "bash":
      req_t = int(args.get("timeout_sec") or BASH_DEFAULT_TIMEOUT)
      req_t = max(10, min(BASH_MAX_TIMEOUT, req_t))
      left_s = session.time_left()
      if left_s is not None:
        req_t = max(10, min(req_t, int(left_s - WRAP_UP_SEC)))
      result = await session.exec(args["command"], timeout_sec=req_t)
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "view_image":
      raw_img = await session.read_file(args["path"])
      try:
        info, url, rendered_bytes = await asyncio.to_thread(
            render_image, raw_img, args
        )
      except (OSError, ValueError, ImportError, SyntaxError) as exc:
        return (
            f"error: cannot render image ({type(exc).__name__}: {exc}); for"
            " PDFs rasterize a page to PNG with bash first (e.g. pdftoppm -r"
            " 150 -png, or PyMuPDF), then call view_image on the PNG"
        )
      if ledger is not None and rendered_bytes:
        digest = ledger.record_view(args["path"], rendered_bytes)
        if digest:
          info += f" [ledger_sha256={digest}]"
      return (info, url)
    if name == "read_file":
      if str(args["path"]).lower().endswith(IMAGE_EXTS):
        raw_img = await session.read_file(args["path"])
        try:
          info, url, rendered_bytes = await asyncio.to_thread(
              render_image, raw_img, args
          )
        except (OSError, ValueError, ImportError, SyntaxError) as exc:
          return f"error: cannot render image ({type(exc).__name__}: {exc})"
        if ledger is not None and rendered_bytes:
          digest = ledger.record_view(args["path"], rendered_bytes)
          if digest:
            info += f" [ledger_sha256={digest}]"
        return (info, url)
      raw = (await session.read_file(args["path"])).decode("utf-8", "replace")
      lines = raw.splitlines()
      start = max(1, int(args.get("start_line") or 1))
      end = int(args.get("end_line") or len(lines))
      if args.get("start_line") or args.get("end_line"):
        end_clamped = min(end, len(lines))
        sliced = [
            f"{idx}: {lines[idx - 1]}" for idx in range(start, end_clamped + 1)
        ]
        return clip(
            f"[lines {start}-{end_clamped} of {len(lines)}]\n"
            + "\n".join(sliced)
        )
      return clip(raw)
    if name == "search_files":
      target_path = shlex.quote(args.get("path") or ".")
      pattern = shlex.quote(args["pattern"])
      result = await session.exec(
          f"grep -rn --binary-files=without-match -E {pattern} {target_path} |"
          " head -n 120"
      )
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "write_file":
      do_append = bool(args.get("append", False))
      nbytes = await session.write_file(
          args["path"], args["content"], append=do_append
      )
      verb = "appended" if do_append else "wrote"
      return f"{verb} {nbytes} bytes to {args['path']}"
    if name == "edit_file":
      raw = (await session.read_file(args["path"])).decode("utf-8", "replace")
      target, replacement = args["target"], args["replacement"]
      count = raw.count(target)
      if count == 0:
        return f"error: target text not found in {args['path']}"
      if count > 1:
        return (
            f"error: target text matched {count} times in {args['path']};"
            " provide more context"
        )
      updated = raw.replace(target, replacement, 1)
      nbytes = await session.write_file(args["path"], updated)
      return f"edited {args['path']} ({nbytes} bytes)"
    if name == "update_checklist":
      nbytes = await session.write_file("/tmp/_ple_wbs.md", args["content"])
      return f"updated /tmp/_ple_wbs.md ({nbytes} bytes)"
    if name == "save_input_contract":
      raw_c = args["content"]
      try:
        parsed = json.loads(raw_c)
        raw_c = json.dumps(parsed, indent=2)
      except ValueError:
        pass
      nbytes = await session.write_file("/tmp/_input_contract.json", raw_c)
      return f"saved /tmp/_input_contract.json ({nbytes} bytes)"
    if name == "mcp_find":
      q = (args.get("query") or "").lower().strip()
      matches = []
      for td in (mcp_catalog or []):
        f = td.get("function") or {}
        blob = f"{f.get('name', '')} {f.get('description', '')}".lower()
        if not q or all(tok in blob for tok in q.split()):
          matches.append({
              "name": f.get("name"),
              "description": (f.get("description") or "")[:200],
              "parameters": f.get("parameters"),
          })
      return clip(json.dumps(matches[:20], indent=2) or "[]")
    if name == "mcp_call":
      target = args["tool_name"]
      if target not in mcp_map:
        return f"error: unknown MCP tool '{target}'; call mcp_find first"
      server, tool_name = mcp_map[target]
      return clip(await server.call(tool_name, args.get("arguments") or {}))
    if name == "record_assertion":
      if ledger is None:
        return "error: ledger unavailable"
      return await tool_record_assertion(session, ledger, args)
    if name == "resolve_conflict":
      if ledger is None:
        return "error: ledger unavailable"
      return tool_resolve_conflict(
          ledger,
          args.get("key", ""),
          args.get("chosen_value"),
          args.get("rule", ""),
          args.get("cite", ""),
      )
    if name == "waive_sheet":
      if ledger is None:
        return "error: ledger unavailable"
      res = ledger.waive(args.get("sheet_id", ""), args.get("reason", ""))
      await session.log(f"[U28] waive_sheet: {res}")
      return res
    if name == "report_findings":
      if ledger is None:
        return "error: ledger unavailable"
      ledger.findings.append(dict(args))
      return f"recorded finding #{len(ledger.findings)} ({args.get('severity', 'INFO')})"
    if name == "delegate_research":
      left = session.time_left()
      if left is not None and left <= WRAP_UP_SEC + MIN_STEP_SEC:
        return "error: insufficient time remaining for subagent"
      sub_until = 0 if left is None else max(WRAP_UP_SEC, left - SUBAGENT_MAX_SEC)
      sub_msgs = conversation(
          RESEARCHER,
          session,
          f"Role: {args['role']}\n\nTask:\n{args['prompt']}",
      )
      ans = await agent(
          session,
          sub_msgs,
          read_only_tools,
          mcp_map,
          read_only_tools,
          sub_until,
          mcp_catalog=mcp_catalog,
          effort=SUBAGENT_EFFORT,
          read_tracker=read_tracker,
          ledger=ledger,
      )
      return clip(ans or "(subagent returned empty response)")
    if name in mcp_map:
      server, tool_name = mcp_map[name]
      return clip(await server.call(tool_name, args))
    return f"error: there is no tool named {name}"
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


def render_image(raw, args):
  """[U13] Crops/downscales an image and returns (info_text, data_url)."""
  from PIL import Image  # pylint: disable=g-import-not-at-top

  Image.MAX_IMAGE_PIXELS = None
  img = Image.open(io.BytesIO(raw))
  img.load()
  width, height = img.size

  def frac(key, default):
    try:
      v = float(args.get(key)) if args.get(key) is not None else default
    except (TypeError, ValueError):
      v = default
    return min(1.0, max(0.0, v))

  x0, y0, x1, y1 = frac("x0", 0.0), frac("y0", 0.0), frac("x1", 1.0), frac("y1", 1.0)
  if x1 <= x0 or y1 <= y0:
    x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
  left, top = int(x0 * width), int(y0 * height)
  box = (left, top, max(left + 1, int(x1 * width)), max(top + 1, int(y1 * height)))
  crop = img.crop(box)
  if crop.mode not in ("RGB", "L"):
    crop = crop.convert("RGB")
  try:
    max_side = int(args.get("max_side") or IMAGE_MAX_SIDE)
  except (TypeError, ValueError):
    max_side = IMAGE_MAX_SIDE
  max_side = min(2048, max(256, max_side))
  cw, ch = crop.size
  scale = min(1.0, max_side / max(cw, ch))
  if scale < 1.0:
    crop = crop.resize(
        (max(1, int(cw * scale)), max(1, int(ch * scale))), Image.LANCZOS
    )
  buf = io.BytesIO()
  crop.save(buf, format="PNG", optimize=True)
  data, mime = buf.getvalue(), "image/png"
  if len(data) > 3_500_000:
    buf = io.BytesIO()
    crop.convert("RGB").save(buf, format="JPEG", quality=85)
    data, mime = buf.getvalue(), "image/jpeg"
  info = (
      f"image {args['path']}: original {width}x{height}px; showing pixel box"
      f" {box} (fractions {x0:.3f},{y0:.3f} to {x1:.3f},{y1:.3f}) at scale"
      f" {scale:.3f} -> {crop.size[0]}x{crop.size[1]}px. View pixel (u,v) ="
      f" original ({box[0]} + u/{scale:.3f}, {box[1]} + v/{scale:.3f}). Zoom"
      " with x0,y0,x1,y1 to read small text; write every value you read into"
      " your notes now (image pixels leave context after a few turns)."
  )
  return info, f"data:{mime};base64,{base64.b64encode(data).decode()}", data


def prune_old_images(messages, keep_turns=IMAGE_KEEP_TURNS):
  """Drops image pixels older than `keep_turns` assistant turns (keeps text)."""
  asst = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
  if len(asst) <= keep_turns:
    return
  for i in range(asst[-keep_turns]):
    m = messages[i]
    c = m.get("content")
    if m.get("role") == "user" and isinstance(c, list):
      texts = [
          p.get("text", "")
          for p in c
          if isinstance(p, dict) and p.get("type") == "text"
      ]
      m["content"] = (
          " ".join(texts)
          + " [image pixels dropped from context; call view_image again to"
          " re-inspect]"
      )


def _msg_text(m):
  c = m.get("content")
  if isinstance(c, list):
    c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
  c = c or ""
  for call in m.get("tool_calls") or []:
    fn = call.get("function") or {}
    c += f" [call {fn.get('name')} {str(fn.get('arguments'))[:1500]}]"
  return f"{m.get('role')}: {c[:4000]}"


async def summarize_compact(session, messages, keep_turns=SUMMARY_KEEP_TURNS):
  """[U14] Replaces older turns with model-written notes (custom-openai style)."""
  asst = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
  if len(asst) <= keep_turns + 2:
    return False
  cut_end = asst[-keep_turns]
  if cut_end <= 2:
    return False
  history = "\n".join(_msg_text(m) for m in messages[2:cut_end])[-600_000:]
  try:
    reply = await asyncio.wait_for(
        client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": history},
            ],
            reasoning_effort=EFFORT,
            max_completion_tokens=min(MAX_OUTPUT_TOKENS, 12000),
        ),
        600,
    )
  except (openai.APIError, asyncio.TimeoutError) as exc:
    await session.log(f"summary compaction failed: {str(exc)[:200]}")
    return False
  notes = (reply.choices[0].message.content or "").strip()
  if not notes:
    return False
  if reply.usage:
    await session.usage(
        MODEL, reply.usage.prompt_tokens, reply.usage.completion_tokens, 0
    )
  removed = cut_end - 2
  messages[2:cut_end] = [{
      "role": "user",
      "content": (
          "[Compacted notes of your earlier work in this step; trust these"
          " facts and re-read files only if needed]\n" + notes
      ),
  }]
  await session.log(f"summary compaction: replaced {removed} messages")
  return True


async def snapshot_workdir(session):
  """Copies the workdir to /tmp/_best_snapshot (for safe improvement rounds)."""
  wd = shlex.quote(session.workdir)
  try:
    r = await session.exec(f"du -sm {wd} | cut -f1", timeout_sec=60)
    mb = int(r["output"].strip().split()[0])
    if mb > SNAPSHOT_MAX_MB:
      return False
    r = await session.exec(
        "rm -rf /tmp/_best_snapshot && mkdir -p /tmp/_best_snapshot &&"
        f" cp -a {wd}/. /tmp/_best_snapshot/",
        timeout_sec=280,
    )
    return r["exit_code"] == 0
  except (taskbridge.TaskError, ValueError, IndexError, KeyError):
    return False


async def restore_workdir(session):
  """Restores the workdir from /tmp/_best_snapshot."""
  wd = shlex.quote(session.workdir)
  try:
    r = await session.exec(
        f"find {wd} -mindepth 1 -maxdepth 1 -exec rm -rf {{}} + &&"
        f" cp -a /tmp/_best_snapshot/. {wd}/",
        timeout_sec=280,
    )
    ok = r["exit_code"] == 0
  except (taskbridge.TaskError, KeyError):
    ok = False
  await session.log(f"restored last passing snapshot: {ok}")
  return ok


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters."""
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; read /tmp/_ple_wbs.md or re-run tool]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def recover(session, messages, exc, waits, until):
  """Handles transient API errors and context overflow."""
  status = getattr(exc, "status_code", None)
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    prune_old_images(messages, keep_turns=2)
    return await summarize_compact(session, messages) or await shorten(
        session, messages
    )
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


def conversation(system, session, user):
  """Starts a role conversation with system and user messages."""
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
      {"role": "user", "content": user},
  ]


def compact_old_tool_outputs(messages, keep_turns=COMPACT_KEEP_TURNS):
  """[U10] Compacts stale tool outputs older than `keep_turns` assistant turns."""
  assistant_idxs = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
  if len(assistant_idxs) <= keep_turns:
    return 0
  cutoff = assistant_idxs[-keep_turns]
  compacted = 0
  for i in range(cutoff):
    m = messages[i]
    if m.get("role") != "tool":
      continue
    c = m.get("content") or ""
    if (
        len(c) <= COMPACT_MIN_CHARS
        or c.startswith("[compacted old tool output:")
        or QA_REPORT_RE.search(c)
    ):
      continue
    head = " ".join(c[:180].splitlines()).strip()
    m["content"] = (
        f"[compacted old tool output: {len(c)} chars; head: {head} ...;"
        " inspect /tmp/_ple_wbs.md or /tmp/_input_contract.json if needed]"
    )
    compacted += 1
  return compacted


async def agent(
    session,
    messages,
    tools,
    mcp_map,
    read_only_tools,
    until,
    final=False,
    require_qa_report_for_pass=False,
    mcp_catalog=None,
    req_state=None,
    effort=None,
    read_tracker=None,
    ledger=None,
):
  """Runs the tool-calling loop with compaction, loop guard, and QA_REPORT gate."""
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  ran_bash = False
  qa_report_passed = False
  last_sig, repeat_count = None, 0
  last_err_sig, stuck_err_count = "", 0
  compact_next = False
  while True:
    if req_state is not None:
      if MAX_REQUESTS_PER_TASK and req_state["count"] >= MAX_REQUESTS_PER_TASK:
        raise QuotaExhaustedError(
            f"MAX_REQUESTS_PER_TASK ({MAX_REQUESTS_PER_TASK}) reached"
        )
      if MIN_CALL_INTERVAL_SEC > 0 and req_state["last_ts"] > 0:
        gap = MIN_CALL_INTERVAL_SEC - (time.monotonic() - req_state["last_ts"])
        if gap > 0:
          await asyncio.sleep(gap)
    compact_old_tool_outputs(messages)
    prune_old_images(messages)
    left = session.time_left()
    wrap_up = left is not None and left < until
    if compact_next and not wrap_up:
      compact_next = False
      await summarize_compact(session, messages)
    if wrap_up and messages[-1:] != [WRAP_UP]:
      messages.append(dict(WRAP_UP))
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    try:
      if req_state is not None:
        req_state["count"] += 1
        req_state["last_ts"] = time.monotonic()
      reply = await stream_completion(
          session, messages, tools, wrap_up, timeout, final, head, effort=effort
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return session.final_message if final and session.final_message else head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      if getattr(exc, "status_code", None) == 429:
        await session.log(
            f"[WARN] graceful quota wrap-up after 429 retries: {str(exc)[:180]}"
        )
        raise QuotaExhaustedError(str(exc)[:200]) from exc
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      if (reply.usage.prompt_tokens or 0) > COMPACT_AT_TOKENS:
        compact_next = True
    cut = reply.finish == "length"
    text = head + reply.text
    if final and text:
      session.final_message = text
    calls = reply.tool_calls()
    turn = reply.to_turn(include_calls=not wrap_up and bool(calls))
    if wrap_up or not calls:
      turn.pop("tool_calls", None)
      # [U1]/[U19]/[U20] Code-enforced Verifier Gate
      if (
          require_qa_report_for_pass
          and not wrap_up
          and not qa_report_passed
          and text.strip("*_. \r\n\t").upper() in ("", "PASS")
          and nudges < MAX_NUDGES
      ):
        nudges += 1
        if reply.text or reply.reasoning or reply.extra:
          messages.append(turn)
        reason = (
            "without running any `bash` Python audit script"
            if not ran_bash
            else (
                "without printing a valid 5-module `QA_REPORT`"
                " (`ITEMS_CHECKED: N > 0`, `HARD_CHECKS_FAILED: 0`,"
                " `CHECK_FAMILIES_COVERED: Y/Y`, `PARSER_RELOAD_OK: YES|N/A`,"
                " `MODULE_GENERIC: PASS`, and zero `FAIL` on branch modules)"
            )
        )
        messages.append({
            "role": "user",
            "content": (
                f"Rejected: you replied PASS {reason}. You MUST write and run"
                " an independent `/tmp/_qa_audit.py` via `bash` reading final"
                " deliverables from disk and printing `QA_REPORT` with"
                " `ITEMS_CHECKED: <N > 0>` and `HARD_CHECKS_FAILED: 0` (or"
                " list exact failures if any check fails)."
            ),
        })
        continue
      if reply.text or reply.reasoning or reply.extra:
        messages.append(turn)
      if wrap_up or (reply.text and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in calls:
      if call["function"]["name"] == "bash":
        ran_bash = True
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )

    # Loop guard for repeated identical single tool calls
    sig = (
        (calls[0]["function"]["name"], calls[0]["function"]["arguments"])
        if len(calls) == 1
        else None
    )
    if sig is not None and sig == last_sig:
      repeat_count += 1
    else:
      last_sig, repeat_count = sig, 1

    if repeat_count >= MAX_REPEAT_CALLS:
      results = [
          "error: repeated identical tool call blocked by loop guard; change"
          " your approach or inspect the error."
      ]
    else:
      results = await asyncio.gather(
          *(
              run_tool(
                  session,
                  call["function"],
                  mcp_map,
                  read_only_tools,
                  mcp_catalog=mcp_catalog,
                  read_tracker=read_tracker,
                  ledger=ledger,
              )
              for call in calls
          )
      )
    if ledger is not None:
      await ledger.mirror(session)
    images = []
    for call, content in zip(calls, results):
      if isinstance(content, tuple):
        content, url = content
        images.append((content, url))
      if (
          require_qa_report_for_pass
          and call["function"]["name"] == "bash"
          and qa_report_ok(content)
      ):
        qa_report_passed = True
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
      err_sig = _error_signature(content)
      if err_sig:
        if err_sig == last_err_sig:
          stuck_err_count += 1
        else:
          last_err_sig, stuck_err_count = err_sig, 1
        if stuck_err_count >= STUCK_ERROR_LIMIT:
          stuck_err_count = 0
          messages[-1]["content"] += (
              "\n[STUCK_PIVOT: 4 consecutive failures with the same error"
              " signature. Stop repeating this patch — write a brief 5-Why,"
              " inspect library API/docs, or pivot to a different solver/method.]"
          )
      else:
        last_err_sig, stuck_err_count = "", 0
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )
    for info, url in images:
      messages.append({
          "role": "user",
          "content": [
              {"type": "text", "text": f"[view_image result] {info}"},
              {"type": "image_url", "image_url": {"url": url}},
          ],
      })


async def solve(session):
  """Executes MCP discovery, Input Analysis Planner, Worker, and Code-Gated QA Mapper loop."""
  mcp_map, mcp_defs, mcp_catalog = await init_mcp(session)
  read_only_tools = READ_ONLY_BASE + mcp_defs
  planner_tools = READ_ONLY_BASE + PLANNER_EXTRA + mcp_defs
  worker_tools = READ_ONLY_BASE + WORKER_EXTRA + mcp_defs
  verifier_tools = READ_ONLY_BASE + VERIFIER_EXTRA + mcp_defs

  total = session.time_left()

  def until(share):
    return 0 if total is None else total * share

  def time_for(wrap_up):
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  task = session.instruction
  summary = ""
  req_state = {"count": 0, "last_ts": 0.0}
  read_tracker = set()
  ledger = Ledger()
  pre_ingest_summary = await pre_ingest_workspace(session)
  await ledger.load_manifest(session)
  await ledger.mirror(session)
  try:
    ledger.set_phase(Phase.PLAN)
    plan_input = (
        f"{task}\n\n## Deterministic Pre-Ingestion Summary (`/tmp/_workspace_index/`)\n"
        f"{pre_ingest_summary or '(index unavailable; run find)'}"
    )
    plan = await agent(
        session,
        conversation(PLANNER, session, plan_input),
        planner_tools,
        mcp_map,
        read_only_tools,
        until(1 - PLAN_SHARE),
        mcp_catalog=mcp_catalog,
        req_state=req_state,
        read_tracker=read_tracker,
        ledger=ledger,
    )
    await session.log(f"plan: {plan[:1000]}")
    ledger.set_phase(Phase.WORK)
    await ledger.mirror(session)
    work = conversation(
        WORKER,
        session,
        f"{task}\n\n## Deterministic Pre-Ingestion Summary\n{pre_ingest_summary}\n\n"
        f"## Engineering Blueprint\n{plan}",
    )
    summary = await agent(
        session,
        work,
        worker_tools,
        mcp_map,
        read_only_tools,
        until(CHECK_SHARE),
        final=True,
        mcp_catalog=mcp_catalog,
        req_state=req_state,
        read_tracker=read_tracker,
        ledger=ledger,
    )
    passed = False
    seen_failed_hashes = set()
    prev_state = None
    stagnant_rounds = 0
    for _ in range(MAX_FIX_ROUNDS):
      if not time_for(until(CHECK_SHARE / 2)):
        break
      curr_state = await snapshot_deliverable_state(session)
      repair_delta = format_state_diff(prev_state, curr_state)
      shash = curr_state.get("state_hash") or ""
      oscillation_note = ""
      if shash and shash in seen_failed_hashes:
        oscillation_note = (
            f"\n[OSCILLATION_ALERT]: Deliverable state hash {shash} matches a"
            " PREVIOUSLY FAILED round! Do NOT revert to or repeat this dead state."
        )
        stagnant_rounds += 1
      elif prev_state is not None and "NO_FILES_CHANGED" in repair_delta:
        stagnant_rounds += 1
      else:
        stagnant_rounds = 0
      prev_state = curr_state

      parser_audit = await run_deterministic_parser_audit(session)
      coverage_audit = await build_source_coverage_audit(session, read_tracker)
      gates_ok, gate_results = await run_all_audit_gates(
          session, ledger, parser_audit
      )
      gate_report = format_gate_report(gate_results)
      await session.log(
          f"[U28-U32] deterministic_gates all_ok={gates_ok}:"
          f" {gate_report[:600]}"
      )

      ledger.set_phase(Phase.AUDIT)
      await ledger.mirror(session)
      review = (
          f"## Task\n{task}\n\n## Engineering Blueprint\n{plan}\n\n"
          f"## Deterministic Code Gates (Python-Enforced)\n{gate_report}\n\n"
          f"## Deterministic Source Reading Coverage Audit\n{coverage_audit}\n\n"
          f"## Deterministic Repair Delta\n{repair_delta}{oscillation_note}\n\n"
          f"## Deterministic Native Parser Audit\n{parser_audit}\n\n"
          f"## The engineer's summary\n{summary}"
      )
      verdict = await agent(
          session,
          conversation(VERIFIER, session, review),
          verifier_tools,
          mcp_map,
          read_only_tools,
          until(CHECK_SHARE / 2),
          require_qa_report_for_pass=True,
          mcp_catalog=mcp_catalog,
          req_state=req_state,
          ledger=ledger,
      )
      await session.log(f"verifier: {verdict[:1000]}")
      verdict_pass = verdict.strip("*_. \r\n\t").upper() == "PASS"
      # [U28-U32] Code decides final PASS: override model PASS if any deterministic gate failed
      passed = verdict_pass and gates_ok
      if passed or not time_for(WRAP_UP_SEC):
        if not passed and not gates_ok:
          await session.log(
              f"[GATE_BLOCKED] time/budget exhausted with red deterministic"
              f" gates; preserving best deliverables on disk.\n{gate_report}"
          )
        break
      if verdict_pass and not gates_ok:
        await session.log(
            "[U28-U32] Verifier replied PASS but deterministic code gates"
            " FAILED -> forcing repair loop."
        )
        verdict = (
            "CODE-ENFORCED GATE OVERRIDE (Verifier replied PASS, but Python"
            " deterministic gates FAILED — you MUST fix every [FAIL] item"
            f" below):\n{gate_report}"
        )
      elif not gates_ok:
        verdict = f"{gate_report}\n\n{verdict}"

      if shash:
        seen_failed_hashes.add(shash)
      if stagnant_rounds >= MAX_STAGNANT_ROUNDS:
        await session.log(
            f"[U27] auto-bailout: {stagnant_rounds} stagnant/oscillating repair"
            " rounds; stopping repair loop to preserve budget"
        )
        break
      # Role 5: Fresh-context 5-Why Root-Cause Analyst (skippable on tight free quotas)
      root_cause_brief = ""
      if (
          not DISABLE_5Y_ANALYST
          and (not MAX_REQUESTS_PER_TASK or req_state["count"] + 6 < MAX_REQUESTS_PER_TASK)
          and time_for(WRAP_UP_SEC + 120)
      ):
        ledger.set_phase(Phase.ANALYST)
        rc_prompt = (
            f"## Task\n{task}\n\n## Engineering Blueprint\n{plan}\n\n"
            f"## Deterministic Code Gates\n{gate_report}\n\n"
            f"## Deterministic Repair Delta\n{repair_delta}{oscillation_note}\n\n"
            f"## Deterministic Parser Audit\n{parser_audit}\n\n"
            f"## QA Verifier Gaps\n{verdict}"
        )
        root_cause_brief = await agent(
            session,
            conversation(REPAIR_ANALYST, session, rc_prompt),
            read_only_tools,
            mcp_map,
            read_only_tools,
            WRAP_UP_SEC + 90,
            mcp_catalog=mcp_catalog,
            req_state=req_state,
            ledger=ledger,
        )
        await session.log(f"repair_analyst_5y: {root_cause_brief[:800]}")
      ledger.set_phase(Phase.WORK)
      await ledger.mirror(session)
      work.append({
          "role": "user",
          "content": (
              "REPAIR REQUIRED — Deterministic code gates / independent QA"
              f" found these gaps:\n{verdict}\n\n"
              + (
                  f"## Fresh-Context 5-Why (5Y) Root-Cause Analysis (Role 5)\n"
                  f"{root_cause_brief}\n\n"
                  if root_cause_brief
                  else (
                      "MANDATORY 5-WHY (5Y) REPAIR PROTOCOL: Before editing any"
                      " code, write a brief 5-Why trace (Symptom -> Why 1..5 ->"
                      " Root Cause + Coupled Constraints Affected) in"
                      " `/tmp/_ple_wbs.md`.\n\n"
                  )
              )
              + "Fix EVERY listed root cause with edit_file/write_file (or"
              " view_image/waive_sheet/resolve_conflict for Ledger gates),"
              " re-run ALL coupled checks, and reply with your updated summary."
          ),
      })
      summary = (
          await agent(
              session,
              work,
              worker_tools,
              mcp_map,
              read_only_tools,
              WRAP_UP_SEC,
              final=True,
              mcp_catalog=mcp_catalog,
              req_state=req_state,
              read_tracker=read_tracker,
              ledger=ledger,
          )
          or summary
      )

    # [U12]/[U32] Use remaining budget toward ideal, protected by tamper-proof in-memory Pass-1 tarball.
    left = session.time_left()
    if (
        not DISABLE_IMPROVE_PASS
        and passed
        and total
        and left is not None
        and left > IMPROVE_MIN_SHARE * total
        and (
            await capture_pass1_tarball(session, ledger)
            or await snapshot_workdir(session)
        )
    ):
      good_summary = summary
      ledger.set_phase(Phase.WORK)
      await ledger.mirror(session)
      work.append({
          "role": "user",
          "content": (
              f"Independent QA and all code gates passed with about {int(left // 60)} minutes"
              " left. The target is the ideal score (every requirement met,"
              " every hard gate passed, objective at its best). Priority 1"
              " (Rules, Regulations & Safety) remains non-negotiable. Use the"
              " remaining time like a senior reviewer: (1) re-derive every"
              " hard gate a second, independent way and fix anything"
              " borderline; (2) apply the best offline SOTA solver/method to"
              " push completeness and objective from benchmark toward ideal"
              " without breaking any safety gate; (3) re-run your self-grader"
              " and verification script. A tamper-proof snapshot of the passing"
              " Pass-1 deliverables is held in orchestrator memory and will be"
              " restored automatically if any gate or QA check regresses."
              " Reply with your updated summary."
          ),
      })
      improved = await agent(
          session,
          work,
          worker_tools,
          mcp_map,
          read_only_tools,
          WRAP_UP_SEC + IMPROVE_VERIFY_SHARE * total,
          final=True,
          mcp_catalog=mcp_catalog,
          req_state=req_state,
          read_tracker=read_tracker,
          ledger=ledger,
      )
      verdict2 = ""
      gates_ok2 = False
      if time_for(WRAP_UP_SEC + 60):
        parser_audit2 = await run_deterministic_parser_audit(session)
        gates_ok2, gate_results2 = await run_all_audit_gates(
            session, ledger, parser_audit2
        )
        gate_report2 = format_gate_report(gate_results2)
        ledger.set_phase(Phase.AUDIT)
        await ledger.mirror(session)
        review = (
            f"## Task\n{task}\n\n## Engineering Blueprint\n{plan}\n\n"
            f"## Deterministic Code Gates (Pass-2 Regression Check)\n{gate_report2}\n\n"
            f"## Deterministic Native Parser Audit\n{parser_audit2}\n\n"
            f"## The engineer's summary\n{improved or good_summary}"
        )
        verdict2 = await agent(
            session,
            conversation(VERIFIER, session, review),
            verifier_tools,
            mcp_map,
            read_only_tools,
            WRAP_UP_SEC + 60,
            require_qa_report_for_pass=True,
            mcp_catalog=mcp_catalog,
            req_state=req_state,
            ledger=ledger,
        )
        await session.log(
            f"verifier (improve): gates_ok={gates_ok2} verdict={verdict2[:1000]}"
        )
      if gates_ok2 and verdict2.strip("*_. \r\n\t").upper() == "PASS":
        summary = improved or good_summary
      else:
        await session.log(
            "[U32] Pass-2 regression detected -> restoring verified Pass-1 baseline"
        )
        restored = await restore_pass1_tarball(session, ledger)
        if not restored:
          await restore_workdir(session)
        summary = good_summary
        session.final_message = good_summary
    ledger.set_phase(Phase.DONE)
    await ledger.mirror(session)
  except QuotaExhaustedError as exc:
    await session.log(
        f"[WARN] returning partial deliverables gracefully after 429: {exc}"
    )
    return (
        summary
        or session.final_message
        or "Wrapped up gracefully after API rate-limit exhaustion; inspect"
        " deliverables written on disk."
    )
  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)
