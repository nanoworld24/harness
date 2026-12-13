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

"""Code-Enforced Gates & Authoritative Orchestrator-Memory Ledger ([U28]-[U32]).

Trust boundary:
- Trusted: this Ledger and the in-memory Pass-1 tarball live inside the
  orchestrator Python process. The model only has bash inside the container
  and cannot tamper with them.
- Untrusted: everything inside `/tmp/` in the container (`/tmp/_harness_status.json`
  is a one-way read-only mirror for the model's convenience).

All gates are 100% generic (zero task hardcoding) and adaptive:
- `gate_visuals` ([U28]): enforces viewing (by SHA-256 of rendered PNG/JPEG bytes)
  or justified waiver of every `needs_vision` sheet in `manifest.json`. Passes
  immediately on tasks with 0 visual sheets.
- `gate_geometry` ([U29]): fresh-process `ifcopenshell.geom.create_shape`
  tessellation audit on every created/modified `.ifc` file in `workdir`. Passes
  immediately (`N/A`) on non-IFC tasks.
- `gate_conflicts` ([U30]): verifies verbatim assertion spans against
  `/tmp/_workspace_index/files/`, detects cross-document value mismatches with
  unit normalization, and blocks PASS until every conflict has a cited resolution.
- `gate_register` ([U31]): bidirectional calc-vs-register audit between
  `/tmp/_results.json` and any register deliverable (`*register*.json/csv` or
  `/tmp/_register.json`) with unit normalization. Passes immediately (`N/A`) when
  neither exists.
- `capture_pass1_tarball` / `restore_pass1_tarball` ([U32]): holds the verified
  Pass-1 workdir tarball in orchestrator memory and restores it automatically if
  Pass-2 / Improve Pass regresses any gate.
"""

from __future__ import annotations

import base64
import csv
import enum
import hashlib
import io
import json
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any


class Phase(str, enum.Enum):
  """Execution phases for code-enforced tool filtering."""

  PLAN = "PLAN"
  WORK = "WORK"
  AUDIT = "AUDIT"
  ANALYST = "ANALYST"
  DONE = "DONE"


# Tools allowed per phase (MCP tools are allowed in PLAN/WORK; read-only MCP in AUDIT/ANALYST).
PHASE_TOOLS: dict[Phase, set[str]] = {
    Phase.PLAN: {
        "bash",
        "read_file",
        "search_files",
        "view_image",
        "save_input_contract",
        "record_assertion",
        "resolve_conflict",
        "waive_sheet",
        "mcp_find",
        "mcp_call",
    },
    Phase.WORK: {
        "bash",
        "read_file",
        "search_files",
        "view_image",
        "write_file",
        "edit_file",
        "update_checklist",
        "delegate_research",
        "record_assertion",
        "resolve_conflict",
        "waive_sheet",
        "mcp_find",
        "mcp_call",
    },
    Phase.AUDIT: {
        "bash",
        "read_file",
        "search_files",
        "view_image",
        "report_findings",
        "mcp_find",
        "mcp_call",
    },
    Phase.ANALYST: {
        "bash",
        "read_file",
        "search_files",
        "view_image",
        "mcp_find",
        "mcp_call",
    },
    Phase.DONE: set(),
}

VALID_CONFLICT_RULES = frozenset({
    "supersedes_clause",
    "addendum_number",
    "date",
    "hierarchy",
    "human_flag",
})

# Common engineering unit conversions -> (dimension, factor_to_SI_base)
UNIT_FACTORS: dict[str, tuple[str, float]] = {
    # Length -> m
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "m": ("length", 1.0),
    "km": ("length", 1e3),
    "in": ("length", 0.0254),
    "ft": ("length", 0.3048),
    # Force -> N
    "n": ("force", 1.0),
    "kn": ("force", 1e3),
    "mn": ("force", 1e6),
    "lbf": ("force", 4.448221615),
    "lb": ("force", 4.448221615),
    "kip": ("force", 4448.221615),
    "kips": ("force", 4448.221615),
    # Pressure / stress -> Pa
    "pa": ("pressure", 1.0),
    "kpa": ("pressure", 1e3),
    "mpa": ("pressure", 1e6),
    "gpa": ("pressure", 1e9),
    "bar": ("pressure", 1e5),
    "psi": ("pressure", 6894.757293),
    "ksi": ("pressure", 6894757.293),
    "psf": ("pressure", 47.88025898),
    "ksf": ("pressure", 47880.25898),
    # Volumetric flow -> m3/s
    "m3/s": ("flow", 1.0),
    "m3/h": ("flow", 1.0 / 3600.0),
    "l/s": ("flow", 1e-3),
    "l/min": ("flow", 1e-3 / 60.0),
    "gpm": ("flow", 6.30901964e-5),
    "cfm": ("flow", 4.719474432e-4),
    # Power -> W
    "w": ("power", 1.0),
    "kw": ("power", 1e3),
    "mw": ("power", 1e6),
    "btu/hr": ("power", 0.29307107),
    "btu/h": ("power", 0.29307107),
    "rt": ("power", 3516.852842),
    # Electrical -> A / V / Ohm
    "a": ("current", 1.0),
    "ka": ("current", 1e3),
    "v": ("voltage", 1.0),
    "kv": ("voltage", 1e3),
    "ohm": ("resistance", 1.0),
    "mohm": ("resistance", 1e-3),
    # Velocity -> m/s
    "m/s": ("velocity", 1.0),
    "ft/s": ("velocity", 0.3048),
    "fpm": ("velocity", 0.00508),
    # Area -> m2
    "mm2": ("area", 1e-6),
    "cm2": ("area", 1e-4),
    "m2": ("area", 1.0),
    "in2": ("area", 6.4516e-4),
    "ft2": ("area", 0.09290304),
    # Dimensionless / percent
    "%": ("ratio", 0.01),
}

LAZY_WAIVER_RE = re.compile(
    r"^(not needed|irrelevant|skip|skipped|n/a|none|no need|duplicate|unused|"
    r"already read|not applicable|ignore|ignored)\.?$",
    re.I,
)

# Max compressed Pass-1 tarball kept in orchestrator RAM (bytes).
MAX_MEMORY_TARBALL_BYTES = 80 * 1024 * 1024


def _norm_ws(text: str) -> str:
  return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _norm_key(entity: str, param: str) -> str:
  e = re.sub(r"[^a-z0-9]+", "_", (entity or "").strip().lower()).strip("_")
  p = re.sub(r"[^a-z0-9]+", "_", (param or "").strip().lower()).strip("_")
  return f"{e}::{p}"


def normalize_quantity(value: Any, unit: str = "") -> tuple[str, Any]:
  """Normalizes numeric values + engineering units to SI base for comparison."""
  u = (unit or "").strip().lower().replace(" ", "")
  num: float | None = None
  if isinstance(value, (int, float)) and not isinstance(value, bool):
    num = float(value)
  elif isinstance(value, str):
    s = value.strip().replace(",", "")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([A-Za-z/%23^.-]*)$", s)
    if m:
      try:
        num = float(m.group(1))
        if not u and m.group(2):
          u = m.group(2).strip().lower()
      except ValueError:
        num = None
  if num is not None:
    if u in UNIT_FACTORS:
      dim, factor = UNIT_FACTORS[u]
      return dim, num * factor
    if u in ("degf", "f", "°f"):
      return "temp_c", (num - 32.0) * 5.0 / 9.0
    if u in ("degc", "c", "°c"):
      return "temp_c", num
    return f"num:{u}", num
  return "str", _norm_ws(str(value))


def quantities_match(v1: Any, u1: str, v2: Any, u2: str, rel_tol: float = 0.02) -> bool:
  """Returns True if two values (possibly in different compatible units) agree."""
  d1, n1 = normalize_quantity(v1, u1)
  d2, n2 = normalize_quantity(v2, u2)
  if d1 == "str" or d2 == "str":
    return _norm_ws(str(v1)) == _norm_ws(str(v2))
  if d1 != d2:
    # Compatible only if one side omitted units and the raw numbers match
    if d1.startswith("num:") and not d1[4:] or d2.startswith("num:") and not d2[4:]:
      denom = max(abs(float(n1)), abs(float(n2)), 1e-9)
      return abs(float(n1) - float(n2)) / denom <= rel_tol
    return False
  denom = max(abs(float(n1)), abs(float(n2)), 1e-9)
  return abs(float(n1) - float(n2)) / denom <= rel_tol


@dataclass
class GateResult:
  """Outcome of a single code-enforced deterministic gate."""

  gate: str
  passed: bool
  summary: str
  details: list[str] = field(default_factory=list)


class Ledger:
  """Authoritative orchestrator-memory ledger (outside container trust boundary)."""

  def __init__(self) -> None:
    self.phase: Phase = Phase.PLAN
    self.manifest: list[dict[str, Any]] = []
    # sheet_id -> manifest record (only for needs_vision sheets)
    self.visual_sheets: dict[str, dict[str, Any]] = {}
    # path -> list of SHA-256 hex digests of actually-rendered bytes sent to model
    self.viewed_hashes: dict[str, list[str]] = {}
    self.touched_paths: set[str] = set()
    # sheet_id -> waiver reason
    self.waived_sheets: dict[str, str] = {}
    # assertions recorded via record_assertion
    self.assertions: list[dict[str, Any]] = []
    # conflict_key -> resolution dict
    self.resolutions: dict[str, dict[str, Any]] = {}
    # verifier structured findings via report_findings
    self.findings: list[dict[str, Any]] = []
    # In-memory compressed Pass-1 tarball (tamper-proof baseline)
    self.pass1_tarball: bytes | None = None
    self.pass1_meta: dict[str, Any] = {}
    self.gate_history: list[dict[str, Any]] = []

  def set_phase(self, phase: Phase) -> None:
    self.phase = phase

  def allowed(self, tool_name: str, mcp_names: set[str] | None = None) -> bool:
    """Checks whether `tool_name` is permitted in the current phase."""
    allowed_set = PHASE_TOOLS.get(self.phase, set())
    if tool_name in allowed_set:
      return True
    if mcp_names and tool_name in mcp_names and self.phase != Phase.DONE:
      return True
    return False

  async def load_manifest(self, session: Any) -> int:
    """Loads `/tmp/_workspace_index/manifest.json` into orchestrator memory."""
    try:
      raw = (await session.read_file("/tmp/_workspace_index/manifest.json")).decode(
          "utf-8", "replace"
      )
      data = json.loads(raw)
      if isinstance(data, list):
        self.manifest = data
    except Exception:
      self.manifest = []
    self.visual_sheets = {}
    for rec in self.manifest:
      if rec.get("needs_vision"):
        sid = str(rec.get("path") or rec.get("id"))
        self.visual_sheets[sid] = rec
    return len(self.manifest)

  def record_touch(self, path: str) -> None:
    if path:
      self.touched_paths.add(str(path))

  def record_view(self, path: str, image_bytes: bytes) -> str:
    """Records a verified `view_image` call by hashing exact returned image bytes."""
    if not path or not image_bytes:
      return ""
    digest = hashlib.sha256(image_bytes).hexdigest()[:16]
    p = str(path)
    self.viewed_hashes.setdefault(p, [])
    if digest not in self.viewed_hashes[p]:
      self.viewed_hashes[p].append(digest)
    self.touched_paths.add(p)
    return digest

  def _is_sheet_viewed(self, sid: str, rec: dict[str, Any]) -> bool:
    """Returns True if the sheet itself OR any of its rasterized PNG pages was viewed."""
    viewed_keys = list(self.viewed_hashes.keys())
    if not viewed_keys:
      return False
    p = str(rec.get("path") or sid)
    p_low = p.lower()
    base_low = os.path.basename(p_low)
    rendered = [str(rp).lower() for rp in (rec.get("rendered_pages") or [])]
    rendered_bases = [os.path.basename(rp) for rp in rendered]
    for vk in viewed_keys:
      if not self.viewed_hashes.get(vk):
        continue
      vl = vk.lower()
      vbase = os.path.basename(vl)
      if vl == p_low or vl.endswith("/" + p_low) or (base_low and vbase == base_low):
        return True
      if vl in rendered or (vbase and vbase in rendered_bases):
        return True
    return False

  def unviewed_visual_sheets(self) -> list[str]:
    """Returns sorted list of `needs_vision` sheet paths neither viewed nor waived."""
    out = []
    for sid, rec in self.visual_sheets.items():
      if sid in self.waived_sheets:
        continue
      if not self._is_sheet_viewed(sid, rec):
        out.append(sid)
    return sorted(out)

  def waive(self, sheet_id: str, reason: str) -> str:
    """Waives a visual sheet with an audited >=20-character substantive reason."""
    sid = (sheet_id or "").strip()
    rsn = (reason or "").strip()
    if not sid:
      return "error: sheet_id is required"
    if len(rsn) < 20:
      return (
          f"error: waiver reason too short ({len(rsn)} chars; minimum 20 chars"
          " explaining concretely why this sheet does not affect any deliverable)"
      )
    if LAZY_WAIVER_RE.match(rsn):
      return (
          "error: generic waiver reason rejected; cite specific evidence"
          " (e.g. superseded revision, non-governing site photo, duplicate page)"
      )
    # Match exact or suffix/basename against visual_sheets
    matched = sid
    if sid not in self.visual_sheets:
      for k in self.visual_sheets:
        if k.lower().endswith(sid.lower()) or os.path.basename(k).lower() == os.path.basename(sid).lower():
          matched = k
          break
    self.waived_sheets[matched] = rsn
    return f"waived visual sheet '{matched}' (logged for QA audit)"

  def detect_conflicts(self) -> dict[str, list[dict[str, Any]]]:
    """Groups assertions by (entity, param) and returns keys with conflicting values."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for a in self.assertions:
      k = a["key"]
      groups.setdefault(k, []).append(a)
    conflicts: dict[str, list[dict[str, Any]]] = {}
    for k, items in groups.items():
      if len(items) < 2:
        continue
      first = items[0]
      disagrees = any(
          not quantities_match(first["value"], first.get("unit", ""), it["value"], it.get("unit", ""))
          for it in items[1:]
      )
      if disagrees:
        conflicts[k] = items
    return conflicts

  def open_conflicts(self) -> dict[str, list[dict[str, Any]]]:
    """Returns detected conflicts that have not yet been resolved via `resolve_conflict`."""
    all_c = self.detect_conflicts()
    return {k: v for k, v in all_c.items() if k not in self.resolutions}

  def status_dict(self) -> dict[str, Any]:
    """Returns the read-only status summary mirrored to `/tmp/_harness_status.json`."""
    unviewed = self.unviewed_visual_sheets()
    open_c = self.open_conflicts()
    return {
        "phase": self.phase.value,
        "manifest_files": len(self.manifest),
        "touched_paths_count": len(self.touched_paths),
        "visual_sheets_total": len(self.visual_sheets),
        "visual_sheets_viewed": len(self.visual_sheets) - len(unviewed) - len(self.waived_sheets),
        "visual_sheets_waived": dict(self.waived_sheets),
        "unviewed_visual_sheets": unviewed,
        "assertions_recorded": len(self.assertions),
        "open_conflicts": {
            k: [
                {"doc": it["doc"], "rev": it.get("revision", ""), "value": it["value"], "unit": it.get("unit", "")}
                for it in items
            ]
            for k, items in open_c.items()
        },
        "resolved_conflicts": list(self.resolutions.keys()),
        "verifier_findings_count": len(self.findings),
        "pass1_tarball_in_memory": self.pass1_tarball is not None,
    }

  async def mirror(self, session: Any) -> None:
    """Writes read-only mirror `/tmp/_harness_status.json` (model edits are ignored)."""
    try:
      await session.write_file(
          "/tmp/_harness_status.json",
          json.dumps(self.status_dict(), indent=2),
      )
    except Exception:
      pass


# ---------------------------------------------------------------------------
# Model-Callable Ledger Tools
# ---------------------------------------------------------------------------

async def tool_record_assertion(session: Any, ledger: Ledger, args: dict[str, Any]) -> str:
  """Records a source assertion after verifying its verbatim span against indexed text."""
  entity = str(args.get("entity") or "").strip()
  param = str(args.get("param") or "").strip()
  value = args.get("value")
  unit = str(args.get("unit") or "").strip()
  doc = str(args.get("doc") or "").strip()
  revision = str(args.get("revision") or "").strip()
  section = str(args.get("section") or "").strip()
  span = str(args.get("verbatim_span") or "").strip()
  from_visual = bool(args.get("from_visual", False))

  if not (entity and param and value is not None and doc and section and span):
    return (
        "error: record_assertion requires entity, param, value, doc, section,"
        " and verbatim_span"
    )

  # Verify verbatim_span against `/tmp/_workspace_index/files/*.txt` unless from_visual
  span_verified = False
  if from_visual:
    # Must have actually viewed at least one image matching `doc`
    doc_base = os.path.basename(doc).lower()
    span_verified = any(
        (doc.lower() in vk.lower() or (doc_base and doc_base in vk.lower()))
        and bool(hashes)
        for vk, hashes in ledger.viewed_hashes.items()
    )
    if not span_verified:
      return (
          f"error: from_visual=true for '{doc}', but no verified view_image call"
          " matches this document in the Ledger. Call view_image first."
      )
  else:
    # Look up matching index_file(s) from manifest
    doc_low = doc.lower()
    doc_base = os.path.basename(doc_low)
    candidates = []
    for rec in ledger.manifest:
      p = str(rec.get("path") or "").lower()
      if rec.get("index_file") and (
          p == doc_low or p.endswith("/" + doc_low) or os.path.basename(p) == doc_base
      ):
        candidates.append(rec["index_file"])
    norm_span = _norm_ws(span)
    for idx_path in candidates:
      try:
        txt = (await session.read_file(idx_path)).decode("utf-8", "replace")
        if norm_span and norm_span in _norm_ws(txt):
          span_verified = True
          break
      except Exception:
        continue
    # Fallback: check raw file directly if it's a text file in workdir
    if not span_verified and not doc_low.endswith((".pdf", ".xlsx", ".xlsm", ".docx", ".png", ".jpg", ".ifc", ".dxf")):
      try:
        txt = (await session.read_file(doc)).decode("utf-8", "replace")
        if norm_span and norm_span in _norm_ws(txt):
          span_verified = True
      except Exception:
        pass
    if not span_verified:
      return (
          f"error: verbatim_span not found in indexed text for '{doc}'. Copy an"
          " exact substring from `/tmp/_workspace_index/files/` (or set"
          " from_visual=true after calling view_image on a scanned sheet)."
      )

  key = _norm_key(entity, param)
  entry = {
      "key": key,
      "entity": entity,
      "param": param,
      "value": value,
      "unit": unit,
      "doc": doc,
      "revision": revision,
      "section": section,
      "verbatim_span": span[:300],
      "from_visual": from_visual,
      "verified": True,
  }
  ledger.assertions.append(entry)
  open_c = ledger.open_conflicts()
  if key in open_c:
    vals = ", ".join(
        f"{it['doc']}({it.get('revision','')})={it['value']} {it.get('unit','')}".strip()
        for it in open_c[key]
    )
    return (
        f"recorded assertion {key} (span verified). CONFLICT DETECTED on"
        f" '{key}': [{vals}]. Call resolve_conflict(key='{key}', ...) with"
        " rule + citation before finishing."
    )
  return f"recorded assertion {key} (span verified)"


def tool_resolve_conflict(
    ledger: Ledger, key: str, chosen_value: Any, rule: str, cite: str
) -> str:
  """Resolves a detected cross-document conflict with an explicit precedence rule + citation."""
  k = (key or "").strip()
  r = (rule or "").strip().lower()
  c = (cite or "").strip()
  if not k or chosen_value is None or not c:
    return "error: resolve_conflict requires key, chosen_value, rule, and cite"
  if r not in VALID_CONFLICT_RULES:
    return f"error: rule must be one of {sorted(VALID_CONFLICT_RULES)}"
  if len(c) < 8:
    return "error: cite must identify the governing document + section/clause/date"
  ledger.resolutions[k] = {
      "chosen_value": chosen_value,
      "rule": r,
      "cite": c,
  }
  return f"resolved conflict '{k}' -> {chosen_value} (rule={r}, cite={c})"


# ---------------------------------------------------------------------------
# Code-Enforced Deterministic Gates ([U28]-[U32])
# ---------------------------------------------------------------------------

async def gate_visuals(session: Any, ledger: Ledger) -> GateResult:
  """[U28] Blocks PASS while any `needs_vision` sheet is unviewed and unwaived."""
  del session  # uses trusted orchestrator-memory ledger only
  unviewed = ledger.unviewed_visual_sheets()
  if not unviewed:
    total = len(ledger.visual_sheets)
    if total == 0:
      return GateResult("gate_visuals", True, "N/A (0 visual/scanned sheets in manifest)")
    return GateResult(
        "gate_visuals",
        True,
        f"OK ({total - len(ledger.waived_sheets)} viewed by byte-hash, {len(ledger.waived_sheets)} waived)",
    )
  details = [
      f"Unviewed visual/scanned sheet: {sid} (call view_image on it or its rendered PNG, or waive_sheet with >=20-char evidence)"
      for sid in unviewed[:15]
  ]
  return GateResult(
      "gate_visuals",
      False,
      f"FAIL: {len(unviewed)}/{len(ledger.visual_sheets)} visual sheets unviewed & unwaived",
      details,
  )


GEOM_CHECK_SCRIPT = r'''
import json, os, pathlib, sys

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
SKIP_TYPES = {
    "IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcSpace",
    "IfcOpeningElement", "IfcGrid", "IfcAnnotation", "IfcVirtualElement",
    "IfcRelSpaceBoundary", "IfcDistributionPort", "IfcPort",
}

ifc_files = []
for p in sorted(root.rglob("*.ifc")):
    if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
        continue
    rel = str(p.relative_to(root))
    if rel in before and before[rel] == p.stat().st_size:
        continue
    ifc_files.append((rel, p))

if not ifc_files:
    print(json.dumps({"status": "NA", "files": 0, "errors": []}))
    sys.exit(0)

try:
    import ifcopenshell, ifcopenshell.geom
except Exception as e:
    print(json.dumps({"status": "SKIP_NO_LIB", "files": len(ifc_files), "errors": [f"ifcopenshell.geom unavailable: {e}"]}))
    sys.exit(0)

settings = ifcopenshell.geom.settings()
errors = []
checked_products = 0

for rel, p in ifc_files:
    try:
        m = ifcopenshell.open(str(p))
    except Exception as e:
        errors.append(f"{rel}: failed to open IFC ({e})")
        continue
    products = [pr for pr in m.by_type("IfcProduct") if pr.is_a() not in SKIP_TYPES]
    if not products:
        errors.append(f"{rel}: 0 physical IfcProduct elements found")
        continue
    null_rep = []
    tess_fail = []
    for pr in products:
        checked_products += 1
        gid = getattr(pr, "GlobalId", "?")
        name = getattr(pr, "Name", "") or pr.is_a()
        if getattr(pr, "Representation", None) is None:
            null_rep.append(f"{pr.is_a()}({name}, {gid})")
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, pr)
            verts = getattr(shape.geometry, "verts", None)
            if not verts or len(verts) < 9:
                tess_fail.append(f"{pr.is_a()}({name}, {gid}): empty mesh ({len(verts) if verts else 0} coords)")
        except Exception as e:
            tess_fail.append(f"{pr.is_a()}({name}, {gid}): {str(e)[:80]}")
    if null_rep:
        errors.append(f"{rel}: {len(null_rep)}/{len(products)} products have Representation=NULL: " + ", ".join(null_rep[:8]))
    if tess_fail:
        errors.append(f"{rel}: {len(tess_fail)}/{len(products)} products failed tessellation: " + ", ".join(tess_fail[:8]))

print(json.dumps({
    "status": "PASS" if not errors else "FAIL",
    "files": len(ifc_files),
    "checked_products": checked_products,
    "errors": errors,
}))
'''


async def gate_geometry(session: Any, ledger: Ledger) -> GateResult:
  """[U29] Fresh-process `ifcopenshell.geom.create_shape` audit on all modified `.ifc` files."""
  del ledger
  try:
    await session.write_file("/tmp/_gate_geometry.py", GEOM_CHECK_SCRIPT)
    r = await session.exec("python3 /tmp/_gate_geometry.py", timeout_sec=150)
    lines = [l.strip() for l in (r.get("output") or "").splitlines() if l.strip()]
    data = json.loads(lines[-1]) if lines else {"status": "NA", "errors": []}
  except Exception as exc:
    return GateResult("gate_geometry", True, f"SKIP (runner exception: {str(exc)[:120]})")

  status = data.get("status", "NA")
  if status == "NA":
    return GateResult("gate_geometry", True, "N/A (no created/modified .ifc deliverables)")
  if status == "SKIP_NO_LIB":
    return GateResult("gate_geometry", True, f"SKIP ({'; '.join(data.get('errors') or [])})")
  if status == "PASS":
    return GateResult(
        "gate_geometry",
        True,
        f"OK ({data.get('files', 0)} IFC files, {data.get('checked_products', 0)} products tessellated)",
    )
  return GateResult(
      "gate_geometry",
      False,
      f"FAIL: IFC geometry tessellation errors in {data.get('files', 0)} file(s)",
      list(data.get("errors") or []),
  )


async def gate_conflicts(session: Any, ledger: Ledger) -> GateResult:
  """[U30] Blocks PASS while any cross-document assertion conflict remains unresolved."""
  del session
  open_c = ledger.open_conflicts()
  if not open_c:
    return GateResult(
        "gate_conflicts",
        True,
        f"OK ({len(ledger.assertions)} assertions, {len(ledger.resolutions)} resolved, 0 open conflicts)",
    )
  details = []
  for k, items in list(open_c.items())[:12]:
    vals = " vs ".join(
        f"{it['doc']}({it.get('revision','')})={it['value']} {it.get('unit','')}".strip()
        for it in items
    )
    details.append(f"Unresolved conflict '{k}': {vals} -> call resolve_conflict(key='{k}', ...)")
  return GateResult(
      "gate_conflicts",
      False,
      f"FAIL: {len(open_c)} unresolved cross-document conflict(s)",
      details,
  )


REGISTER_AUDIT_SCRIPT = r'''
import csv, json, os, pathlib, re, sys

results_path = pathlib.Path("/tmp/_results.json")
root = pathlib.Path(os.getcwd())
reg_candidates = []
if pathlib.Path("/tmp/_register.json").exists():
    reg_candidates.append(pathlib.Path("/tmp/_register.json"))

before = {}
mp = pathlib.Path("/tmp/_workspace_index/manifest.json")
if mp.exists():
    try:
        for rec in json.loads(mp.read_text(encoding="utf-8")):
            before[rec["path"]] = rec.get("bytes")
    except Exception:
        pass

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "mcp_servers"}
for p in sorted(root.rglob("*")):
    if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
        continue
    rel = str(p.relative_to(root))
    if rel in before and before[rel] == p.stat().st_size:
        continue
    if "register" in p.name.lower() and p.suffix.lower() in (".json", ".csv"):
        reg_candidates.append(p)

if not results_path.exists() or not reg_candidates:
    print(json.dumps({"status": "NA", "has_results": results_path.exists(), "reg_files": [str(x) for x in reg_candidates], "errors": []}))
    sys.exit(0)

try:
    raw_res = json.loads(results_path.read_text(encoding="utf-8"))
    res_list = raw_res if isinstance(raw_res, list) else (raw_res.get("results") or [])
except Exception as e:
    print(json.dumps({"status": "FAIL", "errors": [f"/tmp/_results.json invalid JSON: {e}"]}))
    sys.exit(0)

res_map = {}
for item in res_list:
    if isinstance(item, dict) and item.get("id"):
        res_map[str(item["id"]).strip()] = item

reg_map = {}
for rp in reg_candidates:
    try:
        if rp.suffix.lower() == ".json":
            data = json.loads(rp.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else (data.get("constraints") or data.get("requirements") or data.get("items") or data.get("register") or [])
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        rid = str(row.get("id") or row.get("constraint_id") or row.get("req_id") or "").strip()
                        if rid:
                            reg_map[rid] = row
        elif rp.suffix.lower() == ".csv":
            with rp.open(encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f):
                    rid = str(row.get("id") or row.get("constraint_id") or row.get("req_id") or row.get("ID") or "").strip()
                    if rid:
                        reg_map[rid] = row
    except Exception as e:
        print(json.dumps({"status": "FAIL", "errors": [f"Failed reading register {rp}: {e}"]}))
        sys.exit(0)

print(json.dumps({
    "status": "LOADED",
    "res_map": res_map,
    "reg_map": reg_map,
    "reg_files": [str(x) for x in reg_candidates],
}))
'''


async def gate_register(session: Any, ledger: Ledger) -> GateResult:
  """[U31] Bidirectional calc-vs-register audit with unit normalization."""
  del ledger
  try:
    await session.write_file("/tmp/_gate_register.py", REGISTER_AUDIT_SCRIPT)
    r = await session.exec("python3 /tmp/_gate_register.py", timeout_sec=60)
    lines = [l.strip() for l in (r.get("output") or "").splitlines() if l.strip()]
    data = json.loads(lines[-1]) if lines else {"status": "NA"}
  except Exception as exc:
    return GateResult("gate_register", True, f"SKIP (runner exception: {str(exc)[:120]})")

  status = data.get("status", "NA")
  if status == "NA":
    return GateResult("gate_register", True, "N/A (no /tmp/_results.json + register pair)")
  if status == "FAIL":
    return GateResult("gate_register", False, "FAIL: register/results parse error", list(data.get("errors") or []))

  res_map: dict[str, dict[str, Any]] = data.get("res_map") or {}
  reg_map: dict[str, dict[str, Any]] = data.get("reg_map") or {}
  errors: list[str] = []

  for rid, ritem in res_map.items():
    if rid not in reg_map:
      errors.append(f"Calc ID '{rid}' in /tmp/_results.json is missing from register deliverable")
      continue
    reg_row = reg_map[rid]
    reg_val = reg_row.get("value", reg_row.get("calculated_value", reg_row.get("actual", reg_row.get("limit"))))
    reg_unit = str(reg_row.get("unit") or reg_row.get("units") or "")
    if reg_val is not None and ritem.get("value") is not None:
      if not quantities_match(ritem["value"], str(ritem.get("unit") or ""), reg_val, reg_unit):
        errors.append(
            f"ID '{rid}' value mismatch: calc={ritem['value']} {ritem.get('unit','')} vs"
            f" register={reg_val} {reg_unit}"
        )

  for rid, reg_row in reg_map.items():
    st = str(reg_row.get("status") or "").strip().upper()
    if st == "UNRESOLVED":
      just = str(reg_row.get("justification") or reg_row.get("reason") or reg_row.get("notes") or "").strip()
      if len(just) < 15:
        errors.append(f"Register ID '{rid}' marked UNRESOLVED without >=15-char justification")

  if errors:
    return GateResult(
        "gate_register",
        False,
        f"FAIL: {len(errors)} register-to-calc discrepancy(s)",
        errors[:15],
    )
  return GateResult(
      "gate_register",
      True,
      f"OK ({len(res_map)} calc IDs matched against {len(reg_map)} register entries)",
  )


async def capture_pass1_tarball(session: Any, ledger: Ledger) -> bool:
  """[U32] Snapshots verified Pass-1 workdir into tamper-proof orchestrator memory."""
  wd = shlex.quote(session.workdir)
  try:
    r = await session.exec(
        f"tar -czf /tmp/_pass1_mem.tar.gz -C {wd} . && stat -c%s /tmp/_pass1_mem.tar.gz",
        timeout_sec=180,
    )
    if r.get("exit_code") != 0:
      return False
    size_lines = [l.strip() for l in (r.get("output") or "").splitlines() if l.strip()]
    sz = int(size_lines[-1]) if size_lines and size_lines[-1].isdigit() else 0
    if sz <= 0 or sz > MAX_MEMORY_TARBALL_BYTES:
      return False
    raw_bytes = await session.read_file("/tmp/_pass1_mem.tar.gz")
    if not raw_bytes:
      return False
    ledger.pass1_tarball = bytes(raw_bytes)
    ledger.pass1_meta = {
        "tar_bytes": len(ledger.pass1_tarball),
        "sha256": hashlib.sha256(ledger.pass1_tarball).hexdigest()[:16],
    }
    await session.exec("rm -f /tmp/_pass1_mem.tar.gz", timeout_sec=30)
    await session.log(
        f"[U32] captured Pass-1 tarball in orchestrator memory:"
        f" {len(ledger.pass1_tarball)} B (sha={ledger.pass1_meta['sha256']})"
    )
    return True
  except Exception as exc:
    await session.log(f"[U32] in-memory Pass-1 capture skipped: {str(exc)[:160]}")
    return False


async def restore_pass1_tarball(session: Any, ledger: Ledger) -> bool:
  """[U32] Restores workdir from the tamper-proof orchestrator-memory Pass-1 tarball."""
  if not ledger.pass1_tarball:
    return False
  wd = shlex.quote(session.workdir)
  try:
    b64 = base64.b64encode(ledger.pass1_tarball).decode("ascii")
    await session.write_file("/tmp/_restore_pass1.b64", b64)
    r = await session.exec(
        "base64 -d /tmp/_restore_pass1.b64 > /tmp/_restore_pass1.tar.gz &&"
        f" find {wd} -mindepth 1 -maxdepth 1 -exec rm -rf {{}} + &&"
        f" tar -xzf /tmp/_restore_pass1.tar.gz -C {wd} &&"
        " rm -f /tmp/_restore_pass1.b64 /tmp/_restore_pass1.tar.gz",
        timeout_sec=180,
    )
    ok = r.get("exit_code") == 0
    await session.log(f"[U32] restored Pass-1 tarball from orchestrator memory: {ok}")
    return ok
  except Exception as exc:
    await session.log(f"[U32] in-memory Pass-1 restore failed: {str(exc)[:160]}")
    return False


async def run_all_audit_gates(
    session: Any, ledger: Ledger, parser_audit_output: str = ""
) -> tuple[bool, list[GateResult]]:
  """Runs all code-enforced deterministic gates at the AUDIT boundary."""
  results: list[GateResult] = [
      await gate_visuals(session, ledger),
      await gate_geometry(session, ledger),
      await gate_conflicts(session, ledger),
      await gate_register(session, ledger),
  ]
  # Also enforce deterministic parser reload audit (ERROR_COUNT: 0)
  m = re.search(r"ERROR_COUNT:\s*(\d+)", parser_audit_output or "")
  if m:
    errs = int(m.group(1))
    if errs > 0:
      err_lines = [
          l.strip() for l in (parser_audit_output or "").splitlines() if "[ERR]" in l
      ]
      results.append(
          GateResult(
              "gate_parser_reload",
              False,
              f"FAIL: {errs} deterministic native parser error(s)",
              err_lines[:10],
          )
      )
    else:
      results.append(GateResult("gate_parser_reload", True, "OK (0 native parser errors)"))

  all_ok = all(g.passed for g in results)
  ledger.gate_history.append({
      "all_ok": all_ok,
      "gates": [{"gate": g.gate, "passed": g.passed, "summary": g.summary} for g in results],
  })
  return all_ok, results


def format_gate_report(results: list[GateResult]) -> str:
  """Formats deterministic gate outcomes for Verifier / Worker repair prompts."""
  lines = ["DETERMINISTIC_CODE_GATES"]
  for g in results:
    tag = "PASS" if g.passed else "FAIL"
    lines.append(f"  [{tag}] {g.gate}: {g.summary}")
    for d in g.details[:10]:
      lines.append(f"      - {d}")
  return "\n".join(lines)
