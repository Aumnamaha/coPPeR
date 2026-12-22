"""Tests for the 5-Rule Document Protocol engine and Qwen SFT generator.

Covers:
- inspect_document: .md headings, .xlsx sheets/formulas, .pdf pages, .dwg refusal
- create_backup: dated naming, same-day collision suffixes, custom backup dir
- apply_safe_edit: .md/.txt edit -> verify -> mirror SHA-256 sync
- apply_safe_edit: .docx style-preserving edit + backup + re-open verification
- apply_safe_edit: .xlsx formula preservation (refuses overwriting =SUM(...)
  unless allow_formula_overwrite=True)
- apply_safe_edit: .pdf direct edit refusal + sibling .docx detection
- apply_safe_edit: .dwg CAD refusal report
- scripts/generate_protocol_sft.py --offline-seed schema validation
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import make_test_client

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from document_protocol import (
    DocumentReport,
    EditResult,
    apply_safe_edit,
    create_backup,
    inspect_document,
)

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


@pytest.fixture()
def md_file(tmp_path: Path) -> Path:
    p = tmp_path / "report.md"
    p.write_text(
        "# Title\n\n## Intro\n\nBody text with Draft status.\n\n## Conclusion\n\nFinal words.\n",
        encoding="utf-8",
        newline="\n",
    )
    return p


@pytest.fixture()
def txt_file(tmp_path: Path) -> Path:
    p = tmp_path / "notes.txt"
    p.write_text("first line\nsecond line\n", encoding="utf-8", newline="\n")
    return p


@pytest.fixture()
def docx_file(tmp_path: Path) -> Path:
    from docx import Document

    p = tmp_path / "results.docx"
    doc = Document()
    doc.add_heading("Results", level=1)
    para = doc.add_paragraph()
    run = para.add_run("The Draft conclusion")
    run.bold = True
    doc.save(str(p))
    return p


@pytest.fixture()
def xlsx_file(tmp_path: Path) -> Path:
    import openpyxl

    p = tmp_path / "budget.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws["B1"] = 10
    ws["B2"] = 20
    ws["B3"] = 12
    ws["B4"] = "=SUM(B1:B3)"
    ws["C1"] = "label"
    wb.save(str(p))
    return p


@pytest.fixture()
def pdf_file(tmp_path: Path) -> Path:
    from pypdf import PdfWriter

    p = tmp_path / "contract.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with open(p, "wb") as f:
        writer.write(f)
    return p


@pytest.fixture()
def dwg_file(tmp_path: Path) -> Path:
    p = tmp_path / "floorplan.dwg"
    p.write_bytes(b"AC1027 binary dwg payload")
    return p


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Rule 1 — inspect_document
# ---------------------------------------------------------------------------


class TestInspectDocument:
    def test_markdown_headings(self, md_file: Path):
        report = inspect_document(md_file)
        assert isinstance(report, DocumentReport)
        assert report.exists and report.editable
        assert report.doc_type == "markdown"
        assert "Title" in report.headings
        assert "Conclusion" in report.headings
        assert report.text_stats["lines"] >= 5

    def test_txt_text_stats(self, txt_file: Path):
        report = inspect_document(txt_file)
        assert report.doc_type == "text"
        assert report.editable
        assert report.text_stats["chars"] > 0

    def test_xlsx_sheets_and_formulas(self, xlsx_file: Path):
        report = inspect_document(xlsx_file)
        assert report.doc_type == "xlsx"
        assert report.editable
        assert report.sheets == ["Sheet1"]
        assert report.formula_count == 1

    def test_pdf_page_count(self, pdf_file: Path):
        report = inspect_document(pdf_file)
        assert report.doc_type == "pdf"
        assert not report.editable
        assert report.refusal_reason == "pdf_direct_body_edit_refused"
        assert report.page_count == 2

    def test_dwg_marked_not_editable(self, dwg_file: Path):
        report = inspect_document(dwg_file)
        assert report.doc_type == "cad_binary"
        assert not report.editable
        assert report.refusal_reason == "binary_or_cad_format"

    def test_missing_file(self, tmp_path: Path):
        report = inspect_document(tmp_path / "ghost.md")
        assert not report.exists
        assert report.editable is True or report.notes


# ---------------------------------------------------------------------------
# Rule 2 — create_backup
# ---------------------------------------------------------------------------


class TestCreateBackup:
    def test_dated_naming(self, md_file: Path):
        backup = create_backup(md_file, date_str="2026-05-01")
        assert backup.name == "report_backup_2026-05-01.md"
        assert backup.exists()
        assert backup.read_text(encoding="utf-8") == md_file.read_text(encoding="utf-8")

    def test_same_day_collision_appends_counter(self, md_file: Path):
        first = create_backup(md_file, date_str="2026-05-01")
        second = create_backup(md_file, date_str="2026-05-01")
        third = create_backup(md_file, date_str="2026-05-01")
        assert first.name == "report_backup_2026-05-01.md"
        assert second.name == "report_backup_2026-05-01_1.md"
        assert third.name == "report_backup_2026-05-01_2.md"

    def test_custom_backup_dir(self, md_file: Path, tmp_path: Path):
        bdir = tmp_path / "backups"
        backup = create_backup(md_file, backup_dir=bdir, date_str="2026-05-01")
        assert backup.parent == bdir
        assert backup.exists()

    def test_default_date_is_today(self, md_file: Path):
        from datetime import UTC, datetime

        backup = create_backup(md_file)
        today = datetime.now(UTC).date().isoformat()
        assert today in backup.name


# ---------------------------------------------------------------------------
# Rules 1-5 — .md / .txt edit flow with mirror sync
# ---------------------------------------------------------------------------


class TestTextProtocolFlow:
    def test_replace_backup_verify_mirror(self, md_file: Path, tmp_path: Path):
        mirror = tmp_path / "mirror"
        result = apply_safe_edit(
            md_file,
            {"operation": "replace", "find": "Draft", "replace": "Final"},
            mirror_dir=mirror,
        )
        assert isinstance(result, EditResult)
        assert result.status == "applied"
        assert result.verification_status == "verified"
        assert "Final status" in md_file.read_text(encoding="utf-8")

        # Rule 2: dated backup exists alongside the original.
        assert result.backup_path is not None
        backup = Path(result.backup_path)
        assert backup.exists()
        assert "report_backup_" in backup.name
        assert "Draft status" in backup.read_text(encoding="utf-8")

        # Rule 5: mirror synced with identical SHA-256.
        assert result.mirror_synced
        assert result.sha256_match
        mirrored = mirror / "report.md"
        assert mirrored.exists()
        assert sha256_of(mirrored) == sha256_of(md_file)

        # Changelog contract: (a) backup, (b) changes, (c) verification, (d) mirror.
        cl = result.changelog
        assert cl["a_backup"] == result.backup_path
        assert cl["b_changes"]
        assert cl["c_verification"] == "verified"
        assert cl["d_mirror"] == "synced (sha256 match)"

    def test_append_txt(self, txt_file: Path):
        result = apply_safe_edit(
            txt_file, {"operation": "append", "text": "third line"}
        )
        assert result.status == "applied"
        assert result.verification_status == "verified"
        content = txt_file.read_text(encoding="utf-8")
        assert content.rstrip().endswith("third line")

    def test_find_not_found_makes_no_changes(self, md_file: Path, tmp_path: Path):
        before = md_file.read_text(encoding="utf-8")
        backups_before = list(tmp_path.glob("report_backup_*"))
        result = apply_safe_edit(
            md_file, {"operation": "replace", "find": "ZZZ", "replace": "YYY"}
        )
        assert result.status == "error"
        assert "not found" in result.message
        assert md_file.read_text(encoding="utf-8") == before
        assert list(tmp_path.glob("report_backup_*")) == backups_before

    def test_missing_operation_key(self, md_file: Path):
        result = apply_safe_edit(md_file, {"find": "a"})
        assert result.status == "error"
        assert result.backup_path is None

    def test_backup_dir_option(self, md_file: Path, tmp_path: Path):
        bdir = tmp_path / "backups"
        result = apply_safe_edit(
            md_file,
            {"operation": "replace", "find": "Draft", "replace": "Final"},
            backup_dir=bdir,
        )
        assert result.status == "applied"
        assert Path(result.backup_path).parent == bdir


# ---------------------------------------------------------------------------
# Rule 3 — .docx style preservation
# ---------------------------------------------------------------------------


class TestDocxProtocol:
    def test_replace_text_preserves_bold(self, docx_file: Path):
        result = apply_safe_edit(
            docx_file,
            {"operation": "replace_text", "find": "Draft", "replace": "Final"},
        )
        assert result.status == "applied"
        assert result.verification_status == "verified"

        from docx import Document

        doc = Document(str(docx_file))
        texts = [p.text for p in doc.paragraphs]
        assert any("Final conclusion" in t for t in texts)
        # Bold formatting on the edited run must be preserved.
        bold_runs = [
            run
            for para in doc.paragraphs
            for run in para.runs
            if "Final conclusion" in run.text
        ]
        assert bold_runs and all(r.bold for r in bold_runs)

    def test_backup_created_before_docx_write(self, docx_file: Path):
        result = apply_safe_edit(
            docx_file,
            {"operation": "replace_text", "find": "Draft", "replace": "Final"},
        )
        assert result.backup_path is not None
        backup = Path(result.backup_path)
        assert backup.exists()
        assert backup.suffix == ".docx"
        assert "results_backup_" in backup.name

    def test_heading_style_preserved(self, docx_file: Path):
        apply_safe_edit(
            docx_file,
            {"operation": "replace_text", "find": "Results", "replace": "Findings"},
        )
        from docx import Document

        doc = Document(str(docx_file))
        heading = next(p for p in doc.paragraphs if "Findings" in p.text)
        assert heading.style.name.lower().startswith("heading")

    def test_set_paragraph(self, docx_file: Path):
        result = apply_safe_edit(
            docx_file, {"operation": "set_paragraph", "index": 1, "text": "Rewritten."}
        )
        assert result.status == "applied"
        from docx import Document

        doc = Document(str(docx_file))
        assert doc.paragraphs[1].text == "Rewritten."


# ---------------------------------------------------------------------------
# Rule 3 — .xlsx formula preservation
# ---------------------------------------------------------------------------


class TestXlsxProtocol:
    def test_refuses_formula_overwrite_by_default(self, xlsx_file: Path):
        result = apply_safe_edit(
            xlsx_file, {"operation": "set_cell", "cell": "B4", "value": 42}
        )
        assert result.status == "refused_formula_overwrite"
        assert "Rule 3" in result.message
        # Formula untouched.
        import openpyxl

        wb = openpyxl.load_workbook(str(xlsx_file), data_only=False)
        assert wb["Sheet1"]["B4"].value == "=SUM(B1:B3)"

    def test_formula_overwrite_allowed_when_flag_set(self, xlsx_file: Path):
        result = apply_safe_edit(
            xlsx_file,
            {"operation": "set_cell", "cell": "B4", "value": 42},
            allow_formula_overwrite=True,
        )
        assert result.status == "applied"
        assert result.verification_status == "verified"
        import openpyxl

        wb = openpyxl.load_workbook(str(xlsx_file), data_only=False)
        assert wb["Sheet1"]["B4"].value == 42

    def test_non_formula_cell_edit_preserves_formulas(self, xlsx_file: Path):
        result = apply_safe_edit(
            xlsx_file,
            {"operation": "set_cell", "cell": "C1", "value": "updated"},
        )
        assert result.status == "applied"
        import openpyxl

        wb = openpyxl.load_workbook(str(xlsx_file), data_only=False)
        assert wb["Sheet1"]["C1"].value == "updated"
        assert wb["Sheet1"]["B4"].value == "=SUM(B1:B3)"


# ---------------------------------------------------------------------------
# Rule 3 — .pdf refusal + sibling source detection
# ---------------------------------------------------------------------------


class TestPdfProtocol:
    def test_pdf_edit_refused(self, pdf_file: Path):
        result = apply_safe_edit(
            pdf_file, {"operation": "replace_text", "find": "a", "replace": "b"}
        )
        assert result.status == "refused_pdf_source_required"
        assert result.backup_path is None

    def test_sibling_docx_detected(self, pdf_file: Path, docx_file: Path):
        # results.docx sits beside contract.pdf? No — give it the same stem.
        sibling = pdf_file.with_suffix(".docx")
        sibling.write_bytes(docx_file.read_bytes())
        result = apply_safe_edit(
            pdf_file, {"operation": "replace_text", "find": "a", "replace": "b"}
        )
        assert result.status == "refused_pdf_source_required"
        sources = result.changelog.get("detected_sources", [])
        assert any(s.endswith("contract.docx") for s in sources)


# ---------------------------------------------------------------------------
# Rule 3 — CAD/binary refusal
# ---------------------------------------------------------------------------


class TestCadProtocol:
    def test_dwg_refused_with_report(self, dwg_file: Path):
        result = apply_safe_edit(dwg_file, {"operation": "move", "target": "wall"})
        assert result.status == "refused_binary"
        assert "CAD" in result.message or "binary" in result.message
        report = result.changelog.get("refusal_report")
        assert report is not None
        assert report["doc_type"] == "cad_binary"
        assert report["recommended_action"]

    def test_unknown_extension_refused(self, tmp_path: Path):
        p = tmp_path / "mystery.qzx"
        p.write_bytes(b"\x00\x01")
        result = apply_safe_edit(p, {"operation": "replace"})
        assert result.status == "refused_binary"


# ---------------------------------------------------------------------------
# SFT generator — offline seed + schema validation
# ---------------------------------------------------------------------------


class TestProtocolSftGenerator:
    def test_offline_seed_writes_valid_records(self, tmp_path: Path):
        out = tmp_path / "protocol_sft.jsonl"
        script = ROOT / "scripts" / "generate_protocol_sft.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--offline-seed",
                "--out",
                str(out),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        lines = [
            json.loads(line)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) >= 9

    def test_offline_records_cover_all_five_rules(self, tmp_path: Path):
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_protocol_sft import (
            build_offline_records,
            validate_record,
        )

        records = build_offline_records()
        rules = {rec["meta"]["rule"] for rec in records}
        assert rules == {1, 2, 3, 4, 5}
        categories = {rec["meta"]["category"] for rec in records}
        expected = {
            "inspect_before_edit",
            "ambiguous_prompt_clarification",
            "dated_backup_call",
            "docx_style_preservation",
            "xlsx_formula_preservation",
            "pdf_refusal",
            "cad_binary_refusal",
            "post_save_changelog",
            "mirror_sha256_sync",
        }
        assert expected.issubset(categories)
        for rec in records:
            ok, reason = validate_record(rec)
            assert ok, reason

    def test_validate_record_rejects_bad_records(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_protocol_sft import validate_record

        ok, _ = validate_record(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"},
                ]
            }
        )
        assert ok
        ok, reason = validate_record({"messages": []})
        assert not ok and "messages" in reason
        ok, reason = validate_record({"messages": [{"role": "user", "content": "hi"}]})
        assert not ok and "assistant" in reason
        ok, reason = validate_record(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": ""},
                ]
            }
        )
        assert not ok
        ok, reason = validate_record(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{"name": "x"}]},
                ]
            }
        )
        assert ok

    def test_offline_records_deterministic(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_protocol_sft import build_offline_records

        a = build_offline_records()
        b = build_offline_records()
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------------------
# Sub-Prompt 33 — multi-turn scan-confirm-edit SFT generation
# ---------------------------------------------------------------------------


class TestMultiTurnProtocolSft:
    """Multi-turn scan-confirm-edit, cancel/refusal and label-unmasking tests."""

    @staticmethod
    def _build(count: int = 30, seed: int = 7):
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_protocol_sft import build_multi_turn_records

        return build_multi_turn_records(count, seed)

    def test_confirm_edit_records_shape(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_protocol_sft import validate_multi_turn_record

        recs = self._build()
        conf = [r for r in recs if r["meta"]["task"] == "scan_confirm_edit"]
        assert len(conf) >= 12
        for r in conf:
            ok, reason = validate_multi_turn_record(r)
            assert ok, reason
            msgs = r["messages"]
            assert [m["role"] for m in msgs] == [
                "system",
                "user",
                "assistant",
                "user",
                "assistant",
            ]
            first_a = msgs[2]["content"]
            assert "Shall I proceed" in first_a
            assert (
                msgs[3]["content"]
                .lower()
                .startswith(("ok", "yes", "yeah", "proceed", "go ahead"))
            )
            final = msgs[4]["content"]
            assert "_backup_2026-" in final
            assert "SHA-256" in final
            for rule in ("Rule 2", "Rule 3", "Rule 4", "Rule 5"):
                assert rule in final

    def test_document_placed_before_instruction(self):
        recs = self._build(20, seed=11)
        for r in recs:
            content = r["messages"][1]["content"]
            doc_name = r["meta"]["document"]
            paras = content.split("\n\n")
            assert len(paras) >= 2
            # The document block (opening with the file marker) must be the
            # FIRST paragraph; the user instruction comes after it.
            assert paras[0].startswith(f"--- {doc_name}")
            assert not paras[-1].startswith("---")

    def test_cancel_branch_confirms_no_writes(self):
        recs = self._build()
        cancels = [r for r in recs if r["meta"]["task"] == "cancel_after_confirm"]
        assert cancels
        for r in cancels:
            msgs = r["messages"]
            assert "Shall I proceed" in msgs[2]["content"]
            assert (
                msgs[3]["content"].lower().startswith(("no", "do not", "stop", "leave"))
            )
            assert "No changes were written" in msgs[4]["content"]
            assert r["meta"]["multi_turn"] is True

    def test_formula_override_flow(self):
        recs = self._build()
        formulas = [r for r in recs if r["meta"]["task"] == "formula_override_confirm"]
        assert formulas
        for r in formulas:
            msgs = r["messages"]
            assert (
                "shall i proceed with the formula override"
                in msgs[2]["content"].lower()
            )
            assert msgs[3]["content"].lower().startswith("yes")
            assert "_backup_2026-" in msgs[4]["content"]

    def test_refusal_records_single_turn(self):
        recs = self._build(40)
        refusals = [
            r
            for r in recs
            if r["meta"]["task"] in {"cad_refusal", "pdf_source_required"}
        ]
        assert len(refusals) >= 4
        tasks = {r["meta"]["task"] for r in refusals}
        assert "cad_refusal" in tasks and "pdf_source_required" in tasks
        for r in refusals:
            assert r["meta"]["multi_turn"] is False
            assistants = [m for m in r["messages"] if m["role"] == "assistant"]
            assert len(assistants) == 1
            assert "inspect" in assistants[0]["content"].lower()

    def test_unique_and_deterministic(self):
        a = self._build(60, seed=42)
        b = self._build(60, seed=42)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        keys = {json.dumps(r, sort_keys=True) for r in a}
        assert len(keys) == 60

    def test_multi_turn_sft_label_unmasking(self):
        prod = ROOT / "data" / "tokenizer" / "copper_tokenizer.json"
        if not prod.exists():
            pytest.skip("Production tokenizer not yet trained")
        sys.path.insert(0, str(ROOT / "src"))
        from tokenizer_wrapper import load_tokenizer

        tok = load_tokenizer(str(prod))
        recs = self._build(10, seed=3)
        multi = [r for r in recs if r["meta"]["multi_turn"]]
        assert multi
        for r in multi:
            ids, labels = tok.encode_sft_example(r["messages"], max_seq_len=2048)
            assert len(ids) == len(labels)
            assert any(l != -100 for l in labels)
            # Count contiguous unmasked runs: each assistant turn separated
            # by masked user turns must form its own run (>= 2 assistant
            # turns -> >= 2 distinct unmasked spans).
            runs = 0
            prev = -100
            for label in labels:
                if label != -100 and prev == -100:
                    runs += 1
                prev = label
            assert runs >= 2


# ---------------------------------------------------------------------------
# Sub-Prompt 35: FastAPI Document Protocol endpoints (no neural model needed)
# ---------------------------------------------------------------------------

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference_server import app as fastapi_app


class TestProtocolAPIEndpoints:
    """POST /api/protocol/inspect and /api/protocol/apply via TestClient."""

    @pytest.fixture()
    def client(self):
        return make_test_client(fastapi_app)

    def test_inspect_markdown(self, client, md_file: Path):
        resp = client.post("/api/protocol/inspect", json={"path": str(md_file)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["doc_type"] == "markdown"
        assert body["editable"] is True
        assert "Title" in body["headings"]

    def test_inspect_xlsx(self, client, xlsx_file: Path):
        resp = client.post("/api/protocol/inspect", json={"path": str(xlsx_file)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["sheets"] == ["Sheet1"]
        assert body["formula_count"] >= 1

    def test_inspect_missing_file_returns_404(self, client, tmp_path: Path):
        resp = client.post(
            "/api/protocol/inspect", json={"path": str(tmp_path / "ghost.md")}
        )
        assert resp.status_code == 404

    def test_apply_markdown_backup_verify_mirror(
        self, client, md_file: Path, tmp_path: Path
    ):
        import re

        bdir = tmp_path / "backups"
        mirror = tmp_path / "mirror"
        resp = client.post(
            "/api/protocol/apply",
            json={
                "path": str(md_file),
                "edit_spec": {
                    "operation": "replace",
                    "find": "Draft",
                    "replace": "Final",
                },
                "backup_dir": str(bdir),
                "mirror_dir": str(mirror),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "applied"
        assert body["verification_status"] == "verified"
        assert body["mirror_synced"] is True
        assert body["sha256_match"] is True
        assert "Final status" in md_file.read_text(encoding="utf-8")

        # Rule 2: dated backup file created in the requested backup dir.
        backup = Path(body["backup_path"])
        assert backup.exists()
        assert re.search(r"report_backup_\d{4}-\d{2}-\d{2}", backup.name)
        assert "Draft status" in backup.read_text(encoding="utf-8")

        # Rule 5: mirror SHA-256 matches the edited original.
        assert sha256_of(mirror / "report.md") == sha256_of(md_file)

    def test_apply_dwg_returns_structured_refusal(self, client, dwg_file: Path):
        resp = client.post(
            "/api/protocol/apply",
            json={
                "path": str(dwg_file),
                "edit_spec": {"operation": "move", "target": "wall"},
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "refused_binary"
        report = body["changelog"]["refusal_report"]
        assert report["doc_type"] == "cad_binary"
        assert report["recommended_action"]

    def test_apply_xlsx_formula_guard_and_override(self, client, xlsx_file: Path):
        spec = {"operation": "set_cell", "cell": "B4", "value": 42}
        resp = client.post(
            "/api/protocol/apply", json={"path": str(xlsx_file), "edit_spec": spec}
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "refused_formula_overwrite"

        resp2 = client.post(
            "/api/protocol/apply",
            json={
                "path": str(xlsx_file),
                "edit_spec": spec,
                "allow_formula_overwrite": True,
            },
        )
        assert resp2.status_code == 200
        assert resp2.json()["status"] == "applied"

    def test_apply_invalid_edit_spec_returns_400(self, client, md_file: Path):
        resp = client.post(
            "/api/protocol/apply",
            json={"path": str(md_file), "edit_spec": {}},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["status"] == "error"

    def test_apply_missing_file_returns_404(self, client, tmp_path: Path):
        resp = client.post(
            "/api/protocol/apply",
            json={
                "path": str(tmp_path / "ghost.md"),
                "edit_spec": {"operation": "replace"},
            },
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Wave 2 / P1-035 & P1-036 — atomic writes and exclusive backups
# ---------------------------------------------------------------------------


class TestWave2Phase2CGuards:
    """Wave 2 / Phase 2C: P1-021, P2-004, P2-006, P2-007, P2-008, P1-042."""

    def test_inspect_and_apply_reject_oversized_document(self, tmp_path, monkeypatch):
        # P1-021: the byte cap is enforced before any whole-file read/write.
        import document_protocol as dp

        p = tmp_path / "big.md"
        p.write_text("x" * 5000, encoding="utf-8")
        monkeypatch.setattr(dp, "MAX_DOCUMENT_BYTES", 1000)
        report = dp.inspect_document(p)
        assert report.editable is False
        assert report.refusal_reason == "file_too_large"
        result = dp.apply_safe_edit(
            p, {"operation": "replace", "find": "x", "replace": "y"}
        )
        assert result.status == "refused_file_too_large"
        assert p.read_text(encoding="utf-8").startswith("xxxx")  # untouched

    def test_magic_mismatch_renamed_binary(self, tmp_path):
        # P2-004: a renamed PDF claiming to be .md is refused, never edited.
        p = tmp_path / "evil.md"
        p.write_bytes(b"%PDF-1.7 fake pdf renamed to md")
        report = inspect_document(p)
        assert report.editable is False
        assert report.refusal_reason == "magic_byte_mismatch"
        result = apply_safe_edit(
            p, {"operation": "replace", "find": "PDF", "replace": "X"}
        )
        assert result.status == "refused_magic_byte_mismatch"
        assert p.read_bytes().startswith(b"%PDF-")

    def test_magic_mismatch_renamed_dwg_and_rvt(self, tmp_path):
        # P2-004: renamed DWG (AC10xx) and RVT (OLE/CFB) files claiming to be
        # markdown are refused, never edited.
        cases = [
            ("renamed-dwg.md", b"AC1027 binary dwg payload"),
            (
                "renamed-rvt.md",
                b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"revit payload",
            ),
        ]
        for name, payload in cases:
            p = tmp_path / name
            p.write_bytes(payload)
            report = inspect_document(p)
            assert report.editable is False, name
            assert report.refusal_reason == "magic_byte_mismatch", name
            result = apply_safe_edit(
                p, {"operation": "replace", "find": "binary", "replace": "X"}
            )
            assert result.status == "refused_magic_byte_mismatch", name
            assert p.read_bytes() == payload, name

    def test_nul_bytes_in_text_file_flagged(self, tmp_path):
        # P2-004: NUL bytes expose binary content disguised as text.
        p = tmp_path / "notes.txt"
        p.write_bytes(b"hello\x00world")
        report = inspect_document(p)
        assert report.refusal_reason == "magic_byte_mismatch"

    def test_real_text_and_dwg_pass_magic_check(self, md_file: Path, dwg_file: Path):
        # P2-004: genuine text and a valid AC10 CAD signature are not flagged.
        report = inspect_document(md_file)
        assert report.refusal_reason is None
        dwg = inspect_document(dwg_file)
        assert dwg.refusal_reason == "binary_or_cad_format"  # magic OK, type refused

    def _write_fake_docx(self, path: Path, entries: dict, compress=False) -> Path:
        import zipfile

        mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        with zipfile.ZipFile(path, "w", mode) as zf:
            for name, data in entries.items():
                zf.writestr(name, data)
        return path

    def test_archive_guard_rejects_xxe(self, tmp_path):
        # P2-006: XML entity declarations (XXE) inside a .docx are rejected.
        p = self._write_fake_docx(
            tmp_path / "xxe.docx",
            {
                "[Content_Types].xml": "<Types/>",
                "word/document.xml": '<!DOCTYPE w [<!ENTITY e "boom">]><w:document/>',
            },
        )
        report = inspect_document(p)
        assert report.editable is False
        assert report.refusal_reason == "archive_security_rejected"
        result = apply_safe_edit(
            p, {"operation": "replace_text", "find": "a", "replace": "b"}
        )
        assert result.status == "refused_archive_security_rejected"

    def test_archive_guard_rejects_missing_body_part(self, tmp_path):
        # P2-006: a container without word/document.xml is not a real .docx.
        p = self._write_fake_docx(
            tmp_path / "broken.docx", {"[Content_Types].xml": "<Types/>"}
        )
        report = inspect_document(p)
        assert report.refusal_reason == "archive_security_rejected"

    def test_archive_guard_rejects_zip_bomb_ratio(self, tmp_path):
        # P2-006: extreme compression ratios (zip bombs) are refused.
        p = self._write_fake_docx(
            tmp_path / "bomb.docx",
            {"[Content_Types].xml": "<Types/>", "word/document.xml": "a" * 2_000_000},
            compress=True,
        )
        report = inspect_document(p)
        assert report.refusal_reason == "archive_security_rejected"
        assert any("zip-bomb" in note for note in report.notes)

    def test_formula_injection_refused_xlsx(self, xlsx_file: Path, tmp_path):
        # P2-007: formula-trigger payloads are refused before any write.
        result = apply_safe_edit(
            xlsx_file,
            {"operation": "set_cell", "cell": "C1", "value": "=CMD('calc')"},
            backup_dir=tmp_path / "backups",
        )
        assert result.status == "refused_formula_injection"
        # Dangerous external function without a '=' trigger is also refused.
        result = apply_safe_edit(
            xlsx_file,
            {
                "operation": "set_cell",
                "cell": "C2",
                "value": 'HYPERLINK("http://evil")',
            },
            backup_dir=tmp_path / "backups",
        )
        assert result.status == "refused_formula_injection"
        import openpyxl

        wb = openpyxl.load_workbook(str(xlsx_file))
        # C1 keeps its original header value; C2 was never written.
        assert wb.active["C1"].value == "label"
        assert wb.active["C2"].value is None

    def test_formula_injection_operator_override(self, xlsx_file: Path, tmp_path):
        # P2-007: an explicit operator override still allows the write.
        result = apply_safe_edit(
            xlsx_file,
            {"operation": "set_cell", "cell": "C1", "value": "=1+1"},
            backup_dir=tmp_path / "backups",
            allow_formula_overwrite=True,
        )
        assert result.status == "applied"

    def test_csv_replace_neutralizes_formula(self, tmp_path):
        # P2-008: CSV replacement values get an apostrophe prefix.
        p = tmp_path / "data.csv"
        p.write_text("name,value\nalpha,2\n", encoding="utf-8")
        result = apply_safe_edit(
            p,
            {"operation": "replace", "find": "2", "replace": "=SUM(A1)"},
            backup_dir=tmp_path / "backups",
        )
        assert result.status == "applied"
        assert "'=SUM(A1)" in p.read_text(encoding="utf-8")

    def test_neutralize_formula_prefix_unit(self):
        from document_protocol import neutralize_formula_prefix

        assert neutralize_formula_prefix("=1+1") == "'=1+1"
        assert neutralize_formula_prefix("+cmd") == "'+cmd"
        assert neutralize_formula_prefix("-cmd") == "'-cmd"
        assert neutralize_formula_prefix("@cmd") == "'@cmd"
        assert neutralize_formula_prefix("\tcmd") == "'\tcmd"
        assert neutralize_formula_prefix("\rcmd") == "'\rcmd"
        assert neutralize_formula_prefix("safe") == "safe"
        assert neutralize_formula_prefix("'=1") == "'=1"  # idempotent
        assert neutralize_formula_prefix("") == ""

    def test_table_builder_neutralizes_formula_cells(self):
        # P2-008: agent table-builder output cannot carry formula triggers.
        from agent_runner import _default_table_builder

        out = _default_table_builder("=CMD('calc')\n+1\nsafe line", "build")
        assert "| 1 | '=CMD('" in out
        assert "| 2 | '+1 |" in out
        assert "| 3 | safe line |" in out

    def test_json_verification_requires_parseable(self, tmp_path):
        # P1-042: .json verification requires the file to parse as valid JSON;
        # a substring match inside broken JSON must never report verified.
        from document_protocol import _verify_text_edit

        p = tmp_path / "cfg.json"
        p.write_text('{"status": "Final"}', encoding="utf-8")
        ok, detail = _verify_text_edit(
            p, {"operation": "replace", "find": "Draft", "replace": "Final"}
        )
        assert ok is True
        # Broken JSON that still contains the replacement must not verify.
        p.write_text('{"status": FinalBroken', encoding="utf-8")
        ok, detail = _verify_text_edit(
            p, {"operation": "replace", "find": "Draft", "replace": "FinalBroken"}
        )
        assert ok is False
        assert detail == "json_parse_failed"

    def test_artifact_content_cap_returns_413(self, monkeypatch):
        # P1-021: oversized artifact payloads are rejected with HTTP 413.
        from app import inference_server

        monkeypatch.setattr(inference_server, "_MAX_ARTIFACT_CONTENT_BYTES", 100)
        client = make_test_client(fastapi_app)
        resp = client.post("/api/artifacts", json={"title": "t", "content": "x" * 200})
        assert resp.status_code == 413
        resp = client.post("/api/artifacts", json={"title": "t", "content": 123})
        assert resp.status_code == 400


class TestAtomicWritesWave2:
    def test_existing_backup_never_overwritten(self, md_file: Path, tmp_path: Path):
        # P1-036: an existing same-day backup must survive; the new backup
        # moves to the `_1`-suffixed name via exclusive creation.
        bdir = tmp_path / "backups"
        bdir.mkdir()
        existing = bdir / "report_backup_2026-05-01.md"
        existing.write_text("SENTINEL", encoding="utf-8")
        backup = create_backup(md_file, backup_dir=bdir, date_str="2026-05-01")
        assert backup.name == "report_backup_2026-05-01_1.md"
        assert existing.read_text(encoding="utf-8") == "SENTINEL"

    def test_repeated_backups_never_clobber(self, md_file: Path, tmp_path: Path):
        # P1-036: five same-day backups keep five unique names and each file
        # keeps the content it was given (no overwrite at any step).
        bdir = tmp_path / "backups"
        names: list[str] = []
        for i in range(5):
            b = create_backup(md_file, backup_dir=bdir, date_str="2026-05-01")
            names.append(b.name)
            b.write_text(f"content-{i}", encoding="utf-8")
        assert len(set(names)) == 5
        for i, name in enumerate(names):
            assert (bdir / name).read_text(encoding="utf-8") == f"content-{i}"

    def test_text_edit_write_is_atomic_no_temp_leftovers(
        self, md_file: Path, tmp_path: Path
    ):
        # P1-035: the edit write goes through temp file + os.replace, so the
        # document is fully updated and no `.tmp` files remain.
        result = apply_safe_edit(
            md_file,
            {"operation": "replace", "find": "Draft", "replace": "Final"},
            backup_dir=tmp_path / "backups",
        )
        assert result.status == "applied"
        assert result.verification_status == "verified"
        assert "Final status" in md_file.read_text(encoding="utf-8")
        leftovers = [p.name for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]
        assert leftovers == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
