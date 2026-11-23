"""Immutable raw files, deterministic parsers and inspectable JSONL artifacts."""

from __future__ import annotations
import csv
import hashlib
import io
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .models import FaultCase

KINDS = (
    "fault_cases",
    "maintenance_reports",
    "accident_reports",
    "regulatory_documents",
    "time_series",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def clean(text):
    return re.sub(
        r"[ \t]+", " ", unicodedata.normalize("NFKC", str(text)).replace("\x00", "")
    ).strip()


def write_once(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as f:
            f.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"immutable file differs (hash mismatch): {path}")


def decode(raw):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError("unsupported text encoding")


def parse_document(path: Path):
    """Yield source units. PDF page numbers are physical, one-based, never inferred."""
    suffix = path.suffix.lower()
    if suffix in (".csv", ".json", ".jsonl"):
        text = decode(path.read_bytes())
        if suffix == ".csv":
            if text.lstrip().lower().startswith(("<!doctype", "<html")):
                raise ValueError("HTML is not CSV")
            rows = csv.DictReader(io.StringIO(text))
            if not rows.fieldnames or len(rows.fieldnames) < 2:
                raise ValueError("CSV requires named columns")
        elif suffix == ".jsonl":
            rows = (json.loads(x) for x in text.splitlines() if x.strip())
        else:
            rows = json.loads(text)
            if isinstance(rows, dict):
                rows = rows.get("records", rows.get("cases", [rows]))
        for n, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError("records must be objects")
            yield {
                "row": row,
                "text": json.dumps(row, ensure_ascii=False),
                "page": None,
                "record": n,
                "section": "",
            }
    elif suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("encrypted PDF requires authorized decrypted copy")
        for n, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            # Only retain a literal numbered heading. Do not invent semantic chapters.
            headings = re.findall(
                r"^\s*(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,100})$", text, re.M
            )
            yield {
                "row": {},
                "text": text,
                "page": n,
                "record": n,
                "section": headings[0].strip() if headings else "",
            }
    elif suffix == ".docx":
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = Document(path)
        section = ""
        n = 0
        for element in doc.element.body.iterchildren():
            if element.tag.endswith("}p"):
                p = Paragraph(element, doc)
                text = p.text
                if p.style and p.style.name.startswith("Heading"):
                    section = text
            elif element.tag.endswith("}tbl"):
                table = Table(element, doc)
                text = "\n".join(
                    " | ".join(c.text for c in r.cells) for r in table.rows
                )
            else:
                continue
            n += 1
            yield {
                "row": {},
                "text": text,
                "page": None,
                "record": n,
                "section": section,
            }
    elif suffix in (".txt", ".md"):
        yield {
            "row": {},
            "text": decode(path.read_bytes()),
            "page": None,
            "record": 1,
            "section": "",
        }
    else:
        raise ValueError(f"unsupported text format: {suffix}")


def field_key(key):
    return re.sub("[^a-z0-9]", "", str(key).lower())


ALIASES = {
    "source_id": [
        "OperatorControlNumber",
        "source_id",
        "control_number",
        "control_no",
        "unique_control_number",
        "accession_number",
        "ACN",
        "eventid",
        "ntsb_number",
        "report_number",
    ],
    "publish_date": ["publish_date", "publication_date"],
    "aircraft_type": ["aircraft_type", "aircraft_model", "acft_model", "make_model"],
    "engine_type": ["engine_type", "engine_model", "eng_model"],
    "system": ["system", "system_name"],
    "component": ["component", "part_name", "partname"],
    "fault_type": ["fault_type", "part_condition"],
    "failure_description": [
        "Discrepancy",
        "failure_description",
        "narrative",
        "description",
        "remarks",
        "defect_description",
    ],
}


def extract_case(unit, document):
    row = {field_key(k): v for k, v in unit["row"].items() if k is not None}
    fields = {}
    evidence = {}
    for target, aliases in ALIASES.items():
        for alias in aliases:
            value = row.get(field_key(alias))
            if value is not None and str(value).strip():
                fields[target] = clean(value)
                evidence[target] = alias
                break
    # Multi-valued facts only from explicit structured fields, never guessed from prose.
    for target in (
        "symptoms",
        "reported_causes",
        "investigation_findings",
        "diagnostic_methods",
        "corrective_actions",
    ):
        value = row.get(field_key(target))
        if isinstance(value, list):
            fields[target] = [clean(v) for v in value if str(v).strip()]
            evidence[target] = target
        elif isinstance(value, str) and value.strip():
            fields[target] = [clean(value)]
            evidence[target] = target
    if document["source"] == "faa_sdr" and row.get("jasccode"):
        chapter = str(row["jasccode"]).zfill(4)[:2]
        mapping = {"24": "electrical", "29": "hydraulic", "72": "engine"}
        if chapter in mapping and not fields.get("system"):
            fields["system"] = mapping[chapter]
            evidence["system"] = (
                "JASCCode "
                + str(row["jasccode"])
                + "; https://sdrs.faa.gov/documents/JASC_Code.pdf"
            )
    if document["source"] == "nasa_asrs":
        match = re.search(r"\bACN\s*[:#]?\s*(\d+)", unit["text"])
        if match:
            fields.setdefault("source_id", match.group(1))
            evidence["source_id"] = "literal ACN"
        match = re.search(r"Make Model Name\s*:\s*([^\n]+)", unit["text"])
        if match:
            fields.setdefault("aircraft_type", clean(match.group(1)))
            evidence["aircraft_type"] = "Make Model Name"
    fields.setdefault(
        "source_id",
        f"page:{unit['page']}" if unit["page"] else f"record:{unit['record']}",
    )
    if not unit["row"]:
        fields["failure_description"] = ""  # A page need not be a fault description.
    ident = digest(
        canonical([document["document_id"], fields["source_id"], unit["text"]])
    )[:24]
    fields.setdefault("publish_date", document.get("publish_date", ""))
    case = FaultCase(
        **fields,
        case_id=ident,
        source=document["source"],
        source_url=document["source_url"],
        document_id=document["document_id"],
        page_number=unit["page"],
        original_text=unit["text"],
    )
    return case.model_dump(), evidence


def asrs_units(pages):
    current = {}
    for page in pages:
        text = page["text"]
        matches = list(re.finditer(r"\bACN\s*[:#]?\s*(\d+)", text))
        cuts = [0] + [m.start() for m in matches if m.start() > 0] + [len(text)]
        for start, end in zip(cuts, cuts[1:]):
            part = text[start:end]
            if not part.strip():
                continue
            acn = re.match(r"ACN\s*[:#]?\s*(\d+)", part)
            if acn:
                current = {"source_id": acn.group(1)}
            model = re.search(r"Make Model Name\s*:\s*([^\n]+)", part)
            if model:
                current["aircraft_type"] = clean(model.group(1))
            yield {**page, "text": part, "row": dict(current)}


class KnowledgeStore:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def documents(self, include_superseded=False):
        docs = [
            json.loads(p.read_text())
            for p in sorted((self.root / "metadata/documents").glob("*.json"))
        ]
        if include_superseded:
            return docs
        latest = {}
        for d in docs:
            key = (d["source"], d["source_url"], d["source_type"], d["sha256"])
            rank = (
                d["parse_options"]["parser_version"],
                d.get("ingested_at", d["downloaded_at"]),
            )
            if key not in latest or rank > latest[key][0]:
                latest[key] = (rank, d)
        return [x[1] for x in latest.values()]

    def cases(self):
        result = []
        for doc in self.documents():
            path = self.root / doc["cases_path"]
            if path.exists():
                result.extend(json.loads(x) for x in path.read_text().splitlines() if x)
        return result

    def chunks(self):
        result = []
        for doc in self.documents():
            path = self.root / doc["chunks_path"]
            if path.exists():
                result.extend(json.loads(x) for x in path.read_text().splitlines() if x)
        return result

    def verify_document(self, document_id):
        path = self.root / "metadata/documents" / f"{document_id}.json"
        if not re.fullmatch("[a-f0-9]{24}", document_id):
            raise ValueError("invalid document ID")
        doc = json.loads(path.read_text())
        raw = self.root / doc["raw_path"]
        if (
            not raw.resolve().is_relative_to(self.root)
            or digest(raw.read_bytes()) != doc["sha256"]
        ):
            raise ValueError("raw document hash mismatch")
        for name in ("cases", "chunks"):
            p = self.root / doc[f"{name}_path"]
            if digest(p.read_bytes()) != doc[f"{name}_sha256"]:
                raise ValueError(f"{name} hash mismatch")
        return doc

    def import_file(
        self,
        path,
        *,
        source,
        source_url,
        source_type,
        publish_date="",
        max_records=None,
        record_pattern=None,
        downloaded_at=None,
    ):
        path = Path(path)
        if source_type not in KINDS or not re.fullmatch("[a-z0-9_]+", source):
            raise ValueError("invalid source/type")
        if max_records is not None and (
            type(max_records) is not int or max_records < 1
        ):
            raise ValueError("invalid max_records")
        if not source_url.startswith(("https://", "http://")):
            raise ValueError("source URL required")
        raw = path.read_bytes()
        sha = digest(raw)
        options = {
            "max_records": max_records,
            "record_pattern": record_pattern,
            "parser_version": 3,
            "publish_date": publish_date,
        }
        docid = digest(canonical([source, source_url, source_type, sha, options]))[:24]
        metafile = self.root / "metadata/documents" / f"{docid}.json"
        if metafile.exists():
            return self.verify_document(docid)
        rawpath = Path("raw") / source / sha / path.name
        write_once(self.root / rawpath, raw)
        previous = [
            d
            for d in self.documents(include_superseded=True)
            if d["raw_path"] == str(rawpath)
        ]
        acquired = downloaded_at or next(
            (d.get("downloaded_at", "") for d in previous if d.get("downloaded_at")), ""
        )
        doc = {
            "document_id": docid,
            "source": source,
            "source_url": source_url,
            "document_name": path.name,
            "downloaded_at": acquired,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "publish_date": publish_date,
            "source_type": source_type,
            "data_type": path.suffix.lower().lstrip("."),
            "raw_path": str(rawpath),
            "sha256": sha,
            "bytes": len(raw),
            "parse_options": options,
            "evidence_status": "reporter_statement_unverified"
            if source == "nasa_asrs"
            else "source_document",
            "cases_path": f"processed/{source_type}/{docid}.cases.jsonl",
            "chunks_path": f"processed/{source_type}/{docid}.chunks.jsonl",
        }
        cases = []
        chunks = []
        seen = {}
        total = 0
        empty = 0
        duplicates = 0
        matched = 0
        if not (source_type == "time_series" and path.suffix.lower() == ".zip"):
            units = parse_document(self.root / rawpath)
            if source == "nasa_asrs" and path.suffix.lower() == ".pdf":
                units = asrs_units(units)
            for unit in units:
                total += 1
                if not clean(unit["text"]):
                    empty += 1
                    continue
                if record_pattern and not re.search(record_pattern, unit["text"], re.I):
                    continue
                matched += 1
                if max_records and len(cases) >= max_records:
                    continue
                case, evidence = extract_case(unit, doc)
                dedup_key = (
                    digest(canonical(unit["row"]))
                    if path.suffix.lower() in (".csv", ".json", ".jsonl")
                    else case["case_id"]
                )
                if dedup_key in seen:
                    duplicates += 1
                    seen[dedup_key].append(unit["record"])
                    continue
                seen[dedup_key] = [unit["record"]]
                cases.append(case)
                content = clean(unit["text"])
                if unit["row"] and source != "nasa_asrs":
                    content = "\n".join(
                        f"{k}: {clean(v)}"
                        for k, v in unit["row"].items()
                        if v not in ("", None, [], {})
                    )
                # Page/record boundaries never crossed, with explicit character offsets.
                for start in range(0, len(content), 1000):
                    piece = content[start : start + 1200]
                    if not piece.strip():
                        continue
                    chunk = {
                        **{
                            k: case[k]
                            for k in (
                                "case_id",
                                "source_id",
                                "aircraft_type",
                                "engine_type",
                                "system",
                                "component",
                                "fault_type",
                            )
                        },
                        "chunk_id": digest(canonical([case["case_id"], start]))[:24],
                        "document_id": docid,
                        "content": piece,
                        "page_number": unit["page"],
                        "record_number": unit["record"],
                        "duplicate_record_numbers": seen[dedup_key],
                        "section": unit["section"],
                        "char_start": start,
                        "char_end": start + len(piece),
                        "field_evidence": evidence,
                        "source": source,
                        "source_url": source_url,
                        "source_type": source_type,
                        "document_name": path.name,
                        "evidence_status": doc["evidence_status"],
                    }
                    chunks.append(chunk)
        doc.update(
            records_seen=total,
            records_matching=matched,
            records_imported=len(cases),
            empty_units=empty,
            duplicate_units=duplicates,
            chunks=len(chunks),
            processing_status="partial"
            if record_pattern or (max_records and matched > len(cases) + duplicates)
            else "complete",
        )
        if empty:
            doc["processing_warnings"] = [
                "Empty PDF/document units were not OCRed; inspect source."
            ]
        for name, values in [("cases", cases), ("chunks", chunks)]:
            payload = b"".join(canonical(v) + b"\n" for v in values)
            write_once(self.root / doc[f"{name}_path"], payload)
            doc[f"{name}_sha256"] = digest(payload)
        write_once(metafile, canonical(doc))
        return doc
