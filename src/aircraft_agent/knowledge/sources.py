"""Public acquisition registry. No login automation or hidden endpoint discovery."""

from __future__ import annotations
import json
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .ingestion import canonical, write_once

SOURCES = [
    (
        "faa_sdr",
        "https://www.faa.gov/av-info/download_SDR",
        "Official annual CSV downloads; seed uses 2025 and explicit topic/record cap.",
    ),
    (
        "faa_sdrs",
        "https://sdrs.faa.gov/",
        "Use public processed-report search/export; do not automate account-only submission.",
    ),
    (
        "nasa_asrs",
        "https://asrs.arc.nasa.gov/search/database.html",
        "Official preselected PDF report sets; self-reported, not validated.",
    ),
    (
        "nasa_asrs_online",
        "https://asrsdbol.arc.nasa.gov/",
        "Interactive search/export; use manual export if browser interaction is required.",
    ),
    (
        "ntsb_carol",
        "https://my.ntsb.gov/",
        "Use CAROL public export or published investigation PDFs; no hidden APIs.",
    ),
    (
        "ntsb",
        "https://www.ntsb.gov/safety/data/Pages/Data_Stats.aspx",
        "Official downloadable census and investigation reports; seed is a bounded report selection.",
    ),
    (
        "faa_ad",
        "https://www.faa.gov/regulations_policies/airworthiness_directives",
        "DRS public documents or official Federal Register publication; retain effective/superseded status uncertainty.",
    ),
    (
        "faa_drs",
        "https://drs.faa.gov/",
        "Interactive official retrieval; manual export if access restrictions apply.",
    ),
    (
        "faa_ac",
        "https://www.faa.gov/regulations_policies/advisory_circulars",
        "Official AC PDFs; advisory guidance distinct from mandatory ADs.",
    ),
    (
        "nasa_cmapss",
        "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
        "Official NASA-linked ZIP, numerical data stored separately.",
    ),
    (
        "nasa_cmapss_ii",
        "https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip",
        "Official NASA-linked ZIP; stop at configured download/expanded size limit.",
    ),
    (
        "nasa_pcoe",
        "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
        "Dataset catalogue and citation authority; not a fault case.",
    ),
]

# Seed URLs are public links verified from publisher pages. No exhaustive-coverage claim.
SEEDS = [
    (
        "faa_sdr",
        "https://external.apic4e.faa.gov/sdrs/retrieve/SDR-2025.csv",
        "fault_cases",
    ),
    (
        "nasa_asrs",
        "https://asrs.arc.nasa.gov/docs/rpsts/mechanic.pdf",
        "maintenance_reports",
    ),
    (
        "ntsb",
        "https://www.ntsb.gov/investigations/AccidentReports/Reports/AAR-90-06.pdf",
        "accident_reports",
    ),
    (
        "faa_ad",
        "https://www.govinfo.gov/content/pkg/FR-2024-05-02/pdf/2024-09353.pdf",
        "regulatory_documents",
    ),
]


def record_status(store, record):
    record = {"checked_at": datetime.now(timezone.utc).isoformat(), **record}
    write_once(
        store.root / "manifests/downloads" / f"{uuid.uuid4().hex}.json",
        canonical(record),
    )
    return record


def download(
    store,
    source,
    url,
    source_type,
    *,
    max_bytes=128 * 1024**2,
    max_seconds=90,
    **parse_options,
):
    import httpx

    record = {"source": source, "source_url": url, "source_type": source_type}
    try:
        if urlsplit(url).scheme != "https":
            raise ValueError("downloads require HTTPS")
        name = Path(unquote(urlsplit(url).path)).name
        if not name or name in (".", ".."):
            raise ValueError("download URL must name a file")
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="aircraft-kb-") as directory:
            dest = Path(directory) / name
            with httpx.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=httpx.Timeout(connect=20, read=5, write=5, pool=5),
                headers={
                    "Accept-Encoding": "identity",
                    "User-Agent": "AircraftKnowledgeResearch/1.0 (public document download)",
                },
            ) as response:
                response.raise_for_status()
                record.update(
                    http_status=response.status_code,
                    resolved_url=str(response.url),
                    content_type=response.headers.get("content-type", ""),
                )
                if int(response.headers.get("content-length", 0)) > max_bytes:
                    raise ValueError("download exceeds configured byte limit")
                if "text/html" in response.headers.get("content-type", ""):
                    raise ValueError(
                        "HTML response instead of data; use official manual export"
                    )
                if response.headers.get("content-encoding", "identity") not in (
                    "identity",
                    "",
                ):
                    raise ValueError(
                        "compressed HTTP transfer not supported; download uncompressed original"
                    )
                size = 0
                with dest.open("wb") as f:
                    for block in response.iter_raw():
                        size += len(block)
                        if size > max_bytes or time.monotonic() - start > max_seconds:
                            raise ValueError(
                                "download exceeds configured byte/time limit"
                            )
                        f.write(block)
            prefix = dest.read_bytes()[:16]
            if name.lower().endswith(".pdf") and not prefix.startswith(b"%PDF"):
                raise ValueError("invalid PDF signature")
            if name.lower().endswith(".zip") and not prefix.startswith(b"PK"):
                raise ValueError("invalid ZIP signature")
            completed_at = datetime.now(timezone.utc).isoformat()
            record["download_completed_at"] = completed_at
            doc = store.import_file(
                dest,
                source=source,
                source_url=url,
                source_type=source_type,
                downloaded_at=completed_at,
                **parse_options,
            )
            record.update(
                status="downloaded",
                document_id=doc["document_id"],
                raw_path=doc["raw_path"],
                sha256=doc["sha256"],
                bytes=doc["bytes"],
                processing_status=doc["processing_status"],
            )
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return record_status(store, record)


def inventory(store):
    attempts = [
        json.loads(p.read_text())
        for p in sorted((store.root / "manifests/downloads").glob("*.json"))
    ]
    attempts.sort(key=lambda r: r["checked_at"])
    sources = []
    for source, url, method in SOURCES:
        records = [r for r in attempts if r["source"] == source]
        sources.append(
            {
                "source": source,
                "entry_url": url,
                "acquisition_method": method,
                "status": records[-1]["status"] if records else "not_attempted",
                "attempts": records,
            }
        )
    return {
        "sources": sources,
        "documents": store.documents(),
        "raw_files": [
            {"path": str(p.relative_to(store.root)), "bytes": p.stat().st_size}
            for p in sorted((store.root / "raw").rglob("*"))
            if p.is_file()
        ],
        "raw_file_count": sum(p.is_file() for p in (store.root / "raw").rglob("*")),
    }


def probe_entry(store, source, url, method):
    """Record normal public entry accessibility, without interpreting it as data acquisition."""
    import httpx
    from .ingestion import digest

    try:
        response = httpx.get(url, follow_redirects=True, timeout=20)
        response.raise_for_status()
        raw = response.content
        path = Path("raw") / source / digest(raw) / "entry.html"
        write_once(store.root / path, raw)
        return record_status(
            store,
            {
                "source": source,
                "source_url": url,
                "status": "entry_accessible",
                "http_status": response.status_code,
                "resolved_url": str(response.url),
                "raw_path": str(path),
                "sha256": digest(raw),
                "bytes": len(raw),
                "acquisition_method": method,
                "reason": "Entry page saved only; no database export obtained from this entry.",
            },
        )
    except Exception as exc:
        return record_status(
            store,
            {
                "source": source,
                "source_url": url,
                "status": "failed",
                "reason": str(exc),
                "acquisition_method": method,
            },
        )
