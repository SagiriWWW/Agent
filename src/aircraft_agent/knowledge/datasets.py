"""Bounded ZIP extraction and numeric indexes, isolated from text retrieval."""

import io
import json
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from .ingestion import canonical, digest, write_once


def import_cmapss(store, document_id, *, max_expanded_bytes=512 * 1024**2):
    doc = store.verify_document(document_id)
    if doc["source_type"] != "time_series":
        raise ValueError("not a time-series dataset")
    root = store.root / "processed/time_series" / document_id
    files = []
    total = 0

    def unpack(raw, prefix="", depth=0):
        nonlocal total
        if depth > 2:
            raise ValueError("nested archive depth limit")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            infos = z.infolist()
            if len(infos) > 10000:
                raise ValueError("archive entry limit")
            # Validate all paths before writing any of this archive.
            for info in infos:
                p = PurePosixPath(info.filename)
                if (
                    p.is_absolute()
                    or ".." in p.parts
                    or "\\" in info.filename
                    or ":" in info.filename
                    or stat.S_ISLNK(info.external_attr >> 16)
                ):
                    raise ValueError("unsafe ZIP path")
                if info.file_size > max_expanded_bytes:
                    raise ValueError("expanded size limit")
            for info in infos:
                if info.is_dir():
                    continue
                total += info.file_size
                if total > max_expanded_bytes:
                    raise ValueError("expanded size limit")
                content = z.read(info)
                name = prefix + info.filename
                target = root / "files" / name
                write_once(target, content)
                entry = {
                    "name": name,
                    "path": str(target.relative_to(store.root)),
                    "sha256": digest(content),
                    "bytes": len(content),
                    "rows": None,
                    "columns": None,
                }
                if name.lower().endswith(".zip"):
                    entry["kind"] = "archive"
                    files.append(entry)
                    unpack(content, name + ".contents/", depth + 1)
                    continue
                base = Path(name).name
                if re.fullmatch(r"(?:train|test|RUL)_FD\d+\.txt", base, re.I):
                    values = np.loadtxt(io.BytesIO(content), ndmin=2)
                    if not np.isfinite(values).all():
                        raise ValueError(f"nonfinite numeric values: {name}")
                    entry.update(
                        kind="numeric",
                        rows=int(values.shape[0]),
                        columns=int(values.shape[1]),
                        split=base.split("_")[0],
                    )
                    if entry["split"].lower() != "rul":
                        if values.shape[1] != 26:
                            raise ValueError(f"expected 26 C-MAPSS columns: {name}")
                        entry["fields"] = (
                            ["unit", "cycle"]
                            + [f"operating_setting_{i}" for i in range(1, 4)]
                            + [f"sensor_{i}" for i in range(1, 22)]
                        )
                        entry["field_semantics"] = (
                            "Positional C-MAPSS convention; sensor names/units must be confirmed against supplied documentation."
                        )
                        entry["trajectories"] = [
                            {
                                "unit": float(u),
                                "rows": int((values[:, 0] == u).sum()),
                                "cycle_min": float(values[values[:, 0] == u, 1].min()),
                                "cycle_max": float(values[values[:, 0] == u, 1].max()),
                            }
                            for u in np.unique(values[:, 0])
                        ]
                else:
                    lower = base.lower()
                    is_doc = lower.endswith((".pdf", ".md")) or (
                        lower.endswith(".txt")
                        and lower.startswith(("readme", "read_me"))
                    )
                    entry["kind"] = "documentation" if is_doc else "other"
                files.append(entry)

    unpack((store.root / doc["raw_path"]).read_bytes())
    manifest = {
        "dataset_id": document_id,
        "source_url": doc["source_url"],
        "source_document_id": document_id,
        "data_origin": "simulation",
        "files": files,
        "numeric_files_in_vector_index": False,
        "sensor_semantics": "See original readme/papers listed in files; missing names/units are not inferred.",
    }
    write_once(root / "dataset.json", canonical(manifest))
    # Only source documentation is imported, with archive-member provenance in URL fragment.
    for f in files:
        if f["kind"] == "documentation":
            store.import_file(
                store.root / f["path"],
                source=doc["source"],
                source_url=doc["source_url"] + "#member=" + f["name"],
                source_type="time_series",
            )
    return manifest
