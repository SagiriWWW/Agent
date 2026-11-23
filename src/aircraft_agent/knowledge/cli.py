"""python -m aircraft_agent.knowledge.cli --help"""

import argparse
import json
from pathlib import Path
from .ingestion import KnowledgeStore
from .sources import SEEDS, SOURCES, download, inventory


def main():
    p = argparse.ArgumentParser(
        description="Local fault knowledge ingestion and retrieval"
    )
    p.add_argument("--root", type=Path, default=Path("data"))
    sub = p.add_subparsers(dest="command", required=True)
    seed = sub.add_parser("seed")
    seed.add_argument("--max-records", type=int, default=800)
    d = sub.add_parser("download")
    d.add_argument("url")
    d.add_argument("--source", required=True)
    d.add_argument("--type", required=True)
    d.add_argument("--max-mb", type=int, default=128)
    i = sub.add_parser("import")
    i.add_argument("file", type=Path)
    i.add_argument("--source", required=True)
    i.add_argument("--url", required=True)
    i.add_argument("--type", required=True)
    t = sub.add_parser("cmapss")
    t.add_argument("--document-id")
    t.add_argument("--ii", action="store_true")
    t.add_argument("--max-mb", type=int, default=128)
    b = sub.add_parser("build")
    b.add_argument(
        "--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    q = sub.add_parser("search")
    q.add_argument("query")
    q.add_argument(
        "--mode", choices=["auto", "bm25", "hybrid", "vector"], default="auto"
    )
    q.add_argument("--top-k", type=int, default=5)
    for key in [
        "aircraft-type",
        "engine-type",
        "system",
        "component",
        "fault-type",
        "source",
        "source-type",
    ]:
        q.add_argument("--" + key)
    sub.add_parser("inventory")
    sub.add_parser("verify")
    args = p.parse_args()
    store = KnowledgeStore(args.root)
    if args.command == "seed":
        result = []
        for source, url, kind in SEEDS:
            options = (
                {
                    "max_records": args.max_records,
                    "record_pattern": r"vibrat|hydraulic|electric|generator",
                }
                if source == "faa_sdr"
                else {}
            )
            record = download(store, source, url, kind, **options)
            result.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    elif args.command == "download":
        result = download(
            store, args.source, args.url, args.type, max_bytes=args.max_mb * 1024**2
        )
    elif args.command == "import":
        result = store.import_file(
            args.file, source=args.source, source_url=args.url, source_type=args.type
        )
    elif args.command == "cmapss":
        from .datasets import import_cmapss

        if args.document_id:
            docid = args.document_id
        else:
            source = "nasa_cmapss_ii" if args.ii else "nasa_cmapss"
            url = next(x[1] for x in SOURCES if x[0] == source)
            record = download(
                store, source, url, "time_series", max_bytes=args.max_mb * 1024**2
            )
            if record["status"] != "downloaded":
                print(json.dumps(record, ensure_ascii=False, indent=2))
                return
            docid = record["document_id"]
        result = import_cmapss(store, docid)
    elif args.command == "build":
        from .embeddings import build_index

        result = build_index(store, args.model)
    elif args.command == "search":
        from .retrieval import search

        result = search(
            store,
            args.query,
            mode=args.mode,
            top_k=args.top_k,
            **{
                k: getattr(args, k)
                for k in [
                    "aircraft_type",
                    "engine_type",
                    "system",
                    "component",
                    "fault_type",
                    "source",
                    "source_type",
                ]
            },
        )
    elif args.command == "verify":
        result = {
            "verified": [
                store.verify_document(d["document_id"])["document_id"]
                for d in store.documents()
            ]
        }
    else:
        result = inventory(store)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
