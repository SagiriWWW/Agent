"""JSON CLI: numeric data stays outside document retrieval."""
import argparse
import json
from . import HistoryStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('action', choices=['import', 'search', 'query', 'compare'])
    parser.add_argument('arguments', help='Path to JSON keyword arguments')
    args = parser.parse_args()
    store = HistoryStore(args.root)
    method = store.import_file if args.action == 'import' else getattr(store, args.action)
    print(json.dumps(method(**json.loads(open(args.arguments).read())), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
