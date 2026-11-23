"""Immutable numeric experiments. Retrieval scores are never diagnostic probabilities."""
import csv
import hashlib
import io
import json
import re
import struct
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from aircraft_agent.knowledge.ingestion import canonical, write_once


class Metadata(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    dataset_id: str = Field(pattern='^rflymad$')
    publisher_case: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    data_domain: str = Field(pattern='^(real|sil|hil|unknown)$')
    label: str = ''
    label_evidence: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def evidence_required(self):
        if self.label and not any(x.strip() for x in self.label_evidence):
            raise ValueError('label requires evidence')
        return self


LICENSE = dict(name='RflyMAD custom non-commercial terms', commercial_use='requires_author_permission',
               source_url='https://github.com/rfly-openha/documents/blob/main/4_resources/dataset.md#8-licence')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def integer(value):
    if isinstance(value, bool) or not re.fullmatch(r'[0-9]+', str(value)):
        raise ValueError('integer timestamp required')
    return int(value)


def parse(path, timestamp_field, topics):
    if path.suffix.lower() == '.csv':
        rows = list(csv.reader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
        if len(rows) < 2 or len(set(rows[0])) != len(rows[0]) or timestamp_field not in rows[0]:
            raise ValueError('invalid CSV header or empty table')
        headers = rows[0]
        if any(len(row) != len(headers) for row in rows[1:]):
            raise ValueError('ragged CSV')
        data = {}
        for i, field in enumerate(headers):
            values = [r[i] for r in rows[1:]]
            data[field] = np.array([integer(v) for v in values], dtype=np.uint64) if field == timestamp_field else np.array([float(v) if v else np.nan for v in values])
        return [('table', 0, data)], {}, 'csv-v1'
    if path.suffix.lower() != '.ulg':
        raise ValueError('unsupported_format')
    from pyulog import ULog
    import importlib.metadata
    # Verify framing: pyulog alone may tolerate a truncated final record.
    with path.open('rb') as f:
        if f.read(16)[:7] != b'ULog\x01\x12\x35':
            raise ValueError('invalid ULog')
        while head := f.read(3):
            if len(head) != 3 or len(f.read(struct.unpack('<H', head[:2])[0])) != struct.unpack('<H', head[:2])[0]:
                raise ValueError('truncated ULog')
    u = ULog(str(path))
    if u.file_corruption:
        raise ValueError('corrupt ULog')
    return [(d.name, d.multi_id, d.data) for d in u.data_list if timestamp_field in d.data and (topics is None or d.name in topics)], {k: str(v) for k, v in u.msg_info_dict.items() if k in ('sys_name', 'ver_sw', 'ver_sw_release')}, 'pyulog-' + importlib.metadata.version('pyulog')


class HistoryStore:
    def __init__(self, root):
        self.root = Path(root)

    def import_file(self, path, metadata, expected_sha256, *, timestamp_field='timestamp', time_unit='us', units=None, topics=None):
        meta = Metadata.model_validate(metadata).model_dump()
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024**2:
            raise ValueError('bounded regular file required')
        raw = path.read_bytes()
        if sha(raw) != expected_sha256:
            raise ValueError('source hash mismatch')
        if time_unit not in ('us', 'ms', 's', 'ns'):
            raise ValueError('unsupported time unit')
        units = units or {}
        for value in units.values():
            if set(value) != {'unit', 'evidence'} or not value['unit'] or not value['evidence'].strip():
                raise ValueError('unit evidence required')
        parsed, firmware, parser = parse(path, timestamp_field, topics)
        if not parsed:
            raise ValueError('no streams')
        known = {f'{name}/{field}' for name, _, data in parsed for field in data if field != timestamp_field}
        if set(units) - known:
            raise ValueError('unknown unit field')
        identity = dict(metadata=meta, raw_sha256=expected_sha256, timestamp_field=timestamp_field, time_unit=time_unit, units=units, topics=topics, parser=parser, schema='history-v1')
        rid = sha(canonical(identity))
        rawpath = f'raw/{expected_sha256}/source{path.suffix.lower()}'
        write_once(self.root / rawpath, raw)
        streams = []
        for number, (name, instance, data) in enumerate(parsed):
            stamps = data[timestamp_field]
            if stamps.dtype.kind not in 'ui' or not len(stamps):
                raise ValueError('nonempty integer timestamps required')
            arrays = {'timestamp': stamps}
            channels = {}
            for i, (field, values) in enumerate(data.items()):
                if field == timestamp_field:
                    continue
                if values.dtype.kind not in 'buif' or len(values) != len(stamps):
                    raise ValueError('unsupported numeric array')
                key = f'v{i}'
                arrays[key] = values
                channels[field] = dict(array=key, **units.get(f'{name}/{field}', {'unit': None, 'evidence': None}))
            buf = io.BytesIO(); np.savez_compressed(buf, **arrays); content = buf.getvalue()
            rel = f'arrays/{sha(content)}.npz'; write_once(self.root / rel, content)
            diffs = [int(b)-int(a) for a,b in zip(stamps, stamps[1:])]
            positive = [d for d in diffs if d > 0]
            streams.append(dict(stream_id=f's{number}', topic=name, instance=instance, path=rel, sha256=sha(content), rows=len(stamps), time_unit=time_unit, channels=channels,
                                time_quality=dict(backward_steps=sum(d<0 for d in diffs), duplicate_steps=sum(d==0 for d in diffs), min_positive_interval=min(positive) if positive else None, max_positive_interval=max(positive) if positive else None)))
        if path.read_bytes() != raw:
            raise ValueError('source changed during import')
        case = dict(case_id=rid, source='RflyMAD', source_url=LICENSE['source_url'], aircraft_type='', flight_controller=firmware.get('sys_name',''), system='', component='', fault_type='', flight_phase='', symptoms=[], sensor_features={}, root_cause='', diagnostic_process=[], corrective_actions=[], verification_result='', evidence=meta['label_evidence'])
        result = dict(run_id=rid, **identity, license=LICENSE, firmware=firmware, raw=dict(path=rawpath, sha256=expected_sha256, bytes=len(raw)), streams=streams, case=case, physical_onset=None, numeric_files_in_vector_index=False)
        write_once(self.root / 'runs' / f'{rid}.json', canonical(result))
        return result

    def _load(self, run_id):
        if not re.fullmatch('[a-f0-9]{64}', run_id):
            raise ValueError('invalid run id')
        result = json.loads((self.root / 'runs' / f'{run_id}.json').read_text())
        self._verify(result['raw'])
        return result

    def _verify(self, entry):
        path = (self.root / entry['path']).resolve()
        if not path.is_relative_to(self.root.resolve()) or sha(path.read_bytes()) != entry['sha256']:
            raise ValueError('artifact hash mismatch or unsafe path')
        return path

    def search(self, query='', filters=None, limit=20):
        filters = filters or {}
        allowed = {'dataset_id', 'publisher_case', 'group_id', 'data_domain', 'label', 'flight_controller'}
        if set(filters) - allowed:
            raise ValueError('unknown filter')
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('invalid limit')
        results = []
        for p in sorted((self.root / 'runs').glob('*.json')):
            run = self._load(p.stem)
            fields = {**run['metadata'], 'flight_controller': run['case']['flight_controller']}
            if all(fields.get(k) == v for k,v in filters.items()) and query.casefold() in json.dumps(fields, ensure_ascii=False).casefold():
                results.append(run)
        return dict(results=results[:limit], total=len(results), match_method='literal_metadata', confidence=None)

    def _selection(self, run_id, stream_id, fields, start=None, end=None):
        for value in (start, end):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError('integer time bound required')
        if start is not None and end is not None and start > end:
            raise ValueError('reversed window')
        run = self._load(run_id)
        stream = next((s for s in run['streams'] if s['stream_id'] == stream_id), None)
        if not stream or not fields or len(fields)>32 or set(fields)-set(stream['channels']):
            raise ValueError('unknown stream/fields')
        with np.load(self._verify(stream), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        t = arrays['timestamp']
        indices = np.flatnonzero((t >= start if start is not None else np.ones(len(t),dtype=bool)) & (t <= end if end is not None else np.ones(len(t),dtype=bool)))
        return run, stream, arrays, indices

    def query(self, run_id, stream_id, fields, start=None, end=None, offset=0, limit=100):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1<=limit<=1000:
            raise ValueError('invalid pagination')
        run, stream, arrays, indices = self._selection(run_id, stream_id, fields, start, end)
        rows=[]
        for i in indices[offset:offset+limit]:
            values={}
            for f in fields:
                v=arrays[stream['channels'][f]['array']][i].item()
                values[f]=v if np.isfinite(v) else None
            rows.append(dict(source_row=int(i), timestamp=int(arrays['timestamp'][i]), values=values))
        return dict(rows=rows, total_rows=len(indices), confidence=None, license=run['license'], channels={f:stream['channels'][f] for f in fields}, time_unit=stream['time_unit'], evidence=dict(run_id=run_id, stream_id=stream_id, raw_sha256=run['raw']['sha256'], array_sha256=stream['sha256']))

    def compare(self, left, right, fields):
        selections=[self._selection(fields=fields, **side) for side in (left,right)]
        result={}
        for f in fields:
            channels=[s[1]['channels'][f] for s in selections]
            if not channels[0]['unit'] or channels[0]['unit'] != channels[1]['unit']:
                raise ValueError('known identical units required')
            stats=[]
            for run, stream, arrays, indices in selections:
                x=arrays[stream['channels'][f]['array']][indices].astype(float)
                finite=x[np.isfinite(x)]
                stats.append(dict(total=len(x), finite=len(finite), nonfinite=len(x)-len(finite), mean=float(finite.mean()) if len(finite) else None, std=float(finite.std()) if len(finite) else None, min=float(finite.min()) if len(finite) else None, max=float(finite.max()) if len(finite) else None))
            result[f]=dict(unit=channels[0]['unit'], left=stats[0], right=stats[1], mean_difference=stats[1]['mean']-stats[0]['mean'] if all(s['mean'] is not None for s in stats) else None)
        return dict(fields=result, selections=[left,right], causal_conclusion=None, confidence=None, licenses=[s[0]['license'] for s in selections], limitation='Descriptive sample statistics; operating conditions not matched automatically; no physical-fault attribution.')
