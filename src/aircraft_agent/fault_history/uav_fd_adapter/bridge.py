"""Read-only intermediate bridge; never calls HistoryStore.import_file."""
from dataclasses import asdict
import copy
import math
import hashlib
import json
from pathlib import Path
import numpy as np
from aircraft_agent.fault_knowledge.case_models import LicenseReference
from .schema import make_record,FieldDescriptor,TimeConfig
from .quality import variable_quality


class UAVFDHistoryBridge:
    def __init__(self,parser,documents,source_revision,*,firmware_identity=None,dataset_id='uav_fd',provenance_root=None):
        self.parser=parser;self.documents=documents;self.source_revision=source_revision
        if dataset_id not in ('uav_fd','synthetic_fixture'):raise ValueError('unsupported dataset context')
        self.dataset_id=dataset_id
        self.provenance_root=Path(provenance_root) if provenance_root else Path(__file__).resolve().parents[4]/'data/external_datasets/uav_fd'
        self.firmware_identity=copy.deepcopy(firmware_identity)
        self._source()
        self._acquisition()

    def _acquisition(self):
        self.parser.verify()
        if self.dataset_id=='synthetic_fixture':return
        try:
            raw=(self.provenance_root/'inventory/official_inventory.json').read_bytes()
            if hashlib.sha256(raw).hexdigest()!='c78eb0552ad387165fd5b0d0a18814dd9ce4a6ffe70957f711cf4c2b247031fb':raise ValueError('official inventory provenance hash mismatch')
            api=json.loads(raw)
            acquisition=json.loads((self.provenance_root/'inspection/UAV_FD_DOWNLOAD_VALIDATION.json').read_text())
            matches=[f for f in acquisition['files'] if f['sha256']==self.parser.file_id and f['filename']==self.parser.path.name and f['verification']=='PASS']
            if acquisition['status']!='PASS' or len(matches)!=1:raise ValueError('file not in verified acquisition provenance')
            f=matches[0];entries=[e for e in api['files'] if e['key']==f['filename']]
            if api['id']!=7648996 or len(entries)!=1:raise ValueError('official acquisition entry missing')
            entry=entries[0];md5=hashlib.md5()
            with self.parser.path.open('rb') as source:
                for block in iter(lambda:source.read(1024**2),b''):md5.update(block)
            if entry['size']!=self.parser.path.stat().st_size or entry['checksum']!='md5:'+md5.hexdigest() or f['checksum']!=entry['checksum']:
                raise ValueError('acquisition official size/MD5 mismatch')
        except (OSError,KeyError,TypeError) as exc:raise ValueError('acquisition provenance unavailable') from exc

    def _source(self):
        s=self.documents.source(self.source_revision)
        if self.dataset_id=='synthetic_fixture':
            if s['source_id']!='synthetic_fixture' or s['license']!='UNKNOWN' or s['official_url'] is not None or s['commercial_use']!='UNKNOWN':
                raise ValueError('synthetic fixture cannot inherit official dataset license')
            return s
        if (s['source_type']!='experimental_dataset' or s['official_url'] not in ('https://zenodo.org/records/7648996','https://zenodo.org/api/records/7648996')
            or s['source_id']!='uav_fd_7648996' or s['license']!='CC BY 4.0'):
            raise ValueError('UAV-FD dataset source required; not a paper or third-party license')
        return s

    def file_descriptor(self):
        self._acquisition();s=self._source()
        license=LicenseReference(source_id=s['source_id'],source_revision=self.source_revision,license=s['license'],
            commercial_use=s['commercial_use'],redistribution=s['redistribution'],official_url=s['official_url'])
        return dict(dataset_id=self.dataset_id,file_id=self.parser.file_id,source_revision=self.source_revision,source_id=s['source_id'],
            original_filename=self.parser.path.name,original_sha256=self.parser.file_id,file_format='MATLAB Level-5',
            file_size=self.parser.path.stat().st_size,original_file_path=str(self.parser.path.resolve()),
            firmware_identity=copy.deepcopy(self.firmware_identity),license_reference=license.model_dump(),publisher_label=self.parser.path.name)

    def query(self,directory_index,fields,*,timestamp_index=None,time_config=None,topic=None,instance=None,raw_start=None,raw_end=None,offset=0,limit=100):
        if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=1000:raise ValueError('bounded pagination required')
        for value in (raw_start,raw_end):
            if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)):raise ValueError('finite raw time bound required')
        if raw_start is not None and raw_end is not None and raw_start>raw_end:raise ValueError('reversed raw time range')
        if (raw_start is not None or raw_end is not None) and (timestamp_index is None or time_config is None):raise ValueError('time window requires explicitly interpreted raw time axis')
        variable=self.parser.get_variable(self.parser.file_id,directory_index)
        if time_config is not None and self.dataset_id=='uav_fd':
            if time_config.variable_id!=variable.descriptor.variable_id or time_config.field_index!=timestamp_index or time_config.label_directory_index is None:
                raise ValueError('time config must bind exact file/variable/field and label directory')
            label=self.parser.get_variable(self.parser.file_id,time_config.label_directory_index).value
            if label is None or not label.dtype.hasobject or label.size!=variable.value.shape[1]:raise ValueError('time label source does not match matrix')
            labels=[]
            for cell in label.flat:
                if not isinstance(cell,np.ndarray) or cell.dtype.kind not in 'US' or cell.size!=1:raise ValueError('unverified time label encoding')
                labels.append(str(cell.flat[0]))
            if [f.field_name for f in fields]!=labels or labels[timestamp_index]!='TimeUS':raise ValueError('time field differs from actual MAT labels')
        if any(v is not None and abs(v)>2**53 for v in (raw_start,raw_end)):raise ValueError('unsafe time window precision')
        empty=make_record(variable,fields,timestamp_index=timestamp_index,time_config=time_config,topic=topic,instance=instance,stop=0)
        a=variable.value
        mask=np.ones(len(a),dtype=bool)
        if raw_start is not None:mask &= a[:,timestamp_index]>=raw_start
        if raw_end is not None:mask &= a[:,timestamp_index]<=raw_end
        indices=np.flatnonzero(mask);page=indices[offset:offset+limit]
        rows=[int(x) for x in page]
        record=make_record(variable,fields,timestamp_index=timestamp_index,time_config=time_config,topic=topic,instance=instance,
            stop=(rows[-1]+1 if rows else 0),source_rows=rows)
        spec=dict(directory_index=directory_index,fields=[asdict(f) for f in fields],timestamp_index=timestamp_index,
            time_config=asdict(time_config) if time_config else None,topic=topic,instance=instance,raw_start=raw_start,raw_end=raw_end,offset=offset,limit=limit)
        return dict(file=self.file_descriptor(),record=record,query=spec,quality=variable_quality(variable,timestamp_index=timestamp_index),
            matched_rows=len(indices),next_offset=offset+len(rows) if offset+len(rows)<len(indices) else None)

    @staticmethod
    def compatibility_report():
        return dict(status='UNSUPPORTED',scope='formal HistoryStore import / CaseRepository persistence',
            reasons=['HistoryStore Metadata.dataset_id only accepts rflymad','CSV/ULog parse only; fixed RflyMAD license',
                     'Legacy Evidence enum and history_evidence do not accept MAT references'],
            available='Independent read-only streams, native time windows, source_row, quality, approval gating and MAT references',
            writes_performed=False)

    def replay(self,spec):
        spec=dict(spec)
        spec['fields']=tuple(FieldDescriptor(**{**f,'unit_evidence':tuple(f['unit_evidence'])}) for f in spec['fields'])
        if spec['time_config']:
            t=spec['time_config'];spec['time_config']=TimeConfig(**{**t,'evidence':tuple(t['evidence'])})
        return self.query(**spec)

    def rule_input(self,page,registry,bindings,*,controller,firmware_version):
        actual=self.replay(page['query'])
        if page['record'].stream!=actual['record'].stream:raise ValueError('page stream identity mismatch')
        result=registry.adapt(actual['record'],bindings,controller=controller,firmware_version=firmware_version)
        if result['request'] is not None:
            result['request']['evidence'].update(mat_file=actual['file'],mat_quality=actual['quality'])
        return result
