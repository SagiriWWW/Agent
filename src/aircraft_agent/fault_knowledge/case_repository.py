"""Append-only v2 cases, source-verified evidence and explicit human review."""
import copy
from aircraft_agent.common import file_locks as fcntl
import json
import re
import uuid
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
from .case_models import FaultCaseV2,Evidence,ReviewEvent,ScientificAssessment,ExperimentalResult


def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(raw):
    from hashlib import sha256
    return sha256(raw).hexdigest()


def now():return datetime.now(timezone.utc).isoformat()


class CaseRepository:
    def __init__(self,root,documents,history=None):
        self.root=Path(root).resolve();self.documents=documents;self.history=history
    def _path(self,relative):
        p=(self.root/relative).resolve()
        if not p.is_relative_to(self.root):raise ValueError('unsafe path')
        return p
    def _identifier(self,value):
        if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):raise ValueError('invalid identifier')
        return value
    def _write(self,path,value):
        from aircraft_agent.knowledge.ingestion import write_once
        write_once(path,encode(value))
    @contextmanager
    def _lock(self):
        self.root.mkdir(parents=True,exist_ok=True)
        with self._path('repository.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX);yield
    def _license(self,sid):
        s=self.documents.source(sid)
        if re.sub('[^a-z0-9]','',s['source_id'].lower()).startswith('uavfd') and re.sub('[^a-z0-9]','',s['license'].lower())=='ccby40':
            if s['source_type']!='experimental_dataset' or s['official_url'] not in ('https://zenodo.org/records/7648996','https://zenodo.org/api/records/7648996'):
                raise ValueError('UAV-FD license is scoped to the dataset record, not a paper')
        return dict(source_id=s['source_id'],source_revision=sid,license=s['license'],commercial_use=s['commercial_use'],redistribution=s['redistribution'],official_url=s['official_url'])
    def _save_evidence(self,fields):
        e=Evidence.model_validate(dict(evidence_id=None,created_at=now(),**fields)).model_dump()
        e['evidence_id']=sha(encode(e));self._write(self._path(f'evidence/{e["evidence_id"]}.json'),e)
        return self.get_evidence(e['evidence_id'])
    def document_evidence(self,chunk_id,*,official=False):
        t=self.documents.trace_chunk(chunk_id);c=t['chunk'];d=t['document'];sid=c['metadata']['source_revision']
        if official and t['source']['source_type']!='official_document':raise ValueError('not an official source')
        loc={k:v for k,v in c['metadata']['locator'].items() if k in ('line_start','column_start','char_start','char_end')}
        loc.update(page_number=c['page_number'],section=c['section'],source_unit=c['metadata']['source_unit'])
        return self._save_evidence(dict(evidence_type='official_source' if official else 'document_excerpt',source_id=d['source'],source_revision=sid,document_id=d['document_id'],document_revision=d['content_hash'],chunk_id=chunk_id,locator=loc,quoted_content=c['content'],content_hash=c['content_hash'],license_reference=self._license(sid)))
    def _history_reference(self,run_id,stream_id,loc):
        if self.history is None:raise ValueError('history adapter required')
        # Query is read-only and verifies selected raw/array hashes; no values are persisted.
        page=self.history.query(run_id,stream_id,loc['fields'],start=loc['start'],end=loc['end'],limit=1)
        return dict(raw_sha256=page['evidence']['raw_sha256'],array_sha256=page['evidence']['array_sha256'],time_unit=page['time_unit'])
    def history_evidence(self,run_id,stream_id,*,source_revision,fields,start=None,end=None):
        s=self.documents.source(source_revision)
        if re.sub('[^a-z0-9]','',s['source_id'].lower())!='rflymad' or s['commercial_use']!='noncommercial_only':raise ValueError('RflyMAD source restriction required')
        loc=dict(fields=fields,start=start,end=end);ref=self._history_reference(run_id,stream_id,loc)
        return self._save_evidence(dict(evidence_type='flight_log',source_id=s['source_id'],source_revision=source_revision,history_run_id=run_id,history_stream_id=stream_id,locator=loc,record_reference=ref,content_hash=sha(encode(ref)),license_reference=self._license(source_revision)))
    def external_evidence(self,source_revision,*,evidence_type,reference_url,quoted_content,source_record_id=None,rule_id=None,rule_version=None,snapshot_sha256=None):
        s=self.documents.source(source_revision)
        if reference_url!=s['official_url'] or not reference_url or not reference_url.startswith(('https://','http://')):raise ValueError('external reference must belong to registered source URL')
        if evidence_type not in ('document_excerpt','dataset_record','official_source'):raise ValueError('external metadata is not an internal log/result')
        if evidence_type=='official_source' and s['source_type']!='official_document':raise ValueError('not an official source')
        ref=dict(url=reference_url)
        return self._save_evidence(dict(evidence_type=evidence_type,source_id=s['source_id'],source_revision=source_revision,source_record_id=source_record_id,external_source=True,locator={},quoted_content=quoted_content,record_reference=ref,content_hash=sha(encode(dict(quoted_content=quoted_content,record_reference=ref))),license_reference=self._license(source_revision)))
    def snapshot_evidence(self,source_revision,path,*,evidence_type,rule_id=None,rule_version=None):
        if evidence_type not in ('rule_execution','experimental_result'):raise ValueError('invalid result type')
        p=Path(path).resolve()
        if not p.is_file() or p.stat().st_size>1024**2:raise ValueError('bounded result snapshot required')
        raw=p.read_bytes();value=json.loads(raw)
        if evidence_type=='rule_execution':
            if not rule_id or not rule_version or not isinstance(value,dict) or not isinstance(value.get('results'),list) or not any(isinstance(r,dict) and r.get('rule_id')==rule_id and r.get('version')==rule_version for r in value['results']):raise ValueError('rule identity and execution snapshot required')
        else:
            value=ExperimentalResult.model_validate(value).model_dump()
            if not value['method'].strip() or not value['scope'].strip() or any(not c.strip() for c in value['supported_causes']):raise ValueError('nonblank experimental statement required')
        s=self.documents.source(source_revision);ref=dict(snapshot_path=str(p),snapshot_sha256=sha(raw),rule_id=rule_id,rule_version=rule_version)
        return self._save_evidence(dict(evidence_type=evidence_type,source_id=s['source_id'],source_revision=source_revision,locator={},record_reference=ref,content_hash=sha(raw),license_reference=self._license(source_revision)))
    def get_evidence(self,eid):
        self._identifier(eid);raw=json.loads(self._path(f'evidence/{eid}.json').read_text());e=Evidence.model_validate(raw).model_dump()
        if e['evidence_id']!=eid or sha(encode({**e,'evidence_id':None}))!=eid:raise ValueError('evidence hash mismatch')
        if e['license_reference']!=self._license(e['source_revision']):raise ValueError('evidence license mismatch')
        if e['source_id']!=e['license_reference']['source_id']:raise ValueError('evidence source mismatch')
        ref=e['record_reference']
        if e['chunk_id']:
            t=self.documents.trace_chunk(e['chunk_id']);c=t['chunk']
            if c['document_id']!=e['document_id'] or t['document']['content_hash']!=e['document_revision'] or c['metadata']['source_revision']!=e['source_revision'] or c['content']!=e['quoted_content'] or c['content_hash']!=e['content_hash']:raise ValueError('excerpt provenance mismatch')
        elif e['evidence_type']=='flight_log':
            actual=self._history_reference(e['history_run_id'],e['history_stream_id'],e['locator'])
            if sha(encode(actual))!=e['content_hash'] or any(ref[k]!=v for k,v in actual.items()):raise ValueError('history evidence mismatch')
        elif ref and ref['legacy_case_id']:
            old=self.documents.case_record(ref['legacy_case_id'])
            path=self.documents.root/'cases'/f'{ref["legacy_case_id"]}.json'
            if old['case']['source_document_id']!=e['document_id'] or sha(path.read_bytes())!=e['content_hash']:raise ValueError('legacy evidence mismatch')
        elif ref and ref['snapshot_path']:
            raw=Path(ref['snapshot_path']).read_bytes()
            if sha(raw)!=e['content_hash'] or sha(raw)!=ref['snapshot_sha256']:raise ValueError('snapshot hash mismatch')
        elif e['external_source']:
            minimal={k:v for k,v in ref.items() if v is not None}
            if minimal.get('url')!=e['license_reference']['official_url'] or sha(encode(dict(quoted_content=e['quoted_content'],record_reference=minimal)))!=e['content_hash']:raise ValueError('external evidence hash mismatch')
        else:raise ValueError('unsupported/unbound evidence source')
        return e
    def _case_payload(self,case_id,data,previous,migration=None):
        model=FaultCaseV2.model_validate(data).model_dump()
        if model['normalized_fault_type'] or model['verified_causes']:raise ValueError('confirmed classification/causes must use separate reviewed assessment')
        ids=model['evidence_ids'] or [];ev=[self.get_evidence(x) for x in ids]
        if len(set(ids))!=len(ids):raise ValueError('duplicate evidence IDs')
        labels={e['record_reference']['publisher_label'] for e in ev if e['record_reference'] and e['record_reference']['publisher_label'] is not None}
        if model['publisher_label'] is not None and labels and (len(labels)!=1 or model['publisher_label'] not in labels):raise ValueError('publisher label conflicts with source record')
        for did in model['source_document_ids'] or []:self.documents.manifest(did)
        if any(did not in {e['document_id'] for e in ev} for did in model['source_document_ids'] or []):raise ValueError('document lacks evidence association')
        refs={e['source_revision']:e['license_reference'] for e in ev}
        if model['license_reference'] is not None and set(model['license_reference'])!=set(refs):raise ValueError('case license references must match evidence sources')
        for values in (model['claim_evidence'] or {}).values():
            if not values or set(values)-set(ids):raise ValueError('claim support outside evidence set')
        payload=dict(schema_version='fault_case_v2',case_id=case_id,previous_revision=previous,data=model,evidence_ids=ids,source_revisions=sorted(refs),license_references=[refs[k] for k in sorted(refs)],migration=migration)
        revision=sha(encode(payload));return dict(**payload,revision=revision,content_hash=revision)
    def create_case(self,data):
        cid=sha(uuid.uuid4().bytes);record=self._case_payload(cid,data,None)
        self._write(self._path(f'cases/{cid}/{record["revision"]}.json'),record)
        return self.get_case(cid,record['revision'])
    def revise_case(self,case_id,revision,changes):
        old=self.get_case(case_id,revision);data={**old['data'],**changes}
        record=self._case_payload(case_id,data,revision,old['migration']);self._write(self._path(f'cases/{case_id}/{record["revision"]}.json'),record)
        return self.get_case(case_id,record['revision'])
    def _stored_case(self,cid,revision):
        self._identifier(cid);self._identifier(revision)
        r=json.loads(self._path(f'cases/{cid}/{revision}.json').read_text())
        payload={k:v for k,v in r.items() if k not in ('revision','content_hash')}
        if r['case_id']!=cid or r['revision']!=revision or r['content_hash']!=revision or sha(encode(payload))!=revision:raise ValueError('case revision hash mismatch')
        if self._case_payload(cid,r['data'],r['previous_revision'],r['migration'])!=r:raise ValueError('case evidence/metadata mismatch')
        return r
    def events(self,case_id):
        self._identifier(case_id);events=[]
        for p in sorted(self._path(f'reviews/{case_id}').glob('*.json')):
            e=ReviewEvent.model_validate(json.loads(p.read_text())).model_dump()
            if sha(encode({**e,'review_event_id':None}))!=e['review_event_id'] or e['case_id']!=case_id or e['previous_event_id']!=(events[-1]['review_event_id'] if events else None):raise ValueError('review event integrity mismatch')
            events.append(e)
        return events
    def get_case(self,case_id,revision):
        r=self._stored_case(case_id,revision);events=[e for e in self.events(case_id) if e['revision']==revision]
        r['review_status']=events[-1]['new_status'] if events else 'candidate'
        assessment=self._assessment(case_id,revision,r)
        r['scientific_status']=assessment['status'] if assessment else 'not_verified';r['scientific_assessment']=assessment;r['effective_data']=copy.deepcopy(r['data'])
        if assessment:r['effective_data']['verified_causes']=assessment['causes']
        if r['review_status']=='approved':r['effective_data']['normalized_fault_type']=r['data']['proposed_normalized_fault_type']
        return r
    def _check_claims(self,r):
        data=r['data'];support=data['claim_evidence'] or {}
        fields=['system','component','fault_type','fault_injection_method','flight_phase','flight_conditions','platform','flight_controller','firmware_version','sensor_configuration','observed_symptoms','observed_parameters','abnormal_patterns','diagnostic_method','reported_causes','corrective_actions']
        if data['proposed_normalized_fault_type']:fields.append('normalized_fault_type')
        for field in fields:
            if (data.get(field) or field=='normalized_fault_type') and not support.get(field):raise ValueError('critical claim lacks field evidence: '+field)
        for cause in data['reported_causes'] or []:
            if not any(cause in (self.get_evidence(e)['quoted_content'] or '') for e in support.get('reported_causes',[])):raise ValueError('reported cause not directly stated in supporting excerpt')
    def review(self,case_id,revision,*,reviewer,action,reason):
        if not reviewer.strip() or not reason.strip() or action not in ('approve','reject'):raise ValueError('explicit review identity/decision required')
        with self._lock():
            r=self.get_case(case_id,revision)
            if r['review_status']!='candidate':raise ValueError('revision already reviewed')
            if action=='approve':
                if not r['evidence_ids']:raise ValueError('approval requires evidence')
                self._check_claims(r)
            events=self.events(case_id)
            e=ReviewEvent(case_id=case_id,revision=revision,reviewer=reviewer,action=action,timestamp=now(),reason=reason,evidence_ids=r['evidence_ids'],previous_status='candidate',new_status='approved' if action=='approve' else 'rejected',previous_event_id=events[-1]['review_event_id'] if events else None).model_dump()
            e['review_event_id']=sha(encode(e));self._write(self._path(f'reviews/{case_id}/{len(events):012d}.json'),e);return e
    def _validate_scientific_support(self,r,causes,evidence_ids):
        if not causes or not evidence_ids or set(evidence_ids)-set(r['evidence_ids']):raise ValueError('explicit cause support within case required')
        supported=set()
        for eid in evidence_ids:
            e=self.get_evidence(eid)
            if e['external_source'] or e['evidence_type']!='experimental_result':raise ValueError('local experimental evidence required')
            result=json.loads(Path(e['record_reference']['snapshot_path']).read_text())
            if result.get('result')!='supported' or not result.get('method') or not result.get('scope'):raise ValueError('experimental result not supportive')
            supported.update(result['supported_causes'])
        if set(causes)-supported:raise ValueError('cause not explicitly supported by experiment')
    def _assessment(self,case_id,revision,r):
        p=self._path(f'assessments/{case_id}/{revision}.json')
        if not p.exists():return None
        a=ScientificAssessment.model_validate(json.loads(p.read_text())).model_dump()
        if a['case_id']!=case_id or a['revision']!=revision or sha(encode({**a,'assessment_id':None}))!=a['assessment_id']:raise ValueError('assessment hash/identity mismatch')
        self._validate_scientific_support(r,a['causes'],a['evidence_ids']);return a
    def assess_science(self,case_id,revision,*,assessor,status,causes,evidence_ids,reason):
        if not assessor.strip() or not reason.strip():raise ValueError('explicit scientific assessment required')
        with self._lock():
            r=self._stored_case(case_id,revision)
            self._validate_scientific_support(r,causes,evidence_ids)
            a=ScientificAssessment(case_id=case_id,revision=revision,assessor=assessor,status=status,causes=causes,evidence_ids=evidence_ids,reason=reason,timestamp=now()).model_dump()
            a['assessment_id']=sha(encode(a));self._write(self._path(f'assessments/{case_id}/{revision}.json'),a);return a
    def migrate_v1(self,legacy_case_id):
        old=self.documents.case_record(legacy_case_id);path=self.documents.root/'cases'/f'{legacy_case_id}.json';oldsha=sha(path.read_bytes())
        migrationpath=self._path(f'migrations/{self._identifier(legacy_case_id)}.json')
        if migrationpath.exists():
            m=json.loads(migrationpath.read_text())
            if m['legacy_record_sha256']!=oldsha:raise ValueError('legacy record changed')
            return self.get_case(m['case_id'],m['revision'])
        c=old['case'];sid=old['source_revision']
        labels=[x.get('publisher_label') for x in c['evidence'] or [] if x.get('publisher_label') is not None]
        ref=dict(legacy_case_id=legacy_case_id,legacy_record_sha256=oldsha,publisher_label=labels[0] if len(set(labels))==1 else None)
        e=self._save_evidence(dict(evidence_type='dataset_record',source_id=self.documents.source(sid)['source_id'],source_revision=sid,document_id=c['source_document_id'],document_revision=self.documents.manifest(c['source_document_id'])['document']['content_hash'],source_record_id=c['source_record_id'],locator={},record_reference=ref,content_hash=oldsha,license_reference=self._license(sid)))
        labels=[x.get('publisher_label') for x in c['evidence'] or [] if x.get('publisher_label') is not None]
        data=dict(source_document_ids=[c['source_document_id']],source_dataset=self.documents.source(sid)['source_id'],publisher_case_id=c['source_record_id'],publisher_label=labels[0] if len(set(labels))==1 else None,source_record_ids=[c['source_record_id']] if c['source_record_id'] else None,history_run_ids=[x['run_id'] for x in c['evidence'] or [] if x.get('run_id')],evidence_ids=[e['evidence_id']],observed_symptoms=c['symptoms'],flight_phase=c['flight_phase'],observed_parameters=c['observed_parameters'],diagnostic_method=c['diagnostic_method'],reported_causes=c['reported_causes'],corrective_actions=c['corrective_actions'],system=c['system'],component=c['component'],fault_type=c['fault_type'])
        cid=sha(encode(['explicit_v1_migration',legacy_case_id,sid]))
        migration=dict(legacy_case_id=legacy_case_id,legacy_content_hash=legacy_case_id,legacy_record_sha256=oldsha,legacy_verification_status=c['verification_status'])
        record=self._case_payload(cid,data,None,migration);self._write(self._path(f'cases/{cid}/{record["revision"]}.json'),record)
        self._write(migrationpath,dict(case_id=cid,revision=record['revision'],legacy_record_sha256=oldsha));return self.get_case(cid,record['revision'])
