"""Independent document corpus; manifest-last publication, immutable artifacts."""
import json
import re
from datetime import datetime,timezone
from pathlib import Path
from aircraft_agent.knowledge.ingestion import canonical,clean,digest,write_once
from .models import Document,KnowledgeChunk,FaultCase,Source
from .parsers import parse

PIPELINE='fault-knowledge-3a-v2'


class FaultKnowledgeStore:
    def __init__(self,root):self.root=Path(root).resolve()
    def _path(self,relative):
        p=(self.root/relative).resolve()
        if not p.is_relative_to(self.root):raise ValueError('unsafe storage path')
        return p
    def _id(self,value):
        if not re.fullmatch('[a-f0-9]{64}',value):raise ValueError('invalid identity')
        return value
    def register_source(self,source):
        s=Source.model_validate(source).model_dump()
        if not s['source_id'].strip():raise ValueError('source identity required')
        if not s['license'].strip():s['license']='UNKNOWN'
        if re.sub('[^a-z0-9]','',s['source_id'].lower())=='rflymad':
            if s['commercial_use'] not in ('UNKNOWN','noncommercial_only'):raise ValueError('RflyMAD non-commercial restriction required')
            if s['license'].strip().lower() not in ('unknown','custom','custom non-commercial terms','rflymad custom non-commercial terms'):
                raise ValueError('RflyMAD custom terms cannot be relabelled')
            s['commercial_use']='noncommercial_only'
        sid=digest(canonical(s));write_once(self._path(f'sources/{sid}.json'),canonical(s));return sid
    def source(self,sid):
        raw=self._path(f'sources/{self._id(sid)}.json').read_bytes()
        if digest(raw)!=sid:raise ValueError('source hash mismatch')
        return Source.model_validate(json.loads(raw)).model_dump()
    def manifest(self,docid):
        m=json.loads(self._path(f'documents/{self._id(docid)}.json').read_text())
        if m['document']['document_id']!=docid:raise ValueError('document identity mismatch')
        self.source(m['source_revision'])
        for e in m['artifacts']:
            if digest(self._path(e['path']).read_bytes())!=e['sha256']:raise ValueError('artifact hash mismatch')
        return m
    def documents(self):
        return [self.manifest(p.stem)['document'] for p in sorted(self._path('documents').glob('*.json'))]
    def import_file(self,path,source_revision,*,metadata=None):
        source=self.source(source_revision);metadata=metadata or {}
        allowed={'title','document_type','version','publication_date','retrieval_date','language','knowledge_category','system'}
        if set(metadata)-allowed:raise ValueError('unsupported explicit metadata')
        if metadata.get('version') is not None and source['version'] is not None and metadata['version']!=source['version']:raise ValueError('version conflicts with source; register another revision')
        path=Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size>32*1024**2:raise ValueError('bounded regular document required')
        suffix=path.suffix.lower()
        if suffix not in ('.pdf','.md','.markdown','.html','.htm'):raise ValueError('unsupported document format')
        raw=path.read_bytes();sha=digest(raw)
        did=digest(canonical([source_revision,sha,suffix,metadata,PIPELINE]))
        destination=self._path(f'documents/{did}.json')
        if destination.exists():return self.manifest(did)['document']
        rawpath=f'raw/{sha}/original{suffix}';write_once(self._path(rawpath),raw)
        d=Document(document_id=did,title=metadata.get('title'),document_type=metadata.get('document_type') or source['source_type'],source=source['source_id'],source_url=source['official_url'],version=metadata.get('version') or source['version'],publication_date=metadata.get('publication_date'),retrieval_date=metadata.get('retrieval_date') or source['retrieval_date'],language=metadata.get('language'),license=source['license'],content_hash=sha,original_file_path=rawpath,ingestion_status='failed').model_dump()
        units=[];chunks=[];error=None
        try:
            units,title=parse(self._path(rawpath),source['official_url'])
            if d['title'] is None:d['title']=title
            for i,u in enumerate(units):
                content=u['text'].strip() if u['kind']=='code' else clean(u['text'])
                if not content:continue
                chunkindex=len(chunks)
                c=KnowledgeChunk(chunk_id=digest(canonical([did,chunkindex,u,content])),document_id=did,chunk_index=chunkindex,section=u['section'] or None,page_number=u['page'],content=content,content_hash=digest(content.encode()),metadata=dict(source_unit=i,locator=u['locator'],headings=u.get('headings',[]),heading_path=[h['title'] for h in u.get('headings',[])] if u.get('headings') else ([u['section']] if u['section'] else []),links=u['links'],kind=u['kind'],oversized=len(content)>4000,cleaner='NFKC/space-normalization (code strip only)',license=source['license'],commercial_use=source['commercial_use'],source_revision=source_revision,knowledge_category=metadata.get('knowledge_category'),system=metadata.get('system'))).model_dump()
                chunks.append(c)
            d['ingestion_status']='complete' if chunks else 'empty'
        except Exception as exc:
            # Commit failure without partial chunks; preserve original bytes for inspection.
            error=dict(type=type(exc).__name__,message=str(exc)[:500]);units=[];chunks=[]
        artifacts=[dict(path=rawpath,sha256=sha)]
        for name,values in [('parsed',units),('chunks',chunks)]:
            rel=f'{name}/{did}.json';payload=canonical(values);write_once(self._path(rel),payload);artifacts.append(dict(path=rel,sha256=digest(payload)))
        if path.read_bytes()!=raw:raise ValueError('input changed during ingestion')
        previous=[old['document_id'] for old in self.documents() if old['source']==d['source'] and old['source_url']==d['source_url'] and old['version']==d['version'] and old['document_id']!=did]
        manifest=dict(schema=PIPELINE,metadata_inputs=metadata,document=d,source_revision=source_revision,original_filename=path.name,bytes=len(raw),previous_documents=previous,artifacts=artifacts,error=error,empty_pages=[u['page'] for u in units if u['kind']=='empty_page'],warnings=['No extracted text; OCR not performed'] if d['ingestion_status']=='empty' else [],ingested_at=datetime.now(timezone.utc).isoformat())
        write_once(destination,canonical(manifest));return d
    def chunks(self,docid):
        self.manifest(docid)
        return [KnowledgeChunk.model_validate(x).model_dump() for x in json.loads(self._path(f'chunks/{docid}.json').read_text())]
    def trace_chunk(self,chunk_id):
        self._id(chunk_id)
        for document in self.documents():
            for c in self.chunks(document['document_id']):
                if c['chunk_id']==chunk_id:
                    m=self.manifest(document['document_id']);unit=json.loads(self._path(f'parsed/{document["document_id"]}.json').read_text())[c['metadata']['source_unit']]
                    return dict(chunk=c,document=document,source=self.source(m['source_revision']),parsed_source_unit=unit)
        raise KeyError('unknown chunk')
    def add_case(self,docid,case):
        m=self.manifest(docid)
        if m['document']['ingestion_status'] not in ('complete','empty'):raise ValueError('cannot attach case to failed document')
        c=FaultCase.model_validate(case).model_dump()
        if c['source_document_id'] not in (None,docid):raise ValueError('case document mismatch')
        if c['case_id'] is not None:raise ValueError('case ID is generated')
        c['source_document_id']=docid;c['case_id']=digest(canonical(c))
        source=self.source(m['source_revision']);record=dict(case=c,source_revision=m['source_revision'],license=source['license'],commercial_use=source['commercial_use'])
        write_once(self._path(f'cases/{c["case_id"]}.json'),canonical(record));return c
    def case_record(self,case_id):
        record=json.loads(self._path(f'cases/{self._id(case_id)}.json').read_text())
        case=FaultCase.model_validate(record['case']).model_dump()
        check={**case,'case_id':None}
        if case['case_id']!=case_id or digest(canonical(check))!=case_id:raise ValueError('case hash mismatch')
        m=self.manifest(case['source_document_id'])
        source=self.source(m['source_revision'])
        if record['source_revision']!=m['source_revision'] or record['license']!=source['license'] or record['commercial_use']!=source['commercial_use']:
            raise ValueError('case provenance mismatch')
        return record
    def cases(self,docid):
        self.manifest(docid)
        records=[self.case_record(p.stem) for p in sorted(self._path('cases').glob('*.json'))]
        return [r['case'] for r in records if r['case']['source_document_id']==docid]
    def link_history_case(self,docid,history_store,run_id,*,filters=None):
        m=self.manifest(docid);source=self.source(m['source_revision'])
        if re.sub('[^a-z0-9]','',source['source_id'].lower())!='rflymad' or source['commercial_use']!='noncommercial_only':
            raise ValueError('RflyMAD history links require restricted RflyMAD source')
        runs=history_store.search(filters=filters,limit=100)['results']
        run=next((r for r in runs if r['run_id']==run_id),None)
        if run is None:raise ValueError('history run unavailable; narrow filters if needed')
        evidence=dict(kind='history_run',run_id=run_id,raw_sha256=run['raw']['sha256'],publisher_case=run['metadata']['publisher_case'],publisher_label=run['metadata']['label'],label_evidence=run['metadata']['label_evidence'],group_id=run['metadata']['group_id'],license=run['license'])
        return self.add_case(docid,dict(source_record_id=run['metadata']['publisher_case'],evidence=[evidence]))
