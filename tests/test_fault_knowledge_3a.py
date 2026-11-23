import hashlib
import json
import pytest


def store(tmp_path,source='fixture',**updates):
    from aircraft_agent.fault_knowledge import FaultKnowledgeStore
    s=FaultKnowledgeStore(tmp_path/'kb')
    sid=s.register_source(dict(source_id=source,source_type='official_document',official_url='https://example.org/v1/',version='v1',**updates))
    return s,sid


def test_all_business_fields_allow_empty():
    from aircraft_agent.fault_knowledge import Document,KnowledgeChunk,FaultCase
    for cls in (Document,KnowledgeChunk,FaultCase):
        assert all(v is None for v in cls().model_dump().values())


def test_markdown_hierarchy_chunks_mapping_and_hash(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'doc.md';p.write_text('# A\n\nfirst para\n\n## B\n\nsecond para\n\n```\n# not a heading\n```\n')
    d=s.import_file(p,sid,metadata={'title':'explicit'})
    assert d['ingestion_status']=='complete'
    assert d['content_hash']==hashlib.sha256(p.read_bytes()).hexdigest()
    c=s.chunks(d['document_id'])
    assert c[1]['section']=='A / B'
    assert '# not a heading' in c[-1]['content']
    assert [x['chunk_index'] for x in c]==list(range(len(c)))
    assert all(x['document_id']==d['document_id'] and x['metadata']['locator'] for x in c)
    assert s.trace_chunk(c[0]['chunk_id'])['document']['original_file_path']==d['original_file_path']


def test_html_headings_paragraphs_links_and_script_exclusion(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'doc.html'
    p.write_text('<html><head><title>Original</title><script>secret</script></head><body><h1>A</h1><p>See <a href="../x">manual</a>.</p><h2>B</h2><p>text</p></body></html>')
    d=s.import_file(p,sid);c=s.chunks(d['document_id'])
    assert d['title']=='Original'
    assert c[0]['metadata']['links'][0]['url']=='https://example.org/x'
    assert c[1]['section']=='A / B'
    assert all('secret' not in x['content'] for x in c)


def pdf(path):
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject,NameObject,DecodedStreamObject
    w=PdfWriter()
    for text in ('first page','second page'):
        page=w.add_blank_page(width=300,height=300)
        font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
        page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):w._add_object(font)})})
        content=DecodedStreamObject();content.set_data(f'BT /F1 12 Tf 10 200 Td ({text}) Tj ET'.encode())
        page[NameObject('/Contents')]=w._add_object(content)
    w.write(path)


def test_pdf_physical_pages(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'doc.pdf';pdf(p)
    d=s.import_file(p,sid);c=s.chunks(d['document_id'])
    assert [x['page_number'] for x in c]==[1,2]
    assert c[0]['content']=='first page'


def test_idempotence_new_content_revision_and_unknown_metadata(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('one')
    a=s.import_file(p,sid);b=s.import_file(p,sid)
    assert a==b and a['publication_date'] is None and a['license']=='UNKNOWN'
    p.write_text('two');c=s.import_file(p,sid)
    assert c['document_id']!=a['document_id']
    assert s.manifest(c['document_id'])['previous_documents']==[a['document_id']]
    assert s.chunks(a['document_id'])[0]['content']=='one'


def test_source_versions_are_separate_and_license_propagates(tmp_path):
    s,sid=store(tmp_path,'rflymad',license='custom',commercial_use='noncommercial_only')
    p=tmp_path/'a.md';p.write_text('fixture metadata only')
    a=s.import_file(p,sid)
    assert s.chunks(a['document_id'])[0]['metadata']['commercial_use']=='noncommercial_only'
    with pytest.raises(ValueError):s.register_source(dict(source_id='rflymad',source_type='experimental_dataset',commercial_use='allowed'))
    sid2=s.register_source(dict(source_id='fixture',source_type='official_document',version='v2'))
    assert s.import_file(p,sid2)['document_id']!=a['document_id']


def test_failed_pdf_retains_raw_and_no_success_chunks(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.pdf';p.write_bytes(b'broken')
    d=s.import_file(p,sid)
    assert d['ingestion_status']=='failed'
    assert (s.root/d['original_file_path']).read_bytes()==b'broken'
    assert s.manifest(d['document_id'])['error']
    assert s.chunks(d['document_id'])==[]


def test_chunk_not_fixed_character_slicing_and_no_invented_metadata(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('# Title\n\n'+'a'*6000+'\n\nfinal paragraph')
    d=s.import_file(p,sid);c=s.chunks(d['document_id'])
    assert len(c)==2 and len(c[0]['content'])==6000
    assert d['language'] is None and d['publication_date'] is None
    assert c[0]['metadata']['oversized'] is True


def test_case_history_reference_and_no_inferred_cause(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('source statement')
    d=s.import_file(p,sid)
    case=s.add_case(d['document_id'],{'source_record_id':'publisher/1','evidence':[{'kind':'history_run','run_id':'a'*64,'raw_sha256':'b'*64,'source':'fixture'}]})
    assert case['reported_causes'] is None and case['source_document_id']==d['document_id']
    assert s.cases(d['document_id'])[0]['evidence'][0]['run_id']=='a'*64


def test_tamper_and_unsafe_ids_rejected(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('text')
    d=s.import_file(p,sid);(s.root/d['original_file_path']).write_text('bad')
    with pytest.raises(ValueError):s.chunks(d['document_id'])
    with pytest.raises(ValueError):s.manifest('../escape')


def test_pdf_empty_pages_are_explicitly_reported(tmp_path):
    from pypdf import PdfWriter
    s,sid=store(tmp_path);p=tmp_path/'blank.pdf'
    w=PdfWriter();w.add_blank_page(300,300);w.write(p)
    d=s.import_file(p,sid)
    assert d['ingestion_status']=='empty'
    assert s.manifest(d['document_id'])['empty_pages']==[1]


def test_setext_and_unterminated_html_failure(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('Top\n===\n\none\n\nSub\n---\n\ntwo')
    assert s.chunks(s.import_file(p,sid)['document_id'])[1]['section']=='Top / Sub'
    p=tmp_path/'bad.html';p.write_text('<h1>not closed')
    assert s.import_file(p,sid)['ingestion_status']=='failed'


def test_source_metadata_version_mismatch_is_rejected(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('text')
    with pytest.raises(ValueError):s.import_file(p,sid,metadata={'version':'v2'})


def test_changed_chunk_file_is_detected(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('text')
    d=s.import_file(p,sid);cid=s.chunks(d['document_id'])[0]['chunk_id']
    (s.root/'chunks'/f'{d["document_id"]}.json').write_text('[]')
    with pytest.raises(ValueError):s.trace_chunk(cid)


def test_history_link_checks_run_and_preserves_publisher_label(tmp_path):
    from aircraft_agent.fault_history import HistoryStore
    s,sid=store(tmp_path,'rflymad');p=tmp_path/'metadata.md';p.write_text('publisher metadata')
    d=s.import_file(p,sid)
    h=HistoryStore(tmp_path/'history');csv=tmp_path/'a.csv';csv.write_text('timestamp,x\n1,2\n')
    r=h.import_file(csv,dict(dataset_id='rflymad',publisher_case='publisher/1',group_id='g',data_domain='real',label='publisher_motor_injection',label_evidence=['fixture']),hashlib.sha256(csv.read_bytes()).hexdigest())
    case=s.link_history_case(d['document_id'],h,r['run_id'])
    assert case['source_record_id']=='publisher/1'
    assert case['fault_type'] is None and case['reported_causes'] is None
    assert case['evidence'][0]['publisher_label']=='publisher_motor_injection'
    assert s.case_record(case['case_id'])['commercial_use']=='noncommercial_only'
    with pytest.raises(ValueError):s.link_history_case(d['document_id'],h,'0'*64)


def test_case_tampering_is_detected(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('source')
    d=s.import_file(p,sid);c=s.add_case(d['document_id'],{})
    path=s.root/'cases'/f'{c["case_id"]}.json';r=json.loads(path.read_text());r['case']['reported_causes']=['invented'];path.write_text(json.dumps(r))
    with pytest.raises(ValueError):s.cases(d['document_id'])


def test_markdown_preserves_exact_heading_levels_and_literal_slashes(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.md';p.write_text('# A / B\n\n### C\n\ntext')
    c=s.chunks(s.import_file(p,sid)['document_id'])[0]
    assert c['metadata']['headings']==[{'level':1,'title':'A / B'},{'level':3,'title':'C'}]
    assert c['metadata']['heading_path']==['A / B','C']


def test_null_link_href_does_not_fail_html_import(tmp_path):
    s,sid=store(tmp_path);p=tmp_path/'a.html';p.write_text('<p><a href>text</a></p>')
    d=s.import_file(p,sid)
    assert d['ingestion_status']=='complete'


def test_rflymad_license_cannot_be_relabelled_permissive(tmp_path):
    from aircraft_agent.fault_knowledge import FaultKnowledgeStore
    s=FaultKnowledgeStore(tmp_path)
    with pytest.raises(ValueError):s.register_source(dict(source_id='rflymad',source_type='experimental_dataset',license='CC0'))
