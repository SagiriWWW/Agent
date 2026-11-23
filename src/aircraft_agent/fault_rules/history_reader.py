"""Read-only public HistoryStore bridge; no raw array access or unit guessing."""
class HistoryReader:
    def __init__(self,store):self.store=store
    def read(self,run_id,stream_id,fields,*,controller=None,firmware_version=None,start=None,end=None,max_rows=10000,metadata_filters=None):
        if len(fields)>32 or not fields or max_rows<1 or max_rows>100000:raise ValueError('read budget')
        # Public search returns identity evidence; never overwrite known logged identity.
        runs=self.store.search(filters=metadata_filters,limit=100)
        run=next((r for r in runs['results'] if r['run_id']==run_id),None)
        if run is None:raise ValueError('run not found within public search limit')
        stream=next((s for s in run['streams'] if s['stream_id']==stream_id),None)
        if stream is None:raise ValueError('unknown stream')
        logged=run['firmware'].get('sys_name');commit=run['firmware'].get('ver_sw')
        if logged and controller and logged!=controller:raise ValueError('controller conflicts with log')
        if commit and firmware_version and commit!=firmware_version:raise ValueError('firmware conflicts with log')
        offset=0;rows=[];first=None
        while True:
            page=self.store.query(run_id,stream_id,fields,start=start,end=end,offset=offset,limit=1000)
            signature=(page['total_rows'],page['evidence'],page['channels'],page['time_unit'])
            if first is None:first=signature
            elif signature!=first:raise ValueError('data changed between pages')
            if page['total_rows']>max_rows:raise ValueError('read row budget exceeded')
            rows.extend(page['rows']);offset+=len(page['rows'])
            if offset>=page['total_rows']:break
            if not page['rows']:raise ValueError('incomplete pagination')
        return dict(controller=logged or controller,firmware_version=commit or firmware_version,time_unit=page['time_unit'],max_rows=max_rows,observations=rows,units={f:page['channels'][f]['unit'] for f in fields},evidence={**page['evidence'],'topic':stream['topic'],'instance':stream['instance'],'license':page['license'],'metadata':run['metadata']})
