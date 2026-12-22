"""Immutable raw-array extractions; version/config/file/occurrence bound."""
import io
import json
import re
from aircraft_agent.common import file_locks as fcntl
import threading
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from aircraft_agent.knowledge.ingestion import digest,write_once

_WRITE_LOCK=threading.RLock()


def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


class DerivedStore:
    def __init__(self,root):self.root=Path(root)

    def write(self,parser,directory_index,*,processor_version,parameters=None):
        self.root.mkdir(parents=True,exist_ok=True)
        with _WRITE_LOCK,(self.root/'repository.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:return self._write(parser,directory_index,processor_version=processor_version,parameters=parameters)
            finally:fcntl.flock(lock,fcntl.LOCK_UN)

    def _write(self,parser,directory_index,*,processor_version,parameters=None):
        if not isinstance(processor_version,str) or not processor_version.strip():raise ValueError('processor version required')
        variable=parser.get_variable(parser.file_id,directory_index);a=variable.value;d=variable.descriptor
        if a is None or a.dtype.hasobject or a.dtype.names or a.dtype.kind not in 'biufc':raise ValueError('numeric extraction only')
        buffer=io.BytesIO();np.savez_compressed(buffer,values=a)
        raw=buffer.getvalue();array_sha=digest(raw)
        identity=dict(original_sha256=parser.file_id,variable_id=d.variable_id,directory_index=directory_index,
            variable_content_hash=d.content_hash,processor='uav_fd_raw_extract',processor_version=processor_version,
            parameters=parameters or {},operation='raw array extraction; no cleaning, time conversion or row changes',array_sha256=array_sha)
        revision=digest(encode(identity))
        manifest_path=self.root/'manifests'/(revision+'.json')
        if manifest_path.exists():return self.read(parser,revision)[1]
        body=dict(identity=identity,revision=revision,array_sha256=array_sha,source_shape=list(a.shape),source_dtype=str(a.dtype),
            source_row='zero-based original row; identity mapping',created_at=datetime.now(timezone.utc).isoformat())
        manifest=dict(**body,content_hash=digest(encode(body)))
        write_once(self.root/'arrays'/(array_sha+'.npz'),raw)
        write_once(manifest_path,encode(manifest))
        return self.read(parser,revision)[1]

    def read(self,parser,revision):
        if not isinstance(revision,str) or not re.fullmatch('[a-f0-9]{64}',revision):raise ValueError('invalid derived revision')
        parser.verify()
        m=json.loads((self.root/'manifests'/(revision+'.json')).read_text())
        body={k:v for k,v in m.items() if k!='content_hash'}
        if digest(encode(body))!=m['content_hash'] or digest(encode(m['identity']))!=revision or m['revision']!=revision:raise ValueError('derived manifest hash mismatch')
        identity=m['identity']
        d=parser.list_variables(parser.file_id)[identity['directory_index']]
        if identity['original_sha256']!=parser.file_id or identity['variable_id']!=d.variable_id or identity['variable_content_hash']!=d.content_hash or m['array_sha256']!=identity['array_sha256']:
            raise ValueError('derived source binding mismatch')
        array_sha=m['array_sha256']
        if not re.fullmatch('[a-f0-9]{64}',array_sha):raise ValueError('invalid array hash')
        raw=(self.root/'arrays'/(array_sha+'.npz')).read_bytes()
        if digest(raw)!=array_sha:raise ValueError('derived data hash mismatch')
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:a=f['values']
        if list(a.shape)!=m['source_shape'] or str(a.dtype)!=m['source_dtype']:raise ValueError('derived shape/dtype mismatch')
        a.flags.writeable=False
        return a,m
