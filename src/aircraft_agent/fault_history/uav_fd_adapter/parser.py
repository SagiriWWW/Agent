"""Bounded Level-5 framing and occurrence-based read-only SciPy decoding.

No MATLAB execution. No name-based whole-file dictionary. A compressed element
is bounded and structurally checked before any SciPy array allocation.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import math
import stat
import struct
import zlib

import numpy as np


class LimitError(ValueError):
    pass


@dataclass(frozen=True)
class Limits:
    max_file_bytes: int = 128 * 1024**2
    max_variables: int = 1024
    max_elements: int = 8_000_000
    max_variable_bytes: int = 64 * 1024**2
    max_depth: int = 12

    def __post_init__(self):
        if any(type(v) is not int or v<=0 for v in vars(self).values()):
            raise ValueError('limits must be positive integers')


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class VariableDescriptor:
    variable_id: str
    variable_name: str
    directory_index: int
    dtype: str
    shape: tuple[int,...]
    storage_type: str
    content_hash: str
    source_file_sha256: str
    status: str = 'PARSEABLE'
    failure_reason: str | None = None


@dataclass(frozen=True)
class LoadedVariable:
    descriptor: VariableDescriptor
    value: np.ndarray | None
    row_slice: tuple[int,int] | None = None


_CLASSES={1:'cell',2:'struct',3:'object',4:'char',5:'sparse',6:'float64',7:'float32',8:'int8',9:'uint8',10:'int16',11:'uint16',12:'int32',13:'uint32',14:'int64',15:'uint64',16:'function',17:'opaque'}


class MATParser:
    def __init__(self,path,expected_sha256,*,limits=None):
        self.path=Path(path)
        self.limits=limits or Limits()
        self.file_id=expected_sha256
        self._verify()
        with self.path.open('rb') as f:
            self._header=f.read(128)
        if len(self._header)!=128 or not self._header.startswith(b'MATLAB 5.0 MAT-file') or self._header[126:] not in (b'IM',b'MI'):
            raise ValueError('only MATLAB Level-5 is supported')
        self._endian='<' if self._header[126:]==b'IM' else '>'
        if struct.unpack(self._endian+'H',self._header[124:126])[0]!=0x100:
            raise ValueError('unsupported Level-5 header version')
        self._entries=[];self._locations=[]
        self._scan()
        self._verify()

    def _verify(self):
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError('regular source file required')
        info=self.path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o222:
            raise ValueError('source must be read-only')
        if info.st_size>self.limits.max_file_bytes:
            raise LimitError('file byte budget exceeded')
        if file_hash(self.path)!=self.file_id:
            raise ValueError('source hash mismatch')

    def verify(self):
        self._verify()
        return self.file_id

    def _tag(self,data,pos):
        if pos+8>len(data):
            raise ValueError('truncated MAT tag')
        first,size=struct.unpack_from(self._endian+'II',data,pos)
        if first>>16:
            kind,count=first & 0xffff,first>>16
            if count>4:raise ValueError('invalid small MAT element')
            return kind,memoryview(data)[pos+4:pos+4+count],pos+8
        end=pos+8+size
        if end>len(data):raise ValueError('truncated MAT element')
        padded=end+(-size % 8)
        if padded>len(data):raise ValueError('truncated MAT padding')
        return first,memoryview(data)[pos+8:end],padded

    def _matrix(self,payload,depth=0,budget=None):
        if budget is None:budget=[0]
        if depth>self.limits.max_depth:raise LimitError('nested depth budget exceeded')
        _,flags,pos=self._tag(payload,0)
        if len(flags)<8:raise ValueError('invalid array flags')
        flag=struct.unpack_from(self._endian+'I',flags)[0];kind=flag&0xff
        _,dimensions,pos=self._tag(payload,pos)
        if len(dimensions)%4 or len(dimensions)>128:raise ValueError('invalid dimensions')
        shape=struct.unpack(self._endian+'i'*(len(dimensions)//4),dimensions)
        if not shape or any(x<0 for x in shape):raise ValueError('invalid dimensions')
        count=math.prod(shape)
        if count>self.limits.max_elements:raise LimitError('array element budget exceeded')
        # loadmat(mat_dtype=False) preserves logical storage as uint8 and
        # returns complex numeric arrays without discarding their imaginary part.
        dtype=_CLASSES.get(kind,'unknown')
        if flag&0x800 and kind in (6,7):dtype='complex128' if kind==6 else 'complex64'
        size=np.dtype(dtype).itemsize if dtype not in ('cell','struct','object','char','sparse','function','opaque','unknown') else 8
        # Conservative decoded-tree accounting includes ndarray/container and
        # per-field/name metadata, not just each leaf's data buffer.
        budget[0]+=count*size+512
        if budget[0]>self.limits.max_variable_bytes:
            raise LimitError('aggregate decoded variable memory budget exceeded')
        if count*size>self.limits.max_variable_bytes:
            raise LimitError('single variable memory budget exceeded')
        _,name,pos=self._tag(payload,pos)
        budget[0]+=len(name)
        name=bytes(name).decode('latin1')
        supported=kind in (1,2,4,6,7,8,9,10,11,12,13,14,15) and bool(name or depth)
        # Validate every nested MAT matrix before SciPy constructs cells/structs.
        while pos<len(payload):
            tag,child,pos=self._tag(payload,pos)
            if tag==14:
                nested=self._matrix(child,depth+1,budget)
                supported=supported and nested[-1]
            elif kind==2:
                budget[0]+=len(child)*8
            if budget[0]>self.limits.max_variable_bytes:raise LimitError('aggregate decoded variable memory budget exceeded')
        storage=_CLASSES.get(kind,'unknown') if kind<6 or kind>15 else 'numeric'
        return name,tuple(shape),dtype,storage,supported

    def _payload(self,raw,kind):
        if kind==15:
            decoder=zlib.decompressobj()
            inflated=decoder.decompress(raw[8:],self.limits.max_variable_bytes+1)
            if len(inflated)>self.limits.max_variable_bytes or decoder.unconsumed_tail:
                raise LimitError('decompression memory budget exceeded')
            if not decoder.eof or decoder.unused_data:
                raise ValueError('invalid compressed MAT element')
            tag,payload,end=self._tag(inflated,0)
            if tag!=14 or end!=len(inflated):raise ValueError('invalid compressed matrix framing')
            return payload
        tag,payload,end=self._tag(raw,0)
        if tag!=14 or end!=len(raw):raise ValueError('invalid matrix framing')
        return payload

    def _scan(self):
        total=self.path.stat().st_size
        with self.path.open('rb') as f:
            f.seek(128)
            while f.tell()<total:
                if len(self._entries)>=self.limits.max_variables:raise LimitError('variable count budget exceeded')
                start=f.tell();tag=f.read(8)
                if len(tag)!=8:raise ValueError('truncated top-level tag')
                kind,count=struct.unpack(self._endian+'II',tag)
                if kind not in (14,15) or not count:raise ValueError('unsupported top-level MAT element')
                length=8+count+(0 if kind==15 else -count%8)
                if start+length>total:raise ValueError('truncated MAT file')
                if length>self.limits.max_variable_bytes:raise LimitError('single variable storage budget exceeded')
                raw=tag+f.read(length-8)
                try:
                    name,shape,dtype,storage,supported=self._matrix(self._payload(raw,kind))
                except zlib.error as exc:
                    raise ValueError('corrupt compressed MAT element') from exc
                index=len(self._entries)
                self._entries.append(VariableDescriptor(f'{self.file_id}:{index}',name,index,dtype,shape,storage,
                    hashlib.sha256(raw).hexdigest(),self.file_id,'PARSEABLE' if supported else 'UNSUPPORTED',
                    None if supported else 'unsupported MATLAB object/function/sparse or unnamed workspace'))
                self._locations.append((start,length))

    def list_variables(self,file_id):
        if file_id!=self.file_id:raise ValueError('file identity mismatch')
        self._verify()
        return list(self._entries)

    def find_variables(self,file_id,variable_name):
        items=[v for v in self.list_variables(file_id) if v.variable_name==variable_name]
        return dict(status='AMBIGUOUS' if len(items)>1 else 'FOUND' if items else 'NOT_FOUND',variables=items)

    def get_variable(self,file_id,directory_index,*,start=None,stop=None):
        if file_id!=self.file_id:raise ValueError('file identity mismatch')
        self._verify()
        if type(directory_index) is not int or not 0<=directory_index<len(self._entries):raise ValueError('directory index out of range')
        d=self._entries[directory_index]
        if d.status!='PARSEABLE':return LoadedVariable(d,None)
        location,length=self._locations[directory_index]
        with self.path.open('rb') as f:
            f.seek(location);raw=f.read(length)
        if hashlib.sha256(raw).hexdigest()!=d.content_hash:raise ValueError('variable content hash mismatch')
        from scipy.io import loadmat
        values=loadmat(io.BytesIO(self._header+raw),squeeze_me=False,struct_as_record=True,
            chars_as_strings=d.storage_type!='char',verify_compressed_data_integrity=True)
        value=values[d.variable_name]
        if value.shape!=d.shape:raise ValueError('decoded shape mismatch')
        row_slice=None
        if start is not None or stop is not None:
            if any(x is not None and (type(x) is not int or x<0) for x in (start,stop)) or (start is not None and stop is not None and start>stop):raise ValueError('invalid row slice')
            actual=slice(start,stop).indices(len(value));row_slice=actual[:2]
            value=value[slice(start,stop)].copy()
        self._freeze(value)
        self._verify()
        return LoadedVariable(d,value,row_slice)

    @staticmethod
    def _freeze(value):
        if value.dtype.names:
            for name in value.dtype.names:
                MATParser._freeze(value[name])
        elif value.dtype.hasobject:
            for child in value.flat:
                if isinstance(child,np.ndarray):MATParser._freeze(child)
        value.flags.writeable=False
