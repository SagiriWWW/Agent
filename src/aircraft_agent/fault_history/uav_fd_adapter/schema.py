"""Lossless raw-row views. Time interpretation is explicit, never unit approval."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class FieldDescriptor:
    field_name: str
    field_index: int
    dtype: str
    unit: str = 'UNKNOWN'
    unit_evidence: tuple[str,...] = ()
    approval_status: str = 'UNKNOWN'
    validity_status: str = 'UNKNOWN'
    scaling: float | None = None
    offset: float | None = None


@dataclass(frozen=True)
class TimeConfig:
    unit: str
    target_unit: str
    evidence: tuple[str,...]
    variable_id: str | None = None
    field_index: int | None = None
    label_directory_index: int | None = None

    def __post_init__(self):
        if (self.unit,self.target_unit) not in (('us','s'),('us','us')) or not self.evidence or not all(x.strip() for x in self.evidence):
            raise ValueError('explicit supported time units and evidence required')

    @property
    def scale(self):return 1e-6 if self.target_unit=='s' else 1.

    @property
    def formula(self):return 'timestamp_raw / 1000000.0' if self.target_unit=='s' else 'timestamp_raw (identity)'


@dataclass(frozen=True)
class StreamDescriptor:
    stream_id: str
    variable_id: str
    variable_name: str
    directory_index: int
    topic: str | None
    instance: int | None
    source_shape: tuple[int,...]
    source_dtype: str
    timestamp_field: int | None
    timestamp_unit: str
    row_count: int
    fields: tuple[FieldDescriptor,...]
    time_config: TimeConfig | None


@dataclass(frozen=True)
class Row:
    timestamp_raw: object
    timestamp_normalized: float | None
    source_row: int
    raw_values: tuple
    quality_flags: tuple[str,...]


@dataclass(frozen=True)
class TimeSeriesRecord:
    stream: StreamDescriptor
    rows: tuple[Row,...]


def make_record(variable,fields,*,timestamp_index=None,time_config=None,topic=None,instance=None,start=0,stop=None,source_rows=None):
    if variable.row_slice is not None:raise ValueError('partial slice requires original full-row context; use bridge query')
    a=variable.value;d=variable.descriptor
    if a is None or a.ndim!=2 or a.dtype.kind not in 'biuf':raise ValueError('real numeric matrix required for stream')
    fields=tuple(fields)
    if len(fields)!=a.shape[1] or [f.field_index for f in fields]!=list(range(a.shape[1])) or any(not f.field_name or f.dtype!=str(a.dtype) for f in fields):
        raise ValueError('exact indexed field schema required')
    if any(f.unit!='UNKNOWN' or f.approval_status!='UNKNOWN' or f.validity_status!='UNKNOWN' or f.scaling is not None or f.offset is not None or f.unit_evidence for f in fields):
        raise ValueError('raw stream fields cannot self-approve; use bound approval registry')
    if timestamp_index is not None and (type(timestamp_index) is not int or not 0<=timestamp_index<a.shape[1]):raise ValueError('missing timestamp field')
    if time_config is not None and timestamp_index is None:raise ValueError('time config requires timestamp field')
    if time_config is not None and (fields[timestamp_index].field_name!='TimeUS'
        or time_config.variable_id is not None and time_config.variable_id!=d.variable_id
        or time_config.field_index is not None and time_config.field_index!=timestamp_index):raise ValueError('TimeUS identity/config binding mismatch')
    if instance is not None and (type(instance) is not int or instance<0):raise ValueError('invalid instance')
    if type(start) is not int or start<0 or stop is not None and (type(stop) is not int or stop<start):raise ValueError('invalid row range')
    stream=StreamDescriptor(d.variable_id,d.variable_id,d.variable_name,d.directory_index,topic,instance,d.shape,str(a.dtype),
        timestamp_index,time_config.unit if time_config else 'UNKNOWN',len(a),fields,time_config)
    selected=None if source_rows is None else set(source_rows)
    if selected is not None and any(type(i) is not int or not 0<=i<len(a) for i in selected):raise ValueError('invalid source row selection')
    rows=[];seen=set();previous=None
    # Scan prior timestamps too, so paging does not hide duplicate/backward flags.
    for i in range(min(stop if stop is not None else len(a),len(a))):
        timestamp=a[i,timestamp_index].item() if timestamp_index is not None else None
        flags=['UNKNOWN_PHYSICAL_VALIDITY'];normalized=None
        if timestamp is None:flags.append('MISSING_TIMESTAMP_FIELD')
        elif not math.isfinite(timestamp):flags.append('NONFINITE_TIMESTAMP')
        else:
            if timestamp in seen:flags.append('DUPLICATE_TIMESTAMP')
            if previous is not None and timestamp<previous:flags.append('BACKWARD_TIMESTAMP')
            seen.add(timestamp)
            if timestamp<0:flags.append('NEGATIVE_TIMESTAMP')
            if abs(timestamp)>2**53:flags.append('UNSAFE_TIME_PRECISION')
            elif time_config is not None:normalized=timestamp/1_000_000. if time_config.target_unit=='s' else float(timestamp)
        previous=timestamp if timestamp is not None and math.isfinite(timestamp) else None
        if i>=start and (selected is None or i in selected):
            if np.isnan(a[i]).any():flags.append('NAN_VALUE')
            if np.isinf(a[i]).any():flags.append('INF_VALUE')
            rows.append(Row(timestamp,normalized,i,tuple(x.item() for x in a[i]),tuple(flags)))
    return TimeSeriesRecord(stream,tuple(rows))
