"""Raw-order counts, independent of physical validity and sampling success."""
from collections import Counter
import numpy as np


def _leaves(a):
    yield a
    if a.dtype.names:
        for name in a.dtype.names:yield from _leaves(a[name])
    elif a.dtype.hasobject:
        for child in a.flat:
            if isinstance(child,np.ndarray):yield from _leaves(child)


def time_quality(t):
    finite=np.isfinite(t);values=t[finite]
    valid_pair=finite[:-1]&finite[1:]
    if t.dtype.kind in 'iu' and len(values) and (values.max()>2**53 or values.min() < -2**53):
        dt=np.fromiter((int(t[i+1])-int(t[i]) for i in np.flatnonzero(valid_pair)),dtype=np.float64)
    else:dt=np.diff(t.astype(np.float64))[valid_pair]
    positive=dt[dt>0];med=float(np.median(positive)) if positive.size else None
    return dict(raw_record_count=len(t),finite_timestamp_count=int(finite.sum()),
        duplicate_count=int(len(values)-np.unique(values).size),backward_count=int(((t[1:]<t[:-1])&valid_pair).sum()),
        adjacent_duplicate_count=int(((t[1:]==t[:-1])&valid_pair).sum()),adjacent_finite_pairs=int(valid_pair.sum()),
        interval_mean=float(dt.mean()) if dt.size else None,interval_median=float(np.median(dt)) if dt.size else None,
        interval_p95=float(np.percentile(dt,95)) if dt.size else None,interval_max=float(dt.max()) if dt.size else None,
        gap_threshold=5*med if med is not None else None,long_gap_count=int((dt>5*med).sum()) if med is not None else None,
        raw_min=values.min().item() if len(values) else None,raw_max=values.max().item() if len(values) else None,
        expected_missing_records=None,physical_validity='UNKNOWN',sensor_sampling_success='UNKNOWN',
        interval_basis='raw adjacent finite pairs, including zero/negative; no bridging nonfinite rows; raw time unit',
        gap_basis='exploratory >5 times median positive interval; not a missing-sample count')


def variable_quality(variable,*,timestamp_index=None):
    if variable.row_slice is not None:raise ValueError('partial slice cannot report whole-variable quality')
    d=variable.descriptor;a=variable.value
    report=dict(variable_id=d.variable_id,variable_name=d.variable_name,directory_index=d.directory_index,
        shape=d.shape,dtype=d.dtype,parse_status=d.status,physical_validity='UNKNOWN',invalid_sentinels='UNKNOWN',
        nan_count=0,inf_count=0,finite_count=0,empty_array_count=0,time=None)
    if a is None:
        report.update(nan_count=None,inf_count=None,finite_count=None,empty_array_count=None,failure_reason=d.failure_reason)
        return report
    for leaf in _leaves(a):
        report['empty_array_count']+=int(leaf.size==0)
        if leaf.dtype.kind in 'biufc':
            report['nan_count']+=int(np.isnan(leaf).sum());report['inf_count']+=int(np.isinf(leaf).sum());report['finite_count']+=int(np.isfinite(leaf).sum())
    if timestamp_index is not None:
        if a.ndim!=2 or a.dtype.kind not in 'biuf' or type(timestamp_index) is not int or not 0<=timestamp_index<a.shape[1]:raise ValueError('invalid timestamp field')
        report['time']=time_quality(a[:,timestamp_index])
    return report


def file_quality(parser):
    ds=parser.list_variables(parser.file_id);counts=Counter(d.variable_name for d in ds)
    return dict(original_sha256=parser.file_id,file_size=parser.path.stat().st_size,file_format='MATLAB Level-5',
        variable_total=len(ds),duplicate_name_count=sum(n>1 for n in counts.values()),
        duplicate_excess_entries=sum(n-1 for n in counts.values()),parse_failure_count=sum(d.status!='PARSEABLE' for d in ds),
        numeric_matrix_count=sum(d.storage_type=='numeric' and len(d.shape)==2 for d in ds))
