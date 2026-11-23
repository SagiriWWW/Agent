"""Independent, source-bound UAV-FD Level-5 reader; no production import hook."""
from .parser import MATParser, Limits, LimitError
from .schema import FieldDescriptor,TimeConfig,StreamDescriptor,TimeSeriesRecord
from .bridge import UAVFDHistoryBridge
from .approvals import MATApprovalRegistry,MATFieldApproval
from .derived import DerivedStore
from .evidence import EvidenceBuilder,MATReference

__all__ = ['MATParser','Limits','LimitError','FieldDescriptor','TimeConfig','StreamDescriptor','TimeSeriesRecord',
           'UAVFDHistoryBridge','MATApprovalRegistry','MATFieldApproval','DerivedStore','EvidenceBuilder','MATReference']
