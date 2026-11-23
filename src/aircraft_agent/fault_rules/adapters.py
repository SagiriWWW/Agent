"""Explicit per-controller catalogs. Defaults are never effective parameters."""
import copy


class ParameterAdapter:
    controller=None
    def __init__(self):self._parameters={}
    def register(self,firmware_version,name,*,unit,default_value,evidence,vehicle_family='multirotor'):
        if not firmware_version or not name or not evidence:raise ValueError('parameter identity/evidence required')
        key=(self.controller,vehicle_family,firmware_version,name)
        value=dict(controller=self.controller,vehicle_family=vehicle_family,firmware_version=firmware_version,name=name,unit=unit,default_value=default_value,evidence=evidence)
        if key in self._parameters and self._parameters[key]!=value:raise ValueError('parameter revision conflict')
        self._parameters[key]=copy.deepcopy(value)
    def get(self,firmware_version,name,*,vehicle_family='multirotor'):
        return copy.deepcopy(self._parameters.get((self.controller,vehicle_family,firmware_version,name)))


class PX4Adapter(ParameterAdapter):controller='PX4'
class ArduPilotAdapter(ParameterAdapter):controller='ArduPilot'
