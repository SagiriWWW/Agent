import pytest
from aircraft_agent.agent import flight_series
from aircraft_agent.interface.chat_page import validate_attachment


def test_missing_local_mat_inventory_is_unavailable_not_an_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(flight_series, "PROJECT_ROOT", tmp_path)
    entries, _ = flight_series.inventory()
    assert entries == {}
    with pytest.raises(ValueError):
        validate_attachment("unapproved.mat", b"unknown")
