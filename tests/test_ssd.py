import pytest

from bbrel import ssd

SSDS = ["Seagate BarraCuda 120 SSD ZA250CM10003", "Seagate BarraCuda SSD ZA250CM10002", "CT250MX500SSD1",
        "DELLBOSS VD", "Seagate SSD", "WDS250G2B0A", "Seagate IronWolf ZA250NM10002", "MTFDDAV240TCB",
        "WD Blue SA510 2.5 250GB", "HP SSD S700 250GB", "Micron 5300 MTFDDAK480TDS", "Samsung SSD 850 EVO 1TB",
        "SAMSUNG MZ7L3480HCHQ", "SSDSCKKB240GZR", "Seagate FireCuda 120 SSD ZA500GM10001"]
HDDS = ["ST500LM012 HN", "TOSHIBA MQ01ABF050", "ST500LM030", "WD5000LPVX", "ST9250315AS", "WD30EFRX",
        "HDS722020ALA330", "ST31500541AS", "WD1600AAJS"]


@pytest.mark.parametrize("model", SSDS)
def test_ssd_models_are_recognised(model):
    assert ssd.is_ssd(model)


@pytest.mark.parametrize("model", HDDS)
def test_boot_hdds_are_not_ssds(model):
    assert not ssd.is_ssd(model)


def test_columns_keep_history_names_for_prep():
    cols = ssd.columns()
    for name in ("date", "serial_number", "model", "capacity_bytes", "failure", "datacenter", "power_on_hours",
                 "temperature_c", "reallocated_sectors", "pending_sectors"):
        assert name in cols
    assert cols["smart_231_normalized"] == ("smart_231_normalized", "DOUBLE")
