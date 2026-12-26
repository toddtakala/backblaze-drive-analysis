"""Manufacturer datasheet reliability ratings, for comparing datasheet AFR with field AFR.

Each entry: MTBF/MTTF in hours as rated, whether the AFR was stated by the vendor or derived here from
the MTBF (AFR = 1 - exp(-8760 / MTBF), 24x7 power-on), and the source document. Ratings are family-level
and assume the vendor's stated conditions (24x7 operation, typically up to 550 TB/yr workload and a
40 C device temperature for the stated figure). Checked December 2026.

ST8000DM002 (a desktop drive rated for 55 TB/yr) is deliberately absent: no Seagate document stating its
MTBF was found, only a third-party figure.
"""
from __future__ import annotations

import math

SOURCES = {
    "toshiba_mg07": "https://toshiba-semicon-storage.com/content/dam/toshiba-ss-v2/master/en/storage/product/data-center-enterprise/eHDD-MG07ACA-Product-Manual_r2.pdf",
    "toshiba_mg08": "https://toshiba.semicon-storage.com/content/dam/toshiba-ss-v3/master/en/storage/product-archive/eHDD_MG08_Product-Overview_EOL.pdf",
    "toshiba_mg10": "https://www.toshiba-storage.com/wp/wp-content/uploads/2018/04/TOSHIBA-Datasheet-MG-Series_EN_2026-04.pdf",
    "toshiba_mg11": "https://toshiba.semicon-storage.com/ap-en/storage/product/data-center-enterprise/cloud-scale-capacity/articles/mg11-series.html",
    "seagate_x16": "https://www.seagate.com/files/www-content/datasheets/pdfs/exos-x16-DS2011-1-1904US-en_IN.pdf",
    "seagate_x14": "https://seagate.com/www-content/datasheets/pdfs/exos-x-14-channel-DS1974-5-1912GB-en_AS.pdf",
    "seagate_x24": "https://www.seagate.com/content/dam/seagate/en_em/content-fragments/products/datasheets/exos-x24/exos-x24-DS2080-2307US-en_EM.pdf",
    "seagate_7e8": "https://www.seagate.com/www-content/datasheets/pdfs/exos-7-e8-data-sheet-DS1957-1-1709GB-en_AS.pdf",
    "wd_hc570": "https://www.westerndigital.com/products/internal-drives/data-center-drives/ultrastar-dc-hc570-hdd",
    "wd_hc550": "https://www.primeline-solutions.com/datasheet/180020/wd-16-0-tb-ultrastar-dc-hc550-festplatte-0f38357.pdf",
    "wd_hc530": "https://www.farnell.com/datasheets/2673994.pdf",
    "wd_hc590": "https://www.westerndigital.com/products/internal-drives/data-center-drives/ultrastar-dc-hc590-hdd",
    "wd_hc520": "https://www.westerndigital.com/en-ap/products/internal-drives/data-center-drives/ultrastar-dc-hc520-hdd",
    # warranty terms
    "seagate_oem": "https://www.seagate.com/gb/en/support/warranty-and-replacements/oem-warranty/",
    "seagate_channel": "https://www.seagate.com/support/warranty-and-replacements/channel-limited-warranty/",
    "seagate_x16_blog": "https://blog.seagate.com/?p=110859",
    "seagate_desktop": "https://seagate.com/content/dam/seagate/en/content-fragments/products/datasheets/barracuda-3-5/3-5-barracudaDS2131-2-US2411-en_US.pdf",
    "toshiba_mg_2026": "https://www.toshiba-storage.com/wp/wp-content/uploads/2018/04/TOSHIBA-Datasheet-07-2026-MGSeries-accessible-EN.pdf",
    "wd_hc520_de": "https://www.westerndigital.com/de-de/products/internal-drives/data-center-drives/ultrastar-dc-hc520-hdd",
    "bb_cost_per_gb": "https://www.backblaze.com/blog/hard-drive-cost-per-gigabyte/",
}

# model -> (family, MTBF hours, AFR stated by vendor in %, or None if derived here, source key)
DATASHEET = {
    "MG07ACA14TA": ("Toshiba MG07ACA", 2.5e6, 0.35, "toshiba_mg07"),
    "MG07ACA14TEY": ("Toshiba MG07ACA", 2.5e6, 0.35, "toshiba_mg07"),
    "MG08ACA16TA": ("Toshiba MG08", 2.5e6, 0.35, "toshiba_mg08"),
    "MG08ACA16TE": ("Toshiba MG08", 2.5e6, 0.35, "toshiba_mg08"),
    "MG08ACA16TEY": ("Toshiba MG08", 2.5e6, 0.35, "toshiba_mg08"),
    "MG10ACA20TE": ("Toshiba MG10", 2.5e6, None, "toshiba_mg10"),
    "MG11ACA24TE": ("Toshiba MG11", 2.5e6, 0.35, "toshiba_mg11"),
    "ST16000NM001G": ("Seagate Exos X16", 2.5e6, None, "seagate_x16"),
    "ST14000NM001G": ("Seagate Exos X16", 2.5e6, None, "seagate_x16"),
    "ST12000NM001G": ("Seagate Exos X16", 2.5e6, None, "seagate_x16"),
    "ST12000NM0008": ("Seagate Exos X14", 2.5e6, 0.35, "seagate_x14"),
    "ST24000NM002H": ("Seagate Exos X24", 2.5e6, 0.35, "seagate_x24"),
    "ST8000NM0055": ("Seagate Exos 7E8", 2.0e6, 0.44, "seagate_7e8"),
    "WUH722222ALE6L4": ("WD Ultrastar DC HC570", 2.5e6, 0.35, "wd_hc570"),
    "WUH721816ALE6L4": ("WD Ultrastar DC HC550", 2.5e6, 0.35, "wd_hc550"),
    "WUH721816ALE6L0": ("WD Ultrastar DC HC550", 2.5e6, 0.35, "wd_hc550"),
    "WUH721414ALE6L4": ("WD Ultrastar DC HC530", 2.5e6, 0.35, "wd_hc530"),
    "WUH722626ALE6L4": ("WD Ultrastar DC HC590", 2.5e6, None, "wd_hc590"),
    "HUH721212ALE604": ("HGST Ultrastar He12 / DC HC520", 2.5e6, None, "wd_hc520"),
    "HUH721212ALN604": ("HGST Ultrastar He12 / DC HC520", 2.5e6, 0.35, "wd_hc520"),
    "HUH721212ALE600": ("HGST Ultrastar He12 / DC HC520", 2.5e6, None, "wd_hc520"),
}


def afr_from_mtbf(mtbf_h: float, hours_per_year: float = 8760.0) -> float:
    """AFR in % under a constant failure rate."""
    return 100 * -math.expm1(-hours_per_year / mtbf_h)


def datasheet_afr(model: str) -> float | None:
    if model not in DATASHEET:
        return None
    _, mtbf, stated, _ = DATASHEET[model]
    return stated if stated is not None else afr_from_mtbf(mtbf)


# Warranty terms. Enterprise families: 5-year limited warranty, conditioned on a 550 TB/yr workload
# (Seagate OEM/CSP statement: Nearline 5 y, from the date of shipment; Toshiba MG series; WD Ultrastar).
# ST8000DM002 is a desktop BarraCuda: 2-year warranty, 55 TB/yr workload rate limit.
ENTERPRISE_WARRANTY = (5.0, 550.0, ("seagate_oem", "toshiba_mg_2026", "wd_hc570", "wd_hc520_de",
                                    "seagate_x16_blog"))
WARRANTY_OVERRIDES = {"ST8000DM002": (2.0, 55.0, ("seagate_desktop",))}
NO_TROUBLE_FOUND_FEE_USD = 50.0   # Seagate OEM/CSP statement: returns that meet specifications
PRICE_PER_TB_USD = 14.0           # Backblaze, "Hard Drive Cost Per Gigabyte" ($0.014/GB, 16 TB drives)


def warranty_terms(model: str) -> tuple[float, float]:
    """(warranty years, workload rating TB/yr) for a drive model."""
    w, wl, _ = WARRANTY_OVERRIDES.get(model, ENTERPRISE_WARRANTY)
    return w, wl
