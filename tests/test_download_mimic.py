"""MIMIC-IV downloader helpers, tested on synthetic rows only (no real MIMIC data)."""
import gzip
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from download_mimic import labevents_filter_cmd, select_itemids  # noqa: E402


def test_select_itemids_matches_label_and_fluid():
    rows = [
        {"itemid": "50912", "label": "Creatinine", "fluid": "Blood"},
        {"itemid": "51082", "label": "Creatinine", "fluid": "Urine"},
        {"itemid": "50861", "label": "Alanine Aminotransferase (ALT)", "fluid": "Blood"},
        {"itemid": "50878", "label": "Asparate Aminotransferase (AST)", "fluid": "Blood"},
        {"itemid": "50885", "label": "Bilirubin, Total", "fluid": "Blood"},
        {"itemid": "50931", "label": "Glucose", "fluid": "Blood"},
    ]
    assert select_itemids(rows) == [50861, 50878, 50885, 50912]


def test_labevents_filter_keeps_header_and_target_items(tmp_path):
    src = tmp_path / "labevents.csv.gz"
    with gzip.open(src, "wt") as f:
        f.write("labevent_id,subject_id,hadm_id,specimen_id,itemid,value,comments\n")
        f.write('1,10,100,7,50912,1.1,"ok, normal"\n')
        f.write("2,10,100,7,50931,95,\n")
        f.write("3,11,,8,50861,40,\n")
        f.write("4,11,,8,509120,9,\n")
    out = tmp_path / "out.csv.gz"
    cmd = labevents_filter_cmd(f"cat {src}", [50861, 50912], str(out))
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
    with gzip.open(out, "rt") as f:
        ids = [line.split(",")[0] for line in f]
    assert ids == ["labevent_id", "1", "3"]
