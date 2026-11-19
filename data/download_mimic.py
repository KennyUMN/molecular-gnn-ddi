"""Download the MIMIC-IV v3.1 tables that PharmaGNN Stage 2 calibration needs.

MIMIC-IV is credentialed PhysioNet data. Its responsible-use rules forbid sending
rows to online LLM services, so this script prints only sizes, checksums and
row counts. Never preview rows from these files in an AI-assisted session.

Setup (once, in your own terminal, never in chat). Needs GNU wget, since
PhysioNet answers non-wget clients with 403. <USER> is the PhysioNet username,
not the email:
    brew install wget
    printf 'machine physionet.org login <USER> password <PASS>\n' > ~/.netrc
    chmod 600 ~/.netrc

Usage:
    python data/download_mimic.py probe      # check access + sizes vs free disk
    python data/download_mimic.py download   # fetch tables + filtered labevents
    python data/download_mimic.py inr        # INR + potassium subset of labevents

Files land in $MIMIC_DIR (default ~/data/mimiciv/3.1), outside the repo.
"""
import csv
import gzip
import hashlib
import os
import shutil
import subprocess
import sys

BASE_URL = "https://physionet.org/files/mimiciv/3.1/"
MIMIC_DIR = os.path.expanduser(os.environ.get("MIMIC_DIR", "~/data/mimiciv/3.1"))

FULL_TABLES = [
    "hosp/patients.csv.gz",
    "hosp/admissions.csv.gz",
    "hosp/prescriptions.csv.gz",
    "hosp/diagnoses_icd.csv.gz",
    "hosp/d_icd_diagnoses.csv.gz",
    "hosp/d_labitems.csv.gz",
]
LABEVENTS = "hosp/labevents.csv.gz"
LABEVENTS_OUT = "hosp/labevents_filtered.csv.gz"
LABEVENTS_ITEMID_COL = 5  # 1-based; columns before it are numeric ids, never quoted

# (label, fluid) pairs in d_labitems: renal (eGFR) and hepatic markers.
LAB_TARGETS = {
    ("creatinine", "blood"),
    ("alanine aminotransferase (alt)", "blood"),
    ("asparate aminotransferase (ast)", "blood"),  # sic: MIMIC spelling
    ("bilirubin, total", "blood"),
}
# Anticoagulation / electrolyte markers for the warfarin-INR check (validate_mimic_inr.py).
INR_OUT = "hosp/labevents_inr.csv.gz"
INR_TARGETS = {("inr(pt)", "blood"), ("potassium", "blood")}
DISK_MARGIN_BYTES = 1 * 1024**3


def _check_netrc():
    import netrc

    try:
        entry = netrc.netrc().authenticators("physionet.org")
    except (FileNotFoundError, netrc.NetrcParseError) as e:
        sys.exit(f"~/.netrc missing or invalid ({e.__class__.__name__}); see module docstring.")
    if not entry:
        sys.exit("~/.netrc has no 'machine physionet.org' entry; see module docstring.")
    if "@" in entry[0]:
        sys.exit("~/.netrc login looks like an email; PhysioNet needs your username.")


def remote_size(rel):
    """Content-Length via wget --spider (PhysioNet blocks non-wget clients with 403)."""
    r = subprocess.run(["wget", "--spider", "-S", BASE_URL + rel], capture_output=True, text=True)
    if r.returncode == 6:
        sys.exit("HTTP 401: PhysioNet rejected the ~/.netrc username/password.")
    if r.returncode != 0:
        sys.exit(f"wget failed on {rel} (exit {r.returncode}); check DUA for MIMIC-IV 3.1.")
    sizes = [int(ln.split(":")[1]) for ln in r.stderr.splitlines() if ln.strip().lower().startswith("content-length:")]
    return sizes[-1] if sizes else 0


def select_itemids(rows, targets=LAB_TARGETS):
    """itemids whose (label, fluid) matches targets. rows: d_labitems dicts."""
    return sorted(
        int(r["itemid"])
        for r in rows
        if (r["label"].strip().lower(), r["fluid"].strip().lower()) in targets
    )


def labevents_filter_cmd(fetch_cmd, itemids, out_tmp):
    """Shell pipeline: stream labevents (fetch_cmd writes gz to stdout), keep
    header + target itemids, recompress."""
    ids = ",".join(str(i) for i in itemids)
    awk = (
        f"BEGIN{{n=split(\"{ids}\",a,\",\");for(i=1;i<=n;i++)k[a[i]]=1}} "
        f"NR==1 || (${LABEVENTS_ITEMID_COL} in k)"
    )
    return (
        f"{fetch_cmd} | gzip -dc | awk -F, '{awk}' | gzip > '{out_tmp}'"
    )


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_sums():
    r = subprocess.run(["wget", "-qO-", BASE_URL + "SHA256SUMS.txt"], capture_output=True, text=True)
    if r.returncode != 0:
        return {}
    lines = r.stdout.splitlines()
    return {name: digest for digest, name in (ln.split(maxsplit=1) for ln in lines if ln.strip())}


def _count_rows(path):
    with gzip.open(path, "rt") as f:
        return sum(1 for _ in f) - 1


def probe():
    _check_netrc()
    sizes = {rel: remote_size(rel) for rel in FULL_TABLES + [LABEVENTS]}
    for rel, n in sizes.items():
        print(f"{rel:32s} {n / 1024**2:9.1f} MB")
    need = sum(sizes[r] for r in FULL_TABLES)
    free = shutil.disk_usage(os.path.expanduser("~")).free
    print(f"full tables need {need / 1024**3:.2f} GB; free {free / 1024**3:.2f} GB")
    print("labevents is streamed and filtered, only the subset is stored.")
    return sizes


def download():
    sizes = probe()
    need = sum(sizes[r] for r in FULL_TABLES) + DISK_MARGIN_BYTES
    if shutil.disk_usage(os.path.expanduser("~")).free < need:
        sys.exit("Not enough free disk for the full tables plus 1 GB margin.")
    sums = _expected_sums()

    for rel in FULL_TABLES:
        dest = os.path.join(MIMIC_DIR, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not (os.path.exists(dest) and os.path.getsize(dest) == sizes[rel]):
            subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", dest, BASE_URL + rel], check=True)
        if rel in sums and _sha256(dest) != sums[rel]:
            sys.exit(f"checksum mismatch: {rel}; delete it and rerun.")
        print(f"ok {rel} rows={_count_rows(dest)}")

    stream_labs(LAB_TARGETS, LABEVENTS_OUT)


def stream_labs(targets, out_rel):
    """Stream labevents once, keeping only the itemids matching targets."""
    out = os.path.join(MIMIC_DIR, out_rel)
    if os.path.exists(out):
        print(f"ok {out_rel} (exists) rows={_count_rows(out)}")
        return
    with gzip.open(os.path.join(MIMIC_DIR, "hosp/d_labitems.csv.gz"), "rt") as f:
        itemids = select_itemids(csv.DictReader(f), targets)
    if len(itemids) < len(targets):
        sys.exit(f"expected >= {len(targets)} lab itemids, found {len(itemids)}; check target labels.")
    print(f"streaming labevents for itemids {itemids} (no resume; rerun restarts it)")
    tmp = out + ".part"
    cmd = labevents_filter_cmd(f"wget -qO- '{BASE_URL + LABEVENTS}'", itemids, tmp)
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
    os.replace(tmp, out)
    print(f"ok {out_rel} rows={_count_rows(out)}")


def inr():
    _check_netrc()
    stream_labs(INR_TARGETS, INR_OUT)


if __name__ == "__main__":
    commands = {"probe": probe, "download": download, "inr": inr}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
