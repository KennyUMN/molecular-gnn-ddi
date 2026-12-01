import os
import shutil
import zipfile

# Optional convenience mirror. Set PHARMAGNN_MIRROR_DIR to also copy the built
# artifacts somewhere outside the repo; a missing directory is not an error.
def _mirror(path, name=None):
    import os as _os
    import shutil as _shutil
    dest_dir = _os.environ.get("PHARMAGNN_MIRROR_DIR")
    if not dest_dir or not _os.path.isdir(dest_dir):
        return False
    _shutil.copy2(path, _os.path.join(dest_dir, name or _os.path.basename(path)))
    return True


STAGE_DIR = "/Users/kennyvws/Downloads/PharmaGNN_Paket_Pengumpulan_IF542"
ZIP_DEST = "/Users/kennyvws/Downloads/PharmaGNN_Laporan_Progres_IF542.zip"

os.makedirs(STAGE_DIR, exist_ok=True)
pdf_dir = os.path.join(STAGE_DIR, "bagian_terpisah_pdf")
md_dir = os.path.join(STAGE_DIR, "bagian_terpisah_markdown")
os.makedirs(pdf_dir, exist_ok=True)
os.makedirs(md_dir, exist_ok=True)

# Main core files
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_Presentasi_Progres_IF542.pptx", os.path.join(STAGE_DIR, "PharmaGNN_Presentasi_Progres_IF542.pptx"))
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_DDI_Master_Pipeline.ipynb", os.path.join(STAGE_DIR, "PharmaGNN_DDI_Master_Pipeline.ipynb"))
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.pdf", os.path.join(STAGE_DIR, "LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.pdf"))
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md", os.path.join(STAGE_DIR, "LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md"))
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/Tabel_Dataset_DDI_PharmaGNN.pdf", os.path.join(STAGE_DIR, "Tabel_Dataset_DDI_PharmaGNN.pdf"))
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf", os.path.join(STAGE_DIR, "PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf"))

# Parts
parts_src_dir = "/Users/kennyvws/projects/molecular-gnn-ddi/docs/progress_parts"
for fname in os.listdir(parts_src_dir):
    src_file = os.path.join(parts_src_dir, fname)
    if fname.endswith(".pdf"):
        shutil.copy2(src_file, os.path.join(pdf_dir, fname))
    elif fname.endswith(".md"):
        shutil.copy2(src_file, os.path.join(md_dir, fname))

if os.path.exists(ZIP_DEST):
    os.remove(ZIP_DEST)

with zipfile.ZipFile(ZIP_DEST, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(STAGE_DIR):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, os.path.dirname(STAGE_DIR))
            zipf.write(full_path, rel_path)

_mirror(ZIP_DEST)
print(f"Full zip package created: {os.path.getsize(ZIP_DEST)} bytes")
