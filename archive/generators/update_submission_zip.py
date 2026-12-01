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


ZIP_DEST = "/Users/kennyvws/Downloads/PharmaGNN_Laporan_Progres_IF542.zip"
STAGE_DIR = "/Users/kennyvws/Downloads/PharmaGNN_Paket_Pengumpulan_IF542"

os.makedirs(STAGE_DIR, exist_ok=True)
pdf_parts_dir = os.path.join(STAGE_DIR, "bagian_terpisah_pdf")
os.makedirs(pdf_parts_dir, exist_ok=True)

# Copy new table pdfs
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/Tabel_Dataset_DDI_PharmaGNN.pdf", os.path.join(STAGE_DIR, "Tabel_Dataset_DDI_PharmaGNN.pdf"))
shutil.copy2("/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf", os.path.join(STAGE_DIR, "PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf"))

# Re-create zip
if os.path.exists(ZIP_DEST):
    os.remove(ZIP_DEST)

with zipfile.ZipFile(ZIP_DEST, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(STAGE_DIR):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, os.path.dirname(STAGE_DIR))
            zipf.write(full_path, rel_path)

_mirror(ZIP_DEST)
print(f"Zip updated successfully: {os.path.getsize(ZIP_DEST)} bytes")
