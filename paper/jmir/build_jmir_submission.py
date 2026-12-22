"""Build the JMIR Bioinformatics and Biotechnology submission package.

Produces paper/jmir/submission_package/ with every file the JMIR online
submission form asks for: the manuscript (DOCX + PDF proof), each figure as a
separate upload, a cover letter, and SUBMISSION_FORM.md holding the metadata
to paste into the form plus the pre-submit checklist.

Usage: .venv/bin/python paper/jmir/build_jmir_submission.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

from docx import Document
from PIL import Image
from docx.shared import Pt

from build_jmir_docx import HERE, OUT_DOCX, build_manuscript

PKG_DIR = HERE / "submission_package"
TITLE = (
    "Predicting Drug-Drug Interactions With Graph Neural Networks: Evaluation of "
    "Structural Generalization, Explainability Faithfulness, and Clinical Transfer"
)
REPO_URL = "https://github.com/KennyUMN/molecular-gnn-ddi"
FIGURES: List[Tuple[str, str]] = [
    ("fig1_dataset_shortcut_and_splits.png", "Figure1.png"),
    ("fig2_head_to_head_and_complementarity.png", "Figure2.png"),
    ("fig3_xai_dissociation_and_edge.png", "Figure3.png"),
    ("fig4_external_gates_and_mimic_audit.png", "Figure4.png"),
]
AUTHORS: List[Tuple[str, str]] = [
    ("Amanda Aliyah", "AA"),
    ("Aisha Reissani Sopyan", "ARS"),
    ("Kenny Valent Winalda Sembiring", "KVWS"),
    ("Vaurolla Az Zahra", "VAZ"),
    ("David Agustriawan", "DA (corresponding author)"),
]
AFFILIATION = "Department of Informatics, Universitas Multimedia Nusantara, Tangerang, Indonesia"

COVER_LETTER_PARAGRAPHS = [
    "Dear Editor,",
    f'We are pleased to submit our manuscript, "{TITLE}," for consideration as an Original Paper in JMIR Bioinformatics and Biotechnology.',
    "Graph neural networks routinely report AUROC values above 0.96 on drug-drug interaction (DDI) benchmarks, yet these figures are rarely tested against dataset defects, unseen chemistry, or clinical endpoints. Our study evaluates a compact (118,021-parameter) GATv2 model that predicts interactions directly from SMILES strings and reports 4 findings that we believe are useful to the journal's readers:",
    "1. Stereo-insensitive verification of the widely used TDC DrugBank DDI benchmark uncovered structural twin drugs, self-pairs, duplicate pairs, and conflicting labels. Rebuilding a defect-free, degree-matched table lowered a degree-only shortcut from 0.885 to 0.671 AUROC and revealed a statistically significant GNN advantage over ECFP4+XGBoost on cold-start drugs and unseen Bemis-Murcko scaffolds, as well as over the SSI-DDI and GMPNN-CS GNN baselines on the same scaffold test set. We also report, in the same section, that the GNN-versus-GNN margin disappears once the scaffold fold is restricted to ring-bearing pairs, and that cluster bootstraps resampling whole chemical series or whole drugs widen every head-to-head interval to include 0.",
    "2. Atom attributions passed deletion-fidelity tests but failed to recover CYP450 structural alerts, showing that faithful explanations need not be pharmacologically meaningful.",
    "3. The ONNX export ran in about 1.1 ms (p95) end to end from raw SMILES on a single CPU thread, and dynamic INT8 quantization compressed it to 502.7 KiB with negligible AUROC drift.",
    "4. All 4 external clinical transfer gates (TwoSides, openFDA FAERS, and MIMIC-IV v3.1 warfarin INR) failed, and an EHR fusion audit identified 4 concrete methodological pitfalls (code circularity, cross-stage leakage, lab-ordering confounding, and symmetry violations) that can invalidate naive clinical DDI models.",
    "Because the study combines molecular machine learning, reproducible benchmarking, and clinical data transfer, we believe it fits the journal's scope at the intersection of bioinformatics and health informatics. All code, dataset rebuild scripts, and regression tests are openly available, and MIMIC-IV results are reported only in aggregate under the PhysioNet Data Use Agreement.",
    "[APF STATEMENT - CONFIRM BEFORE SUBMISSION: state here whether the authors agree to pay the article processing fee on acceptance or are requesting a waiver.]",
    "This manuscript is original, has not been published previously, and is not under consideration by any other journal. It has not been posted as a preprint. All authors have read and approved the final manuscript and agree with its submission to JMIR Bioinformatics and Biotechnology. The authors declare no conflicts of interest. If the editors consider the manuscript a better fit for another JMIR Publications journal, we agree to its transfer under the journal's cascading peer-review policy.",
    "Thank you for considering our work. We look forward to hearing from you.",
    "Sincerely,",
    f"David Agustriawan (corresponding author), on behalf of all authors\n{AFFILIATION}\nEmail: [CORRESPONDING AUTHOR EMAIL]",
]


def flatten_to_rgb(src: Path, dst: Path) -> None:
    """Copy a figure with its alpha channel flattened onto white.

    JMIR figure uploads reject transparent PNGs.
    """
    with Image.open(src) as img:
        if img.mode == "RGB":
            shutil.copy2(src, dst)
            return
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[3])
        canvas.save(dst, dpi=img.info.get("dpi", (300, 300)))


def build_cover_letter(path: Path) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(11)
    for text in COVER_LETTER_PARAGRAPHS:
        para = doc.add_paragraph(text)
        para.paragraph_format.space_after = Pt(8)
    doc.save(path)


def read_abstract_and_keywords(docx_path: Path) -> Tuple[List[str], str]:
    paragraphs = [p.text for p in Document(docx_path).paragraphs]
    start = paragraphs.index("Abstract") + 1
    abstract: List[str] = []
    for text in paragraphs[start:]:
        if text.startswith("Keywords"):
            return abstract, text.split(":", 1)[1].strip()
        if text.strip():
            abstract.append(text)
    raise ValueError("Keywords paragraph not found after the abstract")


def docx_to_pdf(docx_path: Path, out_dir: Path) -> Path:
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(docx_path)],
        check=True,
        capture_output=True,
    )
    return out_dir / (docx_path.stem + ".pdf")


def build_form_markdown(abstract: List[str], keywords: str) -> str:
    author_rows = "\n".join(
        f"| {i} | {name} ({initials}) | {AFFILIATION} | [email] | [ORCID] |"
        for i, (name, initials) in enumerate(AUTHORS, 1)
    )
    figure_rows = "\n".join(f"- {new} (from paper/jmir/{old}), 300 dpi PNG" for old, new in FIGURES)
    abstract_block = "\n\n".join(abstract)
    return f"""# JMIR Bioinformatics and Biotechnology submission form

Generated by paper/jmir/build_jmir_submission.py. Paste each field into the JMIR form.

## Article
- **Journal:** JMIR Bioinformatics and Biotechnology
- **Article type:** Original Paper
- **Title:** {TITLE}
- **Keywords:** {keywords}

## Abstract (structured, {sum(len(p.split()) for p in abstract)} words; limit 450)

{abstract_block}

## Authors (fill in [email] and [ORCID]; ORCID is required for all authors before publication)

| # | Name | Affiliation | Email | ORCID |
|---|------|-------------|-------|-------|
{author_rows}

- **Corresponding author:** David Agustriawan
- **Submitting author:** Kenny Valent Winalda Sembiring

## Files to upload
- Manuscript: PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx (the PDF is a proof for checking only)
- Cover letter: Cover_Letter_JMIR_Bioinformatics_and_Biotechnology.docx
{figure_rows}

## Form answers prepared
- **Preprint:** none posted. Do not opt in to JMIR Preprints unless all authors agree.
- **Transfer to another JMIR journal:** accepted (stated in the cover letter; remove that sentence to opt out).
- **Conflicts of interest:** none declared.
- **Funding:** institutional resources of Universitas Multimedia Nusantara; no grant number.
- **Ethics:** secondary analysis of public data and de-identified MIMIC-IV v3.1 under the PhysioNet DUA; no IRB approval required (Methods, Ethical Considerations).
- **Data availability:** {REPO_URL}

## Fees
- No submission fee. The article processing fee of US $1500 is charged only on acceptance (https://bioinform.jmir.org/about-journal/article-processing-fees, checked 2026-12-20). Non-card payment adds a 7% surcharge.

## Before pressing Submit
- [ ] Written approval from Dr. David Agustriawan that the final version may be submitted, and that Kenny submits it
- [ ] Every author has seen the final version and agrees
- [ ] Who pays the APF is settled
- [ ] Emails and ORCID iDs filled in above
- [ ] Corresponding-author email filled in the cover letter
- [ ] Title page placeholders replaced in the manuscript DOCX: [DEGREES], [STREET ADDRESS], [POSTAL CODE], [PHONE, INTERNATIONAL FORMAT], [CORRESPONDING AUTHOR EMAIL]
- [ ] APF statement placeholder replaced in the cover letter with the pay-or-waiver sentence
- [ ] Confirm the manuscript is not under review at any other journal (CSBJ, Scientific Reports, IEEE drafts exist in paper/)
- [ ] Generative AI statement names the tools actually used
- [ ] After submitting, forward the JMIR confirmation email (with the manuscript number) to Dr. David
"""


def main() -> None:
    PKG_DIR.mkdir(exist_ok=True)
    build_manuscript()
    manuscript = PKG_DIR / OUT_DOCX.name
    shutil.copy2(OUT_DOCX, manuscript)
    shutil.copy2(docx_to_pdf(OUT_DOCX, HERE), PKG_DIR / (OUT_DOCX.stem + ".pdf"))
    for old, new in FIGURES:
        flatten_to_rgb(HERE / old, PKG_DIR / new)
    build_cover_letter(PKG_DIR / "Cover_Letter_JMIR_Bioinformatics_and_Biotechnology.docx")
    abstract, keywords = read_abstract_and_keywords(OUT_DOCX)
    (PKG_DIR / "SUBMISSION_FORM.md").write_text(build_form_markdown(abstract, keywords), encoding="utf-8")
    print(f"Wrote submission package to {PKG_DIR}")


if __name__ == "__main__":
    main()
