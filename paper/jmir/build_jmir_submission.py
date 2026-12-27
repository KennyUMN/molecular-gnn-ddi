"""Build the JMIR Bioinformatics and Biotechnology submission package.

Produces paper/jmir/submission_package/ with every file the JMIR online
submission form asks for: the manuscript (DOCX + PDF proof), each figure as a
separate upload, a cover letter, and SUBMISSION_FORM.md holding the metadata
to paste into the form plus the pre-submit checklist.

Usage: .venv/bin/python paper/jmir/build_jmir_submission.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document
from PIL import Image
from docx.shared import Pt

from build_jmir_docx import HERE, OUT_DOCX, build_manuscript
from build_supplementary_tables import build_supplementary_tables
from build_tripod_ai_checklist import build_tripod_ai_checklist
from word_count import JMIR_BODY_WORD_GUIDELINE, body_word_count

PKG_DIR = HERE / "submission_package"
APPENDIX_1_NAME = "Multimedia_Appendix_1_TRIPOD_AI_Checklist.docx"
APPENDIX_2_NAME = "Multimedia_Appendix_2_Supplementary_Tables.docx"
MAX_UPLOAD_DIM_PX = 1200
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
TITLE = (
    "Predicting Drug-Drug Interactions With Graph Neural Networks: Evaluation of "
    "Structural Generalization, Explainability Faithfulness, and Clinical Transfer"
)
REPO_URL = "https://github.com/KennyUMN/molecular-gnn-ddi"
DEMO_URL = "https://pharmagnn.vercel.app"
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
# Registered ORCID iDs by author name; names absent here keep the [ORCID] placeholder.
ORCIDS: Dict[str, str] = {
    "Kenny Valent Winalda Sembiring": "0009-0009-6355-9817",
    "Aisha Reissani Sopyan": "0009-0007-6551-0203",
    "Vaurolla Az Zahra": "0009-0007-6106-690X",
    "Amanda Aliyah": "0009-0004-6951-0700",
    "David Agustriawan": "0000-0003-1185-1145",
}

# Verified against each record on orcid.org. The corresponding author's address,
# phone, degrees and email are copied from his own corresponding-author block in
# JMIR Form Res 2026;10:e82587 (PMC13086062).
#
# The 4 student addresses are the ones the same 4 authors declared together on
# their UMN copyright filing (06. Data Pengusul). Personal addresses are used on
# purpose: @student.umn.ac.id accounts are deactivated at graduation, and these
# authors graduate while the manuscript is still in review, so an institutional
# student address would bounce exactly when the editor needs to reach them.
# The corresponding author's address is already public: it is copied from his own
# corresponding-author block in JMIR Form Res 2026;10:e82587 (PMC13086062), so it
# can stay in a file this repository publishes.
PUBLIC_EMAILS: Dict[str, str] = {
    'David Agustriawan': 'david.agustriawan@umn.ac.id',
}

# The 4 student addresses are the ones the same 4 authors declared together on
# their UMN copyright filing (06. Data Pengusul). Personal addresses are used on
# purpose: their university accounts are deactivated at graduation, and these
# authors graduate while the manuscript is still in review, so an institutional
# student address would bounce exactly when the editor needs to reach them.
#
# They consented to giving those addresses to JMIR, not to publishing them, so
# they live in this untracked file and never in a committed artifact. Anyone
# rebuilding the bundle without it gets the pointer below instead.
CONTACTS_FILE = HERE / "author_contacts.local.json"
CONTACTS_POINTER = "see paper/jmir/author_contacts.local.json"


def load_emails() -> Dict[str, str]:
    """Every author's address: the public one, plus the private ones when the
    local file is present."""
    merged = dict(PUBLIC_EMAILS)
    if CONTACTS_FILE.is_file():
        merged.update(json.loads(CONTACTS_FILE.read_text(encoding="utf-8")))
    return merged

COVER_LETTER_PARAGRAPHS = [
    "Dear Editor,",
    f'We are pleased to submit our manuscript, "{TITLE}," for consideration as an Original Paper in JMIR Bioinformatics and Biotechnology.',
    "Graph neural networks routinely report AUROC values above 0.96 on drug-drug interaction (DDI) benchmarks, yet these figures are rarely tested against dataset defects, unseen chemistry, or clinical endpoints. Our study evaluates a compact (118,021-parameter) GATv2 model that predicts interactions directly from SMILES strings and reports 4 findings that we believe are useful to the journal's readers:",
    "1. Stereo-insensitive verification of the widely used TDC DrugBank DDI benchmark uncovered structural twin drugs, self-pairs, duplicate pairs, and conflicting labels. Rebuilding a defect-free, degree-matched table lowered a degree-only shortcut from 0.885 to 0.671 AUROC and revealed a statistically significant GNN advantage over ECFP4+XGBoost on cold-start drugs and unseen Bemis-Murcko scaffolds, as well as over the SSI-DDI and GMPNN-CS GNN baselines on the same scaffold test set. We also report, in the same section, that the GNN-versus-GNN margin disappears once the scaffold fold is restricted to ring-bearing pairs, and that cluster bootstraps resampling whole chemical series or whole drugs widen every head-to-head interval to include 0.",
    "2. Atom attributions passed deletion-fidelity tests but failed to recover CYP450 structural alerts, showing that faithful explanations need not be pharmacologically meaningful.",
    "3. The ONNX export ran in about 1.1 ms (p95) end to end from raw SMILES on a single CPU thread, and dynamic INT8 quantization compressed it to 502.7 KiB with negligible AUROC drift.",
    "4. All 4 external clinical transfer gates (TwoSides, openFDA FAERS, and MIMIC-IV v3.1 warfarin INR) failed, and an EHR fusion audit identified 4 concrete methodological pitfalls (code circularity, cross-stage leakage, lab-ordering confounding, and symmetry violations) that can invalidate naive clinical DDI models.",
    "Because the study combines molecular machine learning, reproducible benchmarking, and clinical data transfer, we believe it fits the journal's scope at the intersection of bioinformatics and health informatics. All code, dataset rebuild scripts, and regression tests are openly available, and MIMIC-IV results are reported only in aggregate under the PhysioNet Data Use Agreement.",
    f"For reviewers who would rather see the model than read about it, a hosted demonstration is available at {DEMO_URL} with no login and nothing to install. It replays the stage 1 molecular scores for every ordered pair of a 20-drug catalog alongside the checksums of the checkpoint and ONNX export that produced them, and runs the MIMIC-IV patient-context fusion head and the regimen screen live on top of those replayed scores, so each number on the page can be traced back to a file in the repository. Scoring arbitrary SMILES strings and the full 1726-drug catalog require the local API in the repository.",
    "The article processing fee of US $1500 will be covered by Universitas Multimedia "
    "Nusantara, the authors' institution, should the manuscript be accepted, as stated "
    "in the Funding section. No APF waiver or discount is requested.",
    "The manuscript body stays within the journal's 10,000-word guideline and 5-table readability recommendation (5 main portrait tables at 10-point font and 4 figures). To preserve complete reporting transparency without lengthening the main text, we supply the completed item-by-item TRIPOD+AI reporting checklist (Collins et al., BMJ 2024) as Multimedia Appendix 1 and the peer-reviewed literature positioning matrix (Table S1) together with the verbatim 10-pattern CYP450 SMARTS panel (Table S2) as Multimedia Appendix 2.",
    "This manuscript is original, has not been published previously, and is not under consideration by any other journal. It has not been posted as a preprint. All authors have read and approved the final manuscript and agree with its submission to JMIR Bioinformatics and Biotechnology. The authors declare no conflicts of interest. If the editors consider the manuscript a better fit for another JMIR Publications journal, we agree to its transfer under the journal's cascading peer-review policy.",
    "Thank you for considering our work. We look forward to hearing from you.",
    "Sincerely,",
    f"David Agustriawan, PhD (corresponding author), on behalf of all authors\n{AFFILIATION}\nEmail: david.agustriawan@umn.ac.id",
]


def flatten_to_rgb(src: Path, dst: Path) -> None:
    """Copy a figure as RGB onto white and cap its long edge for JMIR uploads.

    JMIR standalone figure uploads reject transparent PNGs and enforce a hard
    1200 x 1200 px, 5 MB limit. High-resolution originals in paper/jmir/*.png
    stay untouched so figures embedded in the manuscript DOCX remain sharp.
    """
    with Image.open(src) as img:
        dpi = img.info.get("dpi", (300, 300))
        if img.mode == "RGB":
            rgb = img.copy()
        else:
            rgba = img.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.split()[3])
        width, height = rgb.size
        long_edge = max(width, height)
        if long_edge > MAX_UPLOAD_DIM_PX:
            scale = MAX_UPLOAD_DIM_PX / long_edge
            new_size = (
                min(MAX_UPLOAD_DIM_PX, max(1, round(width * scale))),
                min(MAX_UPLOAD_DIM_PX, max(1, round(height * scale))),
            )
            rgb = rgb.resize(new_size, Image.LANCZOS)
        rgb.save(dst, dpi=dpi, optimize=True)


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


def build_form_markdown(abstract: List[str], keywords: str, body_words: int,
                        body_sections: Dict[str, int]) -> str:
    author_rows = "\n".join(
        f"| {i} | {name} ({initials}) | {AFFILIATION} | "
        f"{PUBLIC_EMAILS.get(name, CONTACTS_POINTER)} | "
        f"{ORCIDS.get(name, '[ORCID]')} |"
        for i, (name, initials) in enumerate(AUTHORS, 1)
    )
    figure_rows = "\n".join(
        f"- {new} (from paper/jmir/{old}), RGB PNG capped at <={MAX_UPLOAD_DIM_PX} px long edge (<5 MB)"
        for old, new in FIGURES
    )
    abstract_block = "\n\n".join(abstract)
    body_rows = "\n".join(f"| {name} | {n} |" for name, n in body_sections.items())
    over = body_words - JMIR_BODY_WORD_GUIDELINE
    body_verdict = (
        f"**{over} words over the guideline.** Trim before submitting, or say in the "
        f"cover letter why the length is needed. Largest section: "
        f"{max(body_sections, key=body_sections.get)} "
        f"({max(body_sections.values())} words, "
        f"{max(body_sections.values()) / body_words:.1%} of the body)."
        if over > 0
        else "Within the guideline."
    )
    body_checklist = (
        f"\n- [ ] Body is {over} words over the {JMIR_BODY_WORD_GUIDELINE}-word guideline: "
        "trim it or justify the length in the cover letter"
        if over > 0
        else ""
    )
    return f"""# JMIR Bioinformatics and Biotechnology submission form

Generated by paper/jmir/build_jmir_submission.py. Paste each field into the JMIR form.

## Article
- **Journal:** JMIR Bioinformatics and Biotechnology
- **Article type:** Original Paper
- **Title:** {TITLE}
- **Keywords:** {keywords}

## Body length ({body_words} words; JMIR guideline {JMIR_BODY_WORD_GUIDELINE})

{body_verdict}

| Section | Words |
|---------|-------|
{body_rows}

## Abstract (structured, {sum(len(p.split()) for p in abstract)} words; limit 450)

{abstract_block}

## Authors (every ORCID iD and email is on record)

| # | Name | Affiliation | Email | ORCID |
|---|------|-------------|-------|-------|
{author_rows}

- **Corresponding author:** David Agustriawan
- **Submitting author:** Kenny Valent Winalda Sembiring

## Files to upload
- Manuscript: PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx (the PDF is a proof for checking only)
- Cover letter: Cover_Letter_JMIR_Bioinformatics_and_Biotechnology.docx
- Multimedia Appendix 1: {APPENDIX_1_NAME} (Caption: "TRIPOD+AI reporting checklist with manuscript section and page locators")
- Multimedia Appendix 2: {APPENDIX_2_NAME} (Caption: "Supplementary Tables S1-S2: literature positioning matrix and verbatim 10-pattern CYP450 SMARTS panel")
{figure_rows}

## Form answers prepared
- **Preprint:** none posted. Do not opt in to JMIR Preprints unless all authors agree.
- **Transfer to another JMIR journal:** accepted (stated in the cover letter; remove that sentence to opt out).
- **Conflicts of interest:** none declared.
- **Funding:** institutional resources of Universitas Multimedia Nusantara; no grant number.
- **Ethics:** secondary analysis of public data and de-identified MIMIC-IV v3.1 (Beth Israel Deaconess Medical Center IRB approved with waiver of informed consent) under the PhysioNet DUA; exempt from additional local IRB review under institutional policy and 45 CFR 46.102(e) (Methods, Ethical Considerations).
- **Generative AI:** Yes. During preparation of this manuscript and supporting codebase, the authors used Claude (Opus 5 via Claude Code 2.1, from Anthropic, 2026), Gemini (Gemini 4 via Google Antigravity 1.6, from Google, 2026), and ChatGPT (GPT-5, from OpenAI, 2026) strictly for English language polishing, document formatting, and code refactoring and unit-test scaffolding. No generative AI tool was used to fabricate experimental data, model training runs, statistical analyses, or scientific conclusions; all outputs were executed, audited, and verified by the authors, who take full responsibility for the content. Complete prompt and session records for manuscript editing and code refactoring are retained on file by the authors and will be provided to editors or peer reviewers upon request.
- **Data availability:** {REPO_URL} (code under MIT License; third-party data provenance in data/THIRD_PARTY_DATA.md)
- **Reviewer demonstration:** {DEMO_URL} (frozen 20-drug catalog with artifact checksums; no login, nothing to install)

## Fees
- No submission fee. The article processing fee of US $1500 is charged only on acceptance (https://bioinform.jmir.org/about-journal/article-processing-fees, checked 2026-12-20). Non-card payment adds a 7% surcharge.
- **Payer:** Universitas Multimedia Nusantara, stated in the cover letter and the manuscript's Funding section.
- **No JMIR-side agreement exists to draw on.** UMN is not on JMIR's institutional partner list (https://www.jmir.org/fees/institutional-partners, checked 2026-12-25), and no Indonesian institution or consortium is. Naming UMN as the affiliation does not route the invoice anywhere: JMIR will bill the corresponding author, and UMN has to pay or reimburse it through its own process. Confirm in writing before submitting that UMN will release the funds, because the cover letter and Funding section now both assert it.
- **Waiver:** not available, so nothing is lost by committing to pay. JMIR grants full waivers only where every author is in a low-income economy, and states it cannot waive for upper-middle-income economies; Indonesia is upper-middle-income in the World Bank FY2026 and FY2027 classifications.
- **If UMN funding falls through:** the only remaining route is a capped discount, and it bypasses the editors entirely. JMIR assesses APF support by staff through its application form (https://support.jmir.org/hc/en-us/articles/115001312147, checked 2026-12-25) and states that requests by email or other communication are not considered. File it at submission at the latest, never after.
- **Worth referring UMN:** JMIR takes membership referrals from librarians and administrators (https://landingpage.jmirpublications.com/membershipreferral). A flat-fee partnership waives the APF for every UMN author, not just this paper.

## Before pressing Submit
- [x] Dr. David Agustriawan approved the final version for submission, and that Kenny submits it (confirmed in person, 2026-12-27)
- [ ] Ask Dr. David for one line of that approval in writing (email or chat), so there is a dated record if JMIR queries authorship or the submitting author
- [ ] Every author has seen the final version and agrees
- [x] UMN will pay the US $1500 APF on acceptance; Dr. David confirmed this in person on 2026-12-27, and the cover letter and the Funding section both name UMN as the payer
- [ ] Obtain that commitment in writing from whoever holds the UMN budget, before acceptance rather than after; the cover letter states it unconditionally
- [ ] Each author confirms the email listed for them above is the one they want JMIR to use
- [ ] Confirm the manuscript is not under review at any other journal (older competing-venue drafts are archived in archive/legacy_papers/)
- [x] Git history purged of `data/crediblemeds_qtc.json`, the historical `crediblemeds_qtc` keys in `data/delta_calibration.json`, and `data/ChCh-Miner_durgbank-chem-chem.tsv.gz` (done 2026-12-27 with git-filter-repo across every branch and the `legacy/competing-journal-drafts-2026-12-20` tag, then force-pushed; `git log --all -- data/crediblemeds_qtc.json` and `git log --all -S crediblemeds_qtc -- data/delta_calibration.json` are both empty, and the rewritten tip tree is byte-identical to the tree it replaced). An unscoped `-S crediblemeds_qtc` search stays non-empty by design: code, `.gitignore` and regression tests name the key
- [ ] GitHub still serves the pre-rewrite commits through `refs/pull/1/head`, which closing pull request 1 does not remove; Support ticket #5216414 (filed 2026-12-27) asks GitHub to drop the pull request refs and garbage-collect. Confirm with `git ls-remote origin 'refs/pull/*'` BEFORE submitting
- [x] Repository tracking policy for `data/drugs_tdc.json` and `data/tdc_ddi_type_descriptions.json`: both stay tracked, outside the MIT grant, under the DrugBank Academic / Non-Commercial carve-out recorded in `data/THIRD_PARTY_DATA.md` and `LICENSE` (decided 2026-12-27; neither file carries interaction labels, and untracking them would leave a cited repository that does not run)
- [x] Hosted reviewer demo (`{DEMO_URL}`) rebuilt and redeployed from the final commit (verified 2026-12-27: `/api/capabilities` reports the deployed commit and the UI advertises the same test count as this suite, both checked by `make check-live`). Re-run `make check-live` after any further commit, because the guard pins the served commit to HEAD
- [x] Generative AI statement confirms the exact model versions (Claude, Gemini, and ChatGPT) actually used by all authors (confirmed for the whole team, 2026-12-27)
- [x] Generative AI prompt and session records are retained with no archiving step, so the statement's promise under JMIR policy 13387268671771 to supply them on request is already met (decided 2026-12-27). Claude Code transcript cleanup is disabled (`cleanupPeriodDays: 99999`) and the Antigravity session logs sit beside them on the corresponding author's machine; keep `~/.claude/projects/` out of any disk cleanup{body_checklist}
- [ ] After submitting, forward the JMIR confirmation email (with the manuscript number) to Dr. David
"""


def main() -> None:
    PKG_DIR.mkdir(exist_ok=True)
    build_manuscript()
    manuscript = PKG_DIR / OUT_DOCX.name
    shutil.copy2(OUT_DOCX, manuscript)
    pdf_path = docx_to_pdf(OUT_DOCX, HERE)
    shutil.copy2(pdf_path, PKG_DIR / (OUT_DOCX.stem + ".pdf"))
    for old, new in FIGURES:
        flatten_to_rgb(HERE / old, PKG_DIR / new)
    build_cover_letter(PKG_DIR / "Cover_Letter_JMIR_Bioinformatics_and_Biotechnology.docx")
    build_tripod_ai_checklist(PKG_DIR / APPENDIX_1_NAME, docx_path=OUT_DOCX, pdf_path=pdf_path)
    build_supplementary_tables(PKG_DIR / APPENDIX_2_NAME)
    abstract, keywords = read_abstract_and_keywords(OUT_DOCX)
    body_words, body_sections = body_word_count(manuscript)
    (PKG_DIR / "SUBMISSION_FORM.md").write_text(
        build_form_markdown(abstract, keywords, body_words, body_sections), encoding="utf-8"
    )
    print(f"Wrote submission package to {PKG_DIR}")
    if body_words > JMIR_BODY_WORD_GUIDELINE:
        print(
            f"WARNING: body is {body_words} words, "
            f"{body_words - JMIR_BODY_WORD_GUIDELINE} over the JMIR guideline "
            f"of {JMIR_BODY_WORD_GUIDELINE}"
        )


if __name__ == "__main__":
    main()
