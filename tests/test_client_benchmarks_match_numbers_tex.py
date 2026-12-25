"""The reviewer client's figures must equal the manuscript's own macros.

api/mock_mobile_client.html is the page a JMIR reviewer opens, and its
Benchmarks dialog restates the manuscript's headline numbers as plain text: the
five-seed cold-start table, the ONNX export sizes, the p95 latency, the
scaffold-split AUROC and the parameter count. Nothing linked those strings to
paper/jmir/numbers.tex, so a seed rerun that moved a macro left the page
quoting a figure the manuscript no longer claims, which is exactly the drift a
reviewer reads as a fabricated number.

paper/jmir/numbers.tex is the single source of truth. When a macro moves, edit
the dialog in api/mock_mobile_client.html to match, then regenerate the hosted
copy with `.venv/bin/python tools/build_web_demo.py --copy-html-only`
(tests/test_hosted_demo_parity.py keeps web/public/index.html byte-identical to
the client, so the hosted page is covered by this guard through that one).
"""
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT = REPO_ROOT / "api" / "mock_mobile_client.html"
NUMBERS = REPO_ROOT / "paper" / "jmir" / "numbers.tex"

MACRO = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\s*$", re.MULTILINE)
BENCH_ROW = re.compile(
    r"<tr[^>]*>\s*<td>([^<]+)</td>\s*"
    r'<td class="num-col">(\d+)</td>\s*'
    r'<td class="num-col">([\d.]+) \u00b1 ([\d.]+)</td>\s*</tr>'
)
FACT_CARD = re.compile(r"<dt>([^<]+)</dt>\s*<dd>([^<]+)</dd>")
FOUR_DECIMALS = re.compile(r"\d+\.\d{4,}")

# Model as the dialog names it -> the macros that must supply its two figures.
COLD_START_ROWS = {
    "PharmaGNN (ours)": ("skGnnColdMean", "skGnnColdSd"),
    "SSI-DDI": ("skSsiColdMean", "skSsiColdSd"),
    "GMPNN-CS": ("skGmpnnColdMean", "skGmpnnColdSd"),
    "ECFP4 + XGBoost": ("skXgbColdMean", "skXgbColdSd"),
}


def _macros():
    """Every \\newcommand in numbers.tex, by name."""
    return {m.group(1): m.group(2) for m in MACRO.finditer(NUMBERS.read_text(encoding="utf-8"))}


def _dialog():
    """The provenance dialog's markup, where every quoted figure lives."""
    doc = CLIENT.read_text(encoding="utf-8")
    start = doc.index('<dialog id="provenanceDialog"')
    return doc[start:doc.index("</dialog>", start)]


def test_cold_start_table_matches_numbers_tex():
    rows = {m.group(1): m.group(2, 3, 4) for m in BENCH_ROW.finditer(_dialog())}
    assert set(rows) == set(COLD_START_ROWS), (
        "The dialog's benchmark table no longer lists exactly the four models this guard "
        f"knows: {sorted(rows)}"
    )
    macros = _macros()
    for model, (mean_macro, sd_macro) in COLD_START_ROWS.items():
        seeds, mean, sd = rows[model]
        assert seeds == "5", f"{model} is advertised over {seeds} seeds, not 5"
        assert mean == macros[mean_macro], (
            f"{model} cold-start mean is {mean} on the page and {macros[mean_macro]} "
            f"in numbers.tex (\\{mean_macro})"
        )
        assert sd == macros[sd_macro], (
            f"{model} cold-start SD is {sd} on the page and {macros[sd_macro]} "
            f"in numbers.tex (\\{sd_macro})"
        )


def test_fact_cards_match_numbers_tex():
    dialog = _dialog()
    grid_start = dialog.index('<dl class="fact-grid">')
    grid = dialog[grid_start:dialog.index("</dl>", grid_start)]
    cards = {m.group(1): m.group(2) for m in FACT_CARD.finditer(grid)}
    macros = _macros()
    expected = {
        "Architecture": "PharmaGNN \u00b7 " + macros["paramCount"].replace("{,}", ",") + " params",
        "ONNX export": macros["onnxSizeKiB"] + " KiB FP32 \u00b7 " + macros["intEightSizeKiB"] + " KiB INT8",
        "Inference p95": macros["latPFiveMs"] + " ms \u00b7 n = 300",
        # ssGnnScaf* supersedes skGnnScaf* for every PharmaGNN-vs-baseline scaffold
        # claim (numbers.tex), because all four models share one test set there.
        "Scaffold-split AUROC": macros["ssGnnScafMean"] + " structure-keyed",
    }
    for label, value in expected.items():
        assert cards.get(label) == value, (
            f'The "{label}" card reads {cards.get(label)!r}; numbers.tex makes it {value!r}'
        )


def test_dialog_quotes_no_four_decimal_figure_the_macros_lack():
    """A number the reviewer can read off the page must exist in numbers.tex.

    The two tests above pin the places this guard knows about. This one catches
    a figure added to the dialog later, in a section nobody wired up here, that
    no macro backs.
    """
    values = set(_macros().values())
    quoted = sorted(set(FOUR_DECIMALS.findall(_dialog())))
    unknown = [figure for figure in quoted if figure not in values]
    assert quoted, "The dialog quotes no held-out figures at all, which means this guard stopped reading it"
    assert not unknown, (
        "The Benchmarks dialog quotes figures that no numbers.tex macro carries: " + ", ".join(unknown)
    )


def test_secondary_cold_start_macros_match_their_artifact():
    """The dialog's "read the top 3 rows as a tie" claim rests on these two
    unadjusted Welch tests, which numbers.tex copies out of the artifact."""
    import json
    import pytest

    def _fmt_jmir_p(value: float) -> str:
        """Mirrors _fmt_jmir_p in paper/jmir/build_jmir_docx.py."""
        if value < 0.001:
            return "<.001"
        if value < 0.01:
            return f"={value:.3f}".replace("0.", ".")
        return f"={value:.2f}".replace("0.", ".")

    artifact = REPO_ROOT / "runs_kaggle" / "multiplicity_correction.json"
    if not artifact.exists():
        pytest.skip("multiplicity_correction.json not built")
    secondary = json.loads(artifact.read_text(encoding="utf-8"))["secondary_tests"]
    macros = _macros()
    for key, prefix in (
        ("cold_start_pharmagnn_vs_ssi_ddi", "secColdSsi"),
        ("cold_start_pharmagnn_vs_gmpnn_cs", "secColdGmpnn"),
    ):
        test = secondary[key]
        assert macros[prefix + "AbsDiff"] == f"{abs(test['diff']):.4f}", prefix
        assert macros[prefix + "T"] == f"{test['t']:.3f}", prefix
        assert macros[prefix + "Df"] == f"{test['df']:.2f}", prefix
        assert macros[prefix + "PText"] == _fmt_jmir_p(test["p_raw"]), prefix
        # The dialog prints t, df and P as plain text, which FOUR_DECIMALS cannot see.
        quoted = CLIENT.read_text(encoding="utf-8")
        assert f"<i>t</i><sub>{macros[prefix + 'Df']}</sub> = {macros[prefix + 'T']}" in quoted, (
            f"the dialog no longer prints {prefix} as t({macros[prefix + 'Df']}) = {macros[prefix + 'T']}"
        )
        assert f"<i>P</i> = {macros[prefix + 'PText'].lstrip('=')}" in quoted, (
            f"the dialog no longer prints {prefix} as P {macros[prefix + 'PText']}"
        )
