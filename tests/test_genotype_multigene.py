"""Multi-gene genotype handling (audit finding PGX-01).

A dict genotype carrying two genes used to have every allele merged under the
first gene, so the diplotype became a 4-allele list that matched no function
pair and collapsed to 'unknown' -> zero pharmacogenomic penalty. Supplying MORE
genotype data removed risk, which is the wrong direction for a safety model.
"""
import pytest

from src.personalization import PatientRiskAdjustment, classify_genotype, PGX_DELTA


def test_single_gene_dict_matches_string_form():
    assert classify_genotype({"CYP2C9": "*2/*3"})[2] == classify_genotype("CYP2C9 *2/*3")[2]


def test_two_genes_do_not_cancel_each_other():
    """CYP2C9 *2/*3 alone is 'poor'; adding a second poor gene must stay 'poor'."""
    gene, _, bucket = classify_genotype({"CYP2C9": "*2/*3", "CYP2D6": "*4/*4"})
    assert bucket == "poor"
    assert gene in {"CYP2C9", "CYP2D6"}


def test_worst_gene_wins_regardless_of_dict_order():
    poor_first = classify_genotype({"CYP2D6": "*4/*4", "CYP2C9": "*1/*1"})
    poor_last = classify_genotype({"CYP2C9": "*1/*1", "CYP2D6": "*4/*4"})
    assert poor_first[2] == poor_last[2] == "poor"
    assert poor_first[0] == poor_last[0] == "CYP2D6"


def test_normal_gene_alone_is_not_penalised():
    assert classify_genotype({"CYP2C9": "*1/*1"})[2] == "normal"


def test_list_alleles_are_accepted_per_gene():
    assert classify_genotype({"CYP2C9": ["*2", "*3"]})[2] == "poor"


def test_multi_gene_profile_keeps_the_pgx_delta():
    adjuster = PatientRiskAdjustment()
    single = adjuster.adjust(0.5, {"cyp_genotype": {"CYP2C9": "*2/*3"}})
    both = adjuster.adjust(0.5, {"cyp_genotype": {"CYP2C9": "*2/*3", "CYP2D6": "*4/*4"}})
    assert single["delta_pgx"] == PGX_DELTA["poor"]
    assert both["delta_pgx"] == single["delta_pgx"]
    assert both["risk_score"] >= single["risk_score"]


def test_unknown_gene_does_not_mask_a_known_poor_gene():
    gene, _, bucket = classify_genotype({"NOTAGENE": "*9/*9", "CYP2C9": "*2/*3"})
    assert bucket == "poor"
    assert gene == "CYP2C9"


@pytest.mark.parametrize("genotype", [None, "", {}, []])
def test_empty_genotypes_stay_unknown(genotype):
    assert classify_genotype(genotype)[2] == "unknown"
