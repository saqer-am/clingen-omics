"""clingen-omics: leakage-proof clinical genomics and single-cell evaluation."""

from clingen_omics.splits import (
    DonorStratifiedGroupSplitter,
    GeneFamilyStratifiedSplitter,
    LeakageError,
    assert_zero_donor_leakage,
    assert_zero_gene_and_family_leakage,
    quantify_donor_batch_confounding,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LeakageError",
    "GeneFamilyStratifiedSplitter",
    "DonorStratifiedGroupSplitter",
    "assert_zero_gene_and_family_leakage",
    "assert_zero_donor_leakage",
    "quantify_donor_batch_confounding",
]
