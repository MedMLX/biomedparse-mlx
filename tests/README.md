Image tests read `chest_xray.jpg`, `hcc_063_ct.nii.gz`, `hcc_063_liver.nii.gz`,
and `hcc_063_tumor.nii.gz` from `MEDMLX_TEST_DATA` (or individual overrides
`MEDMLX_TEST_XRAY`, `MEDMLX_TEST_CT`, `MEDMLX_TEST_LIVER`, `MEDMLX_TEST_TUMOR`),
defaulting to `~/.cache/medmlx/test-data/` and skipping when absent. The images
remain outside Git. Mask tests check that the source grids align.

The upstream oracle tests use the pinned BiomedParse checkout and CLIP tokenizer.
Set `BIOMEDPARSE_UPSTREAM` to the checkout and `BIOMEDPARSE_TOKENIZER` to the
local tokenizer directory when they are not in the default locations.
