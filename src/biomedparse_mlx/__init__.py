"""BioMedParse v2; importing the package does not initialize MLX or download assets."""

from biomedparse_mlx.medmlx import load_model, run

__version__ = "0.4.1"

__all__ = ["load_model", "run"]
