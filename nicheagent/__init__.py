"""NicheAgent: constrained language-guided refinement for zero-shot spatial annotation."""
from .config import Config
from .nichecards import NicheCard, NicheCardLibrary, build_library
from .pipeline import annotate

__version__ = "1.0.0"
__all__ = ["Config", "NicheCard", "NicheCardLibrary", "build_library", "annotate"]
