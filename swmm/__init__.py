"""FloodSense SWMM ground-truth tooling (network synthesis, storms, solver runner).

NOTE: the third-party packages swmm-toolkit / swmm-api / pyswmm live in the
`swmm` *namespace* package (swmm.toolkit, swmm.api). This local package has the
same name, so we extend __path__ to keep those importable alongside our modules.
"""
import pkgutil as _pkgutil

__path__ = _pkgutil.extend_path(__path__, __name__)  # type: ignore[name-defined]
