"""tuskanny: kANNolo, Seismic and TACHIOM in one package.

    from tuskanny import kannolo, seismic, tachiom

Each module is the library's own Python API, and the three share the same conventions (``build``,
``search``, ``save``, ``load``). A Seismic or TACHIOM index can be the first stage of a kANNolo
index, with ``kannolo.compose``. See the README for examples.
"""

import sys as _sys

from . import _tuskanny

# Each library's Python layer imports its native part relatively (`from ._seismic import ...`):
# map those names to this package's native submodules before importing the layers.
for _lib in ("kannolo", "seismic", "tachiom"):
    _sys.modules[f"{__name__}.{_lib}._{_lib}"] = getattr(_tuskanny, f"_{_lib}")
del _lib

from . import kannolo, seismic, tachiom  # noqa: E402


def _native_first_stage(index):
    return _tuskanny._first_stage(index.native)


# Seismic and TACHIOM indexes are first stages of kannolo.compose: the indexes of the unified API,
# and the library classes they wrap, for code written against those classes.
kannolo.register_first_stage(seismic.Index, _native_first_stage)
kannolo.register_first_stage(tachiom.Index, _native_first_stage)
for _cls in (
    seismic.SeismicIndex,
    seismic.SeismicIndexLV,
    seismic.SeismicIndexRaw,
    seismic.SeismicIndexRawLV,
    seismic.SeismicIndexDotPacking8,
    tachiom.Tachiom,
):
    kannolo.register_first_stage(_cls, _tuskanny._first_stage)
del _cls

__all__ = ["kannolo", "seismic", "tachiom"]
