import os as _os

# A PostGIS (or other GIS) install often sets PROJ_LIB machine-wide to an older proj.db, which makes rasterio /
# GDAL fail on every EPSG code ("DATABASE.LAYOUT.VERSION.MINOR = 2 whereas a number >= 5 is expected").
# Unless the user chose a database with PROJ_DATA, use the one bundled with rasterio's GDAL (pyproj keeps its own).
if "PROJ_LIB" in _os.environ and "PROJ_DATA" not in _os.environ:
    import importlib.util as _u
    _spec = _u.find_spec("rasterio")
    _d = _os.path.join(_os.path.dirname(_spec.origin), "proj_data") if _spec else ""
    if _os.path.isfile(_os.path.join(_d, "proj.db")):
        _os.environ["PROJ_DATA"] = _d

from .rules import Lot, RuleError, RuleSet  # noqa: E402

__all__ = ["Lot", "RuleError", "RuleSet"]
