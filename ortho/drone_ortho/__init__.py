"""Geotagged drone photos in, one georeferenced GeoTIFF per camera out."""
__version__ = "0.1.0"


class Refused(Exception):
    """The photo set cannot give a trustworthy mosaic. The message says why."""
