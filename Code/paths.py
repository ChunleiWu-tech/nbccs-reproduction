"""Resolve the retained raw-data workspace and inputs included in this package."""

import os
from pathlib import Path


def raw_root():
    value = os.environ.get('NBCCS_RAW_ROOT')
    if not value:
        raise EnvironmentError('Set NBCCS_RAW_ROOT to the original raw-data workspace')
    path = Path(value).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f'Raw-data workspace not found: {path}; set NBCCS_RAW_ROOT')
    return path


def source_path(value, package_root, data_root=None):
    path = Path(value)
    if path.is_absolute():
        return path
    included = Path(package_root) / path
    if included.exists():
        return included
    return (data_root or raw_root()) / path


def boundary_path(kind, package_root, config):
    packaged = Path(package_root) / "Inputs" / "Map_boundaries" / f"{kind}.shp"
    if packaged.is_file():
        return packaged
    return source_path(config["figure_mapping_sources"][kind], package_root)
