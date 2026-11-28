"""Export all valid source cells for Figure 2, retaining masked cells as blanks."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import rasterio
import xlsxwriter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"


def raster(item, raster_dir):
    path = raster_dir / item["GeoTIFF"]
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != item["SHA256"]:
        raise ValueError(f"Unexpected raster contents for {item['panel']}: {path.name}")
    with rasterio.open(path) as dataset:
        data = dataset.read(1, masked=True)
        grid = (dataset.shape, dataset.crs, dataset.transform)
    if data.shape != (int(item["grid_rows"]), int(item["grid_columns"])) or data.count() != int(item["valid_cells"]):
        raise ValueError(f"Unexpected shape or valid-cell count for {item['panel']}")
    return data, grid


def workbook(destination: Path) -> None:
    with (DATA / "Figure2_raster_metadata.csv").open(encoding="utf-8", newline="") as f:
        meta = list(csv.DictReader(f))
    if [row["panel"] for row in meta] != [f"Fig. 2{v}" for v in "acdefgh"]:
        raise ValueError("Expected the seven manuscript raster layers for panels 2a and 2c–h, in order.")
    with xlsxwriter.Workbook(destination, {
        "constant_memory": True, "strings_to_formulas": False, "strings_to_urls": False,
    }) as book:
        header = book.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#23485E"})
        numbers = book.add_format({"num_format": "0.000000"})

        def sheet(name, labels, widths):
            ws = book.add_worksheet(name)
            ws.freeze_panes(1, 0)
            for i, width in enumerate(widths):
                ws.set_column(i, i, width)
            ws.write_row(0, 0, labels, header)
            return ws

        index = sheet("Read me", ["Item", "Description"], [29, 115])
        descriptions = [
            ("Scope", "Source data for all nine panels of manuscript Figure 2."),
            ("Raster data", "Cell centers use the zero-based row and column plus 0.5 in the GDAL affine transform."),
            ("No data", "A blank raster entry or an omitted row-column pair denotes a masked cell. Zero is a valid stored value."),
            ("Map units", "t CO2 yr^-1 per grid cell. The 1 km projected energy-crop grid has a nominal cell area of 1 km²."),
            ("Panel a versus c–g", "Individual feedstock and total rasters are independently preserved as deposited; use panel a for the combined value."),
            ("Panels b and i", "Calculated shares use the reconciled provincial totals. Panel i ring labels show one decimal without a percent sign in the artwork."),
            ("Provincial data", "Provincial sheets provide the 31 province-level model summaries behind the manuscript regional analysis."),
            ("Source archive", "Versioned Zenodo record https://doi.org/10.5281/zenodo.18210514. The two grid sheets reproduce the deposited GeoTIFF cell values."),
        ]
        for i, row in enumerate(descriptions, 1):
            index.write_row(i, 0, row)

        def copy_csv(filename, label):
            with (DATA / f"{filename}.csv").open(encoding="utf-8-sig", newline="") as f:
                table = csv.reader(f)
                fields = next(table)
                ws = sheet(label, fields, [min(50, max(24, len(field)+2)) for field in fields])
                i = 0
                for i, row in enumerate(table, 1):
                    for j, value in enumerate(row):
                        if value:
                            try:
                                val = float(value)
                            except ValueError:
                                ws.write_string(i, j, value)
                            else:
                                ws.write_number(i, j, val)
                ws.autofilter(0, 0, i, len(fields) - 1)

        for basename, label in [
            ("Figure2b_plot", "2b Regional residues"), ("Figure2i_plot", "2i Regional energy crops"),
            ("Figure2_raster_metadata", "Grid metadata"),
            ("Figure2_residue_province_EN", "Province residues"),
            ("Figure2_energy_crop_province_EN", "Province energy crops"),
        ]:
            copy_csv(basename, label)

        raster_dir = DATA / "Figure2_rasters"
        residue_layers, grids = zip(*(raster(item, raster_dir) for item in meta[:-1]))
        if any(grid != grids[0] for grid in grids[1:]):
            raise ValueError("The six residue raster layers must use the same grid.")
        stack = np.ma.stack(residue_layers)
        support = ~np.ma.getmaskarray(stack).all(axis=0)
        rows, cols = support.nonzero()
        ws = sheet("2a 2c-g Residue grid", ["row_0", "column_0", *[
            f'{item["panel"]} {item["resource"]}' for item in meta[:-1]
        ]], [11, 11, 43, 23, 23, 23, 23, 23])
        for i, (row, col) in enumerate(zip(rows, cols), 1):
            ws.write_row(i, 0, [int(row), int(col)])
            for j, value in enumerate(stack[:, row, col], 2):
                if not np.ma.is_masked(value):
                    ws.write_number(i, j, float(value), numbers)
        ws.autofilter(0, 0, len(rows), len(meta))

        item = meta[-1]
        data, _ = raster(item, raster_dir)
        rows, cols = (~np.ma.getmaskarray(data)).nonzero()
        ws = sheet("2h Energy crop grid", ["row_0", "column_0", "tCO2_per_year_per_cell"], [11, 11, 30])
        for i, (row, col) in enumerate(zip(rows, cols), 1):
            ws.write_row(i, 0, [int(row), int(col)])
            ws.write_number(i, 2, float(data[row, col]), numbers)
        ws.autofilter(0, 0, len(rows), 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    workbook(parser.parse_args().output)
