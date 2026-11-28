"""Export all valid source cells for Figure 2, retaining masked cells as blanks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio
import xlsxwriter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"


def workbook(destination: Path) -> None:
    with (DATA / "Figure2_raster_metadata.csv").open(encoding="utf-8", newline="") as f:
        meta = list(csv.DictReader(f))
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
            ("Panels b and i", "Regional source shares are supplied at native precision. The chart rounds bar labels and percentage labels."),
            ("Source archive", "Versioned Zenodo record https://doi.org/10.5281/zenodo.18210514. GeoTIFFs accompany the workbook."),
        ]
        for i, row in enumerate(descriptions, 1):
            index.write_row(i, 0, row)

        def copy_csv(filename, label):
            with (DATA / f"{filename}.csv").open(encoding="utf-8-sig", newline="") as f:
                table = csv.reader(f)
                fields = next(table)
                ws = sheet(label, fields, [min(50, max(24, len(field)+2)) for field in fields])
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
            ("Figure2b_regions", "2b Residue regions"), ("Figure2i_regions", "2i Energy crop regions"),
            ("Figure2_raster_metadata", "Grid metadata"), ("Figure2_residue_provinces", "Residue provinces"),
            ("Figure2_energy_crop_provinces", "Energy crop provinces"), ("Figure2_energy_crop_summary", "Crop allocation"),
            ("Figure2_energy_crop_yield", "Crop yield"),
        ]:
            copy_csv(basename, label)

        raster_dir = DATA / "Figure2_rasters"
        residue_layers = []
        for item in meta[:-1]:
            with rasterio.open(raster_dir / item["GeoTIFF"]) as dataset:
                residue_layers.append(dataset.read(1, masked=True))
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
        with rasterio.open(raster_dir / item["GeoTIFF"]) as dataset:
            data = dataset.read(1, masked=True)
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
