"""Extract the six main figure images from the current Word manuscript as individual PDFs."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pymupdf

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def extract(manuscript: Path) -> dict[int, bytes]:
    images = {}
    pending = None
    with ZipFile(manuscript) as docx:
        doc = ET.fromstring(docx.read("word/document.xml"))
        relations = ET.fromstring(docx.read("word/_rels/document.xml.rels"))
        targets = {node.get("Id"): node.get("Target") for node in relations}
        for node in doc.find(W + "body"):
            caption = "".join(t.text or "" for t in node.iter(W + "t")).strip()
            blips = list(node.iter(A + "blip"))
            match = re.match(r"Fig\. ([1-6])\.", caption)
            if match:
                number = int(match[1])
                if blips:
                    assert len(blips) == 1
                    image = blips[0]
                else:
                    if pending is None:
                        raise ValueError(f"Missing artwork for Figure {number}")
                    image = pending
                target = PurePosixPath("word") / targets[image.get(R + "embed")]
                images[number] = docx.read(target.as_posix())
                pending = None
            elif blips and not caption:
                pending, = blips
    if sorted(images) != list(range(1, 7)):
        raise ValueError(f"Expected Figures 1–6. Found {sorted(images)}.")
    return images


def export(manuscript: Path, output: Path, copy_vector: Path | None, figure2_vector: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    vectors = {2: figure2_vector, 6: copy_vector}
    for number, image in extract(manuscript).items():
        target = output / f"Figure_{number}.pdf"
        original = vectors.get(number)
        if original is not None:
            vector_pdf = original.read_bytes()
            with pymupdf.open(stream=vector_pdf, filetype="pdf") as candidate:
                if len(candidate) != 1:
                    raise ValueError(f"The Figure {number} vector export must be a one-page PDF.")
            target.write_bytes(vector_pdf)
            continue
        pixels = pymupdf.Pixmap(image)
        dpi = 200 if number == 1 else 300
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=pixels.width * 72 / dpi, height=pixels.height * 72 / dpi)
            page.insert_image(page.rect, stream=image)
            pdf.set_metadata({"title": f"Figure {number}"})
            pdf.save(target, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure2-vector", type=Path, help="Optional verified Figure 2 vector export")
    parser.add_argument("--figure6-vector", type=Path, help="Optional verified original vector export")
    args = parser.parse_args()
    export(args.manuscript, args.output, args.figure6_vector, args.figure2_vector)
