"""Small local asset operations; preserve source files and expose format limits."""

import xml.etree.ElementTree as ET
from pathlib import Path


def make_svg(path: Path) -> None:
    namespace = "http://www.w3.org/2000/svg"
    ET.register_namespace("", namespace)
    root = ET.Element(f"{{{namespace}}}svg", width="200", height="100", viewBox="0 0 200 100")
    ET.SubElement(
        root, f"{{{namespace}}}rect", x="10", y="10", width="180", height="80", fill="#cde6ee"
    )
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def render_trusted_svg(path: Path, output: Path) -> None:
    """Only for trusted SVG. CairoSVG parsing flags are not an OS sandbox."""
    import cairosvg

    cairosvg.svg2png(url=str(path), write_to=str(output), unsafe=False)


def export_psd_layers(path: Path, output: Path) -> int:
    from psd_tools import PSDImage

    output.mkdir(parents=True, exist_ok=True)
    psd = PSDImage.open(path)
    count = 0
    for index, layer in enumerate(psd.descendants()):
        if layer.is_group() or not layer.is_visible():
            continue
        image = layer.composite()
        if image is not None:
            # Layer names are not used as filesystem paths.
            image.save(output / f"layer_{index:04d}.png")
            count += 1
    return count


def mesh_roundtrip(output: Path) -> tuple[int, int]:
    """Synthetic geometry-only GLB and OBJ roundtrip; no animation preservation claim."""
    import trimesh

    output.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.creation.box(extents=(1, 2, 3))
    glb = output / "box.glb"
    mesh.export(glb)
    scene = trimesh.load(glb, force="scene", process=False)
    mesh.export(output / "box.obj")
    return len(scene.geometry), len(mesh.faces)
