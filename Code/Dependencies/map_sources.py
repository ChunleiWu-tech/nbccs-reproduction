from pathlib import Path
import json
import geopandas as gpd
from paths import boundary_path
MISSING='#E8E8E8'

def load_map_sources():
    cfg = json.loads((Path(__file__).parent.parent / 'spatial_config.json').read_text(encoding='utf-8'))
    root = Path(__file__).resolve().parents[2]
    frames = [gpd.read_file(boundary_path(key, root, cfg))
              for key in ('county_boundary', 'national_boundary', 'nine_dash_line', 'taiwan_boundary')]
    for frame in frames:
        if frame.crs is None:
            frame.set_crs('EPSG:4326', inplace=True)
        else:
            frame.to_crs('EPSG:4326', inplace=True)
    for frame in frames[:2]:
        frame.geometry = frame.geometry.simplify(0.001, preserve_topology=True)
    return frames

def map_frame(ax, county, national, nine, taiwan):
    county.boundary.plot(ax=ax, color='#D0D0D0', linewidth=0.18, zorder=2)
    national.boundary.plot(ax=ax, color='#404040', linewidth=0.5, zorder=3)
    taiwan.plot(ax=ax, facecolor=MISSING, edgecolor='#404040', linewidth=0.5, zorder=4)
    nine.plot(ax=ax, color='#4D4D4D', linewidth=0.7, zorder=5)
    ax.set(xlim=(72, 136), ylim=(3, 54.5), xticks=[], yticks=[])
    ax.set_aspect('equal', adjustable='box')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#666666')
        spine.set_linewidth(0.45)
