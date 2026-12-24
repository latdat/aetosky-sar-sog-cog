"""Land mask on the multilooked grid from caller-supplied land polygons. Needs the `landmask` extra."""
from collections.abc import Callable, Iterable

import numpy as np
from scipy.ndimage import distance_transform_edt

from .ships import _positive_int_pair, _spacing_pair


def build_land_mask(polygons: Iterable, footprint: Iterable[tuple[float, float]], ground_to_image: Callable,
                    shape: tuple[int, int], looks: tuple[int, int], pixel_spacing_m: tuple[float, float],
                    buffer_m: float = 300.0) -> np.ndarray:
    """Project land polygons to the image and buffer them by a ground distance.

    polygons: shapely Polygon/MultiPolygon objects in (lon, lat).
    footprint: (lat, lon) corners of the scene.
    ground_to_image: f(lat, lon) -> (row, col) in full-resolution pixels; must accept arrays.
    shape, looks: the multilooked grid and its (range, azimuth) multilook factors.
    pixel_spacing_m: (ground range, azimuth) spacing of one full-resolution pixel, metres.
    Returns a bool array of the given shape, True on land or within buffer_m of it.
    """
    import shapely
    from shapely.geometry import Polygon, box

    shape = _positive_int_pair(shape, "shape")
    lr, la = _positive_int_pair(looks, "looks")
    dr_ground, da = _spacing_pair(pixel_spacing_m)
    if not buffer_m >= 0:
        raise ValueError("buffer_m must be 0 or more")
    corners = list(footprint)
    scene_box = box(min(p[1] for p in corners) - .05, min(p[0] for p in corners) - .05,
                    max(p[1] for p in corners) + .05, max(p[0] for p in corners) + .05)
    mask = np.zeros(shape, dtype=bool)
    rows = (np.arange(shape[0]) + .5) * lr - .5
    cols = (np.arange(shape[1]) + .5) * la - .5

    def project_ring(ring):
        xy = np.asarray(ring.coords)
        lines, samples = ground_to_image(xy[:, 1], xy[:, 0])
        return np.column_stack((samples, lines))

    for geometry in polygons:
        if not geometry.intersects(scene_box):
            continue
        # Clip before projecting: image projections are usually valid only near the scene.
        geometry = geometry.intersection(scene_box)
        if geometry.is_empty or geometry.geom_type not in ("Polygon", "MultiPolygon"):
            if geometry.geom_type == "GeometryCollection":
                parts = [g for g in geometry.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
                if not parts:
                    continue
                geometry = shapely.union_all(parts)
            else:
                continue
        pieces = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        for polygon in pieces:
            projected = Polygon(project_ring(polygon.exterior), [project_ring(ring) for ring in polygon.interiors])
            if not projected.is_valid:
                projected = projected.buffer(0)
            xmin, ymin, xmax, ymax = projected.bounds
            r0, r1 = np.searchsorted(rows, [ymin, ymax], side="left")
            c0, c1 = np.searchsorted(cols, [xmin, xmax], side="left")
            if r0 < r1 and c0 < c1:
                mask[r0:r1, c0:c1] |= shapely.contains_xy(projected, cols[None, c0:c1], rows[r0:r1, None])
    if buffer_m > 0 and mask.any():
        mask |= distance_transform_edt(~mask, sampling=(lr * dr_ground, la * da)) <= buffer_m
    return mask
