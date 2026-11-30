"""Sentinel-2 L2A habitat metrics around a site, from Microsoft Planetary Computer (STAC, anonymous access).

For each site, up to `max_items` low-cloud scenes are read in a small box. Per scene, pixels flagged as
cloud, shadow, cirrus or snow in the scene classification layer (SCL) are masked and land pixels are
excluded with an NIR threshold. Reflectance is (DN + offset) / 10000, with the offset from the STAC
`raster:bands` metadata (-0.1 reflectance for processing baseline 04.00 and later scenes, read from the item).
Metrics are medians across valid pixels and scenes.
"""
from __future__ import annotations

import numpy as np

SCL_INVALID = {0, 1, 3, 8, 9, 10, 11}  # no data, saturated, shadow, cloud medium/high, cirrus, snow
WATER_NIR_MAX = 0.08                   # pixels brighter than this in B08 are treated as land or surf


def box_around(lat: float, lon: float, buffer_m: float) -> tuple[float, float, float, float]:
    dlat = buffer_m / 111_320.0
    dlon = buffer_m / (111_320.0 * max(np.cos(np.radians(lat)), 1e-3))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def glcm_contrast(band: np.ndarray, valid: np.ndarray, levels: int = 16) -> float:
    """Grey-level co-occurrence contrast (distance 1, mean of four angles) of a reflectance band.
    Returns NaN if fewer than 25 valid pixels."""
    from skimage.feature import graycomatrix, graycoprops

    if valid.sum() < 25:
        return float("nan")
    lo, hi = np.nanpercentile(band[valid], [2, 98])
    if hi <= lo:
        return 0.0
    q = np.clip((band - lo) / (hi - lo), 0, 1)
    q = (q * (levels - 1)).astype("uint8")
    q[~valid] = 0
    glcm = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels, symmetric=True, normed=True)
    return float(graycoprops(glcm, "contrast").mean())


def scene_metrics(bands: dict[str, np.ndarray], scl: np.ndarray) -> dict | None:
    """Metrics for one scene from reflectance arrays (B02, B03, B04, B08) and the SCL array."""
    valid = ~np.isin(scl, list(SCL_INVALID))
    water = valid & (bands["B08"] < WATER_NIR_MAX)
    if water.sum() < 25:
        return None
    med = {b: float(np.median(bands[b][water])) for b in bands}
    g, n = bands["B03"][water], bands["B08"][water]
    ndwi = float(np.median((g - n) / np.maximum(g + n, 1e-6)))
    return {**{f"s2_{b.lower()}": v for b, v in med.items()}, "s2_ndwi": ndwi,
            "s2_glcm_contrast_b03": glcm_contrast(bands["B03"], water), "s2_water_fraction": float(water.sum() / valid.sum())}


def combine_scenes(metrics: list[dict]) -> dict:
    """Median of each metric across scenes, plus the number of scenes used."""
    if not metrics:
        return {"s2_n_scenes": 0}
    keys = metrics[0].keys()
    out = {k: float(np.nanmedian([m[k] for m in metrics])) for k in keys}
    out["s2_n_scenes"] = len(metrics)
    return out


def read_site(lat: float, lon: float, cfg: dict) -> dict:
    """Search the STAC API and compute metrics for one site. Requires network access."""
    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    cat = pystac_client.Client.open(cfg["stac_url"], modifier=planetary_computer.sign_inplace)
    bbox = box_around(lat, lon, cfg["buffer_m"])
    search = cat.search(collections=[cfg["collection"]], bbox=bbox, datetime=cfg["date_range"],
                        query={"eo:cloud_cover": {"lt": cfg["max_cloud_cover"]}}, max_items=cfg["max_items"] * 4)
    items = sorted(search.items(), key=lambda i: i.properties.get("eo:cloud_cover", 100))[: cfg["max_items"]]
    metrics = []
    for it in items:
        offset = -0.1 if it.properties.get("s2:processing_baseline", "00.00") >= "04.00" else 0.0
        arrays = {}
        for name in cfg["bands"] + ["SCL"]:
            with rasterio.open(it.assets[name].href) as ds:
                w = from_bounds(*transform_bounds("EPSG:4326", ds.crs, *bbox), transform=ds.transform)
                arrays[name] = ds.read(1, window=w, boundless=True, fill_value=0)
        shape = arrays["B02"].shape
        scl = arrays["SCL"]
        if scl.shape != shape:  # SCL is 20 m: nearest-neighbour upsample to the 10 m grid
            scl = np.kron(scl, np.ones((2, 2), dtype=scl.dtype))[: shape[0], : shape[1]]
            if scl.shape != shape:
                continue
        bands = {b: (arrays[b].astype("float32") + offset * 10000.0) / 10000.0 for b in cfg["bands"]}
        m = scene_metrics(bands, scl)
        if m:
            metrics.append(m)
    return combine_scenes(metrics)
