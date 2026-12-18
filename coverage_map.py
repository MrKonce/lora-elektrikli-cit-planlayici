"""
coverage_map.py
Ev / Tarla düğümü merkezli radyal arazi profili kapsama haritası (RGBA PNG katmanı).
Her radyal hat için Open-Meteo kotları + k=4/3 Dünya eğriliği + ITU-R P.526 kırınım kaybı +
yol kaybı + bitki örtüsü + canlı hava kaybı uygulanır; ölü bölgeler tamamen şeffaf (alpha=0) kalır.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

try:
    import streamlit as st

    _cache_data = st.cache_data
except Exception:  # pragma: no cover
    def _cache_data(*_a: Any, **_kw: Any):  # type: ignore[misc]
        return lambda fn: fn

from geo_services import destination_point, fetch_elevation_profile_batch
from rf_engine import (
    CABLE_MISC_LOSS_DB,
    EFFECTIVE_EARTH_RADIUS_M,
    LAMBDA_M,
    MODULE_PROFILES,
    SF_TABLE,
    clutter_to_rf_params,
    compute_crop_weissberger_loss_db,
    compute_urban_building_loss_db,
)

N_ANGLES = 36
N_RINGS = 12
RSSI_STRONG = -105.0
RSSI_MID = -118.0
RSSI_EDGE = -126.0
_R0_M = 10.0  # merkez halkası (anten dibi)
_API_FAIL_UNTIL = 0.0  # API düşerse 2 dk boyunca tekrar denemez (UI donmasın)


def _knife_edge_loss_db(v: float) -> float:
    if v <= -0.78:
        return 0.0
    return max(0.0, 6.9 + 20.0 * math.log10(math.sqrt((v - 0.1) ** 2 + 1.0) + v - 0.1))


class _CoverageFallbackError(Exception):
    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("coverage_offline_fallback")
        self.result = result


def _compute_radial_coverage_impl(
    lat: float,
    lon: float,
    h_tx_m: float,
    h_rx_m: float,
    eirp_dbm: float,
    g_rx_dbi: float,
    clutter_pct: float,
    crop_h: float,
    extra: float,
    offline_mode: bool,
    max_dist_m: float,
    elevation_cache: dict | None = None,
    building_h: float = 0.0,
    sens_offset_db: float = 0.0,
) -> tuple[dict[str, Any], bool]:
    global _API_FAIL_UNTIL
    rmax = float(max(500.0, max_dist_m))
    radii = np.concatenate([[_R0_M], rmax * np.arange(1, N_RINGS + 1) / N_RINGS])
    bearings = np.arange(N_ANGLES) * (360.0 / N_ANGLES)

    pts = [destination_point(lat, lon, float(radii[k]), float(b)) for b in bearings for k in range(1, N_RINGS + 1)]
    elev_all, source = None, "Çevrimdışı düz arazi modeli"
    api_ok = False
    if not offline_mode and time.time() > _API_FAIL_UNTIL:
        elev_all, ok = fetch_elevation_profile_batch([(lat, lon)] + pts, cache=elevation_cache, chunk_size=100)
        if ok and elev_all is not None:
            source = "Open-Meteo Gerçek Rakım"
            api_ok = True
        else:
            elev_all = None
            _API_FAIL_UNTIL = time.time() + 120.0
    if elev_all is None:
        base = 850.0
        elev_all = [base] * (1 + len(pts))
    z0 = float(elev_all[0])
    elev = np.asarray(elev_all[1:], dtype=float).reshape(N_ANGLES, N_RINGS)

    n_exp, clutter_db = clutter_to_rf_params(clutter_pct)
    fspl_1m = 20.0 * math.log10((4.0 * math.pi) / LAMBDA_M)
    fixed = fspl_1m + clutter_db + extra + CABLE_MISC_LOSS_DB

    rssi = np.zeros((N_ANGLES, N_RINGS + 1))
    rssi[:, 0] = eirp_dbm + g_rx_dbi - (fixed + 10.0 * n_exp * math.log10(_R0_M))
    for a in range(N_ANGLES):
        d_prof = np.concatenate([[0.0], radii[1:]])
        e_prof = np.concatenate([[z0], elev[a]])
        for k in range(1, N_RINGS + 1):
            d = d_prof[k]
            loss_diff = 0.0
            if k >= 2:
                d1 = d_prof[1:k]
                d2 = d - d1
                bulge = d1 * d2 / (2.0 * EFFECTIVE_EARTH_RADIUS_M)
                z_tx = z0 + h_tx_m
                z_rx = e_prof[k] + h_rx_m
                los = z_tx + (z_rx - z_tx) * d1 / d
                clear = los - (e_prof[1:k] + bulge + max(0.0, building_h))
                r_f1 = np.sqrt(LAMBDA_M * d1 * d2 / d)
                loss_diff = _knife_edge_loss_db(float(np.max(-math.sqrt(2.0) * clear / np.maximum(r_f1, 1e-6))))
            crop = compute_crop_weissberger_loss_db(d, crop_h, h_tx_m, h_rx_m)
            bldg = compute_urban_building_loss_db(d, building_h, h_tx_m, h_rx_m)
            rssi[a, k] = eirp_dbm + g_rx_dbi - (fixed + 10.0 * n_exp * math.log10(d) + crop + bldg + loss_diff)

    sens12 = SF_TABLE[12]["sens_dbm"] + sens_offset_db
    cov = {
        "lat": lat,
        "lon": lon,
        "radii_m": radii,
        "rssi": rssi,
        "margin_db": rssi - sens12,
        "rmax_m": rmax,
        "source": source,
    }
    return cov, (api_ok or offline_mode)


@_cache_data(ttl=3600, show_spinner=False)
def _cached_radial_coverage(
    lat: float,
    lon: float,
    h_tx_m: float,
    h_rx_m: float,
    eirp_dbm: float,
    g_rx_dbi: float,
    clutter_pct: float,
    crop_h: float,
    extra: float,
    offline_mode: bool,
    max_dist_m: float,
    building_h: float = 0.0,
    sens_offset_db: float = 0.0,
) -> dict[str, Any]:
    cov, cacheable = _compute_radial_coverage_impl(
        lat, lon, h_tx_m, h_rx_m, eirp_dbm, g_rx_dbi,
        clutter_pct, crop_h, extra, offline_mode, max_dist_m, None,
        building_h=building_h, sens_offset_db=sens_offset_db,
    )
    if not cacheable:
        raise _CoverageFallbackError(cov)
    return cov


def compute_radial_coverage(
    lat: float,
    lon: float,
    h_tx_m: float,
    h_rx_m: float,
    eirp_dbm: float,
    g_rx_dbi: float,
    params: dict[str, Any],
    max_dist_m: float,
    elevation_cache: dict | None = None,
) -> dict[str, Any]:
    """36 açı x 12 halka = 432 noktada RSSI/Link Marjı hesaplar (parametre bazlı önbellekli)."""
    clutter_pct = float(params.get("clutter_pct", 20.0))
    crop_h = float(params.get("crop_height_m", 0.0))
    building_h = float(params.get("building_height_m", 0.0))
    extra = float(params.get("weather_extra_loss_db", 0.0))
    offline_mode = bool(params.get("offline_mode", False))
    mod_meta = MODULE_PROFILES.get(str(params.get("module_key", "E32_14DBM")), MODULE_PROFILES["E32_14DBM"])
    sens_offset = float(mod_meta.get("sens_offset_db", 0.0))
    try:
        return _cached_radial_coverage(
            round(float(lat), 5),
            round(float(lon), 5),
            round(float(h_tx_m), 2),
            round(float(h_rx_m), 2),
            round(float(eirp_dbm), 2),
            round(float(g_rx_dbi), 2),
            round(clutter_pct, 2),
            round(crop_h, 3),
            round(extra, 3),
            offline_mode,
            round(float(max_dist_m), 1),
            round(building_h, 2),
            round(sens_offset, 2),
        )
    except _CoverageFallbackError as fb:
        if elevation_cache:
            cov, _ = _compute_radial_coverage_impl(
                float(lat), float(lon), float(h_tx_m), float(h_rx_m),
                float(eirp_dbm), float(g_rx_dbi), clutter_pct, crop_h,
                extra, offline_mode, float(max_dist_m), elevation_cache,
                building_h=building_h, sens_offset_db=sens_offset,
            )
            return cov
        return fb.result


def _sample_polar(cov: dict[str, Any], theta_deg: np.ndarray, r_m: np.ndarray) -> np.ndarray:
    """Polar RSSI ızgarasını açıda periyodik, yarıçapta doğrusal (bilinear) enterpole eder."""
    rssi, radii = cov["rssi"], cov["radii_m"]
    af = (np.asarray(theta_deg) % 360.0) / (360.0 / N_ANGLES)
    a0 = np.floor(af).astype(int) % N_ANGLES
    a1 = (a0 + 1) % N_ANGLES
    fa = af - np.floor(af)
    rf = np.interp(r_m, radii, np.arange(N_RINGS + 1))
    k0 = np.clip(np.floor(rf).astype(int), 0, N_RINGS - 1)
    fr = rf - k0
    top = rssi[a0, k0] * (1 - fr) + rssi[a0, k0 + 1] * fr
    bot = rssi[a1, k0] * (1 - fr) + rssi[a1, k0 + 1] * fr
    return top * (1 - fa) + bot * fa


_RSSI_STOPS = (
    [-126.0, -120.0, -116.0, -107.0, -103.0, -90.0],
    [(239, 68, 30), (239, 68, 30), (250, 204, 21), (250, 204, 21), (34, 197, 94), (22, 190, 60)],
)


def _rssi_to_rgb(val: np.ndarray) -> np.ndarray:
    stops, cols = _RSSI_STOPS
    cols_arr = np.asarray(cols, dtype=float)
    rgb = np.zeros((*val.shape, 3), dtype=float)
    for c in range(3):
        rgb[..., c] = np.interp(val, stops, cols_arr[:, c])
    return rgb


def build_coverage_png(cov: dict[str, Any], palette: str = "home", px: int = 240) -> tuple[np.ndarray, list[list[float]]]:
    """Yumuşak RGBA matris + Folium sınırları; hem Ev hem Tarla/Röle için yeşil-sarı-kırmızı RSSI ısı haritası."""
    _ = palette  # geriye dönük uyumluluk: her iki düğüm de gerçekçi yeşil-sarı-kırmızı RSSI kullanır
    rmax = cov["rmax_m"]
    xs = np.linspace(-rmax, rmax, px)
    ys = np.linspace(rmax, -rmax, px)  # üst satır = kuzey
    X, Y = np.meshgrid(xs, ys)
    r = np.sqrt(X ** 2 + Y ** 2)
    theta = np.degrees(np.arctan2(X, Y))
    val = _sample_polar(cov, theta, np.minimum(r, rmax))

    rgb = _rssi_to_rgb(val)
    rgba = np.zeros((px, px, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    edge = np.clip((val - RSSI_EDGE) / 2.0, 0.0, 1.0)  # 2 dB yumuşak kenar
    alpha = np.where((r <= rmax) & (val >= RSSI_EDGE), edge, 0.0)
    rgba[..., 3] = (alpha * 255).astype(np.uint8)
    rgba[alpha <= 0.0, :3] = 0

    lat_span = rmax / 111_320.0
    lon_span = rmax / (111_320.0 * max(0.2, math.cos(math.radians(cov["lat"]))))
    return rgba, [[cov["lat"] - lat_span, cov["lon"] - lon_span], [cov["lat"] + lat_span, cov["lon"] + lon_span]]


def build_combined_coverage_png(
    cov_home: dict[str, Any],
    cov_field: dict[str, Any],
    px: int = 280,
) -> tuple[np.ndarray, list[list[float]]]:
    """
    Ev ve Tarla/Röle kapsamasını tek RGBA katmanda çamurlaşmadan birleştirir:
    - En güçlü RSSI (max) yeşil-sarı-kırmızı ölçekte gösterilir.
    - İki kapsamın ortak kesişim bölgesine net turkuaz-camgöbeği vurgu ve sınır çizgisi uygulanır.
    """
    h_lat, h_lon, h_rmax = cov_home["lat"], cov_home["lon"], cov_home["rmax_m"]
    f_lat, f_lon, f_rmax = cov_field["lat"], cov_field["lon"], cov_field["rmax_m"]
    mid_lat = 0.5 * (h_lat + f_lat)
    cos_lat = max(0.2, math.cos(math.radians(mid_lat)))
    m_per_lat = 111_320.0
    m_per_lon = 111_320.0 * cos_lat

    south = min(h_lat - h_rmax / m_per_lat, f_lat - f_rmax / m_per_lat)
    north = max(h_lat + h_rmax / m_per_lat, f_lat + f_rmax / m_per_lat)
    west = min(h_lon - h_rmax / m_per_lon, f_lon - f_rmax / m_per_lon)
    east = max(h_lon + h_rmax / m_per_lon, f_lon + f_rmax / m_per_lon)

    lons = np.linspace(west, east, px)
    lats = np.linspace(north, south, px)  # üst satır = kuzey
    LON, LAT = np.meshgrid(lons, lats)

    # Ev yerel koordinatları (m)
    xh = (LON - h_lon) * m_per_lon
    yh = (LAT - h_lat) * m_per_lat
    rh = np.sqrt(xh ** 2 + yh ** 2)
    th = np.degrees(np.arctan2(xh, yh))
    vh = np.where(rh <= h_rmax, _sample_polar(cov_home, th, np.minimum(rh, h_rmax)), -200.0)

    # Tarla/Röle yerel koordinatları (m)
    xf = (LON - f_lon) * m_per_lon
    yf = (LAT - f_lat) * m_per_lat
    rf = np.sqrt(xf ** 2 + yf ** 2)
    tf = np.degrees(np.arctan2(xf, yf))
    vf = np.where(rf <= f_rmax, _sample_polar(cov_field, tf, np.minimum(rf, f_rmax)), -200.0)

    in_h = (rh <= h_rmax) & (vh >= RSSI_EDGE)
    in_f = (rf <= f_rmax) & (vf >= RSSI_EDGE)
    overlap = in_h & in_f
    val_best = np.maximum(vh, vf)

    rgb = _rssi_to_rgb(val_best)
    # Kesişim bölgesine hafif parlak camgöbeği vurgu (çamurlaşma olmadan iki kapsamın ortak alanı)
    tint = np.array([14.0, 165.0, 233.0])
    rgb = np.where(overlap[..., None], rgb * 0.72 + tint * 0.28, rgb)

    # Kesişim dış kenarında 1-2 px net beyaz-mavi kenar vurgusu
    pad = np.pad(overlap, 1, mode="constant", constant_values=False)
    eroded = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    border = overlap & (~eroded)
    rgb[border] = np.array([2.0, 132.0, 199.0])

    edge = np.clip((val_best - RSSI_EDGE) / 2.0, 0.0, 1.0)
    alpha = np.where(in_h | in_f, edge * np.where(overlap, 0.96, 0.78), 0.0)
    alpha[border] = 1.0

    rgba = np.zeros((px, px, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    rgba[alpha <= 0.0, :3] = 0
    return rgba, [[south, west], [north, east]]


def coverage_boundary(cov: dict[str, Any], n_angles: int = 72) -> list[list[float]]:
    """-126 dBm dış sınırı (merkezden ilk kopuş) lat/lon çokgeni."""
    rr = np.linspace(_R0_M, cov["rmax_m"], 200)
    out = []
    for b in np.arange(n_angles) * (360.0 / n_angles):
        v = _sample_polar(cov, np.full_like(rr, b), rr)
        bad = np.where(v < RSSI_EDGE)[0]
        r_edge = rr[bad[0] - 1] if len(bad) and bad[0] > 0 else (rr[-1] if not len(bad) else _R0_M)
        out.append(list(destination_point(cov["lat"], cov["lon"], float(r_edge), float(b))))
    out.append(out[0])
    return out
