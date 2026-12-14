"""
geo_services.py
Konum hesaplamaları, Nominatim köy/şehir arama, Open-Meteo 30 noktalı gerçek rakım çekimi,
Overpass API arazi/engel yoğunluğu kestirimi, güncel Sentinel-2 L2A uydu/NDVI analizi,
takvim & bölgesel mahsül fenolojisi ve çevrimdışı yedek mod.
"""

from __future__ import annotations

import datetime
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import requests
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

try:
    import streamlit as st

    _cache_data = st.cache_data
except Exception:  # pragma: no cover
    def _cache_data(*_a: Any, **_kw: Any):  # type: ignore[misc]
        return lambda fn: fn


class _TransientApiError(Exception):
    """Geçici dış API hatalarının @st.cache_data tarafından 1 saat önbelleklenmesini önler."""

EARTH_RADIUS_M = 6_371_000.0
BASE_USD_TRY = 50.0
FX_CACHE_FILE = Path(__file__).resolve().parent / ".fx_cache.json"
DEFAULT_HEADERS = {
    "User-Agent": "LoRaCitPlanlayici-MuhendislikAraci/1.1 (https://localhost)"
}

OVERPASS_MIRRORS = [
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
]

SCL_LABELS_TR: dict[int, str] = {
    0: "Veri Yok",
    1: "Doygun / Hatalı Piksel",
    2: "Koyu Alan / Gölge",
    3: "Bulut Gölgesi",
    4: "Canlı Bitki Örtüsü",
    5: "Çıplak Toprak / Hasat Sonrası Anız",
    6: "Su Yüzeyi",
    7: "Sınıflandırılmamış",
    8: "Orta Yoğunluklu Bulut",
    9: "Yüksek Yoğunluklu Bulut",
    10: "İnce Cirrus Bulutu",
    11: "Kar / Buz",
}

CROP_PROFILES_TR: dict[str, dict[str, Any]] = {
    "AUTO": {
        "name": "Bölgeye Göre Otomatik Mahsül",
        "sowing_window": "Bölgesel takvime göre otomatik",
        "harvest_window": "Bölgesel takvime göre otomatik",
        "max_height_m": 2.0,
    },
    "AYCICEGI": {
        "name": "Ayçiçeği",
        "sowing_window": "10 Nisan – 10 Mayıs",
        "harvest_window": "20 Ağustos – 20 Eylül",
        "sow_doy": 108,
        "peak_start_doy": 185,
        "peak_end_doy": 225,
        "harvest_doy": 250,
        "max_height_m": 1.9,
        "stubble_height_m": 0.05,
        "winter_crop": False,
    },
    "MISIR": {
        "name": "Mısır (Dane / Silajlık)",
        "sowing_window": "15 Nisan – 15 Mayıs",
        "harvest_window": "15 Eylül – 15 Ekim",
        "sow_doy": 115,
        "peak_start_doy": 195,
        "peak_end_doy": 248,
        "harvest_doy": 272,
        "max_height_m": 2.4,
        "stubble_height_m": 0.05,
        "winter_crop": False,
    },
    "BUGDAY": {
        "name": "Buğday / Arpa (Kışlık Hububat)",
        "sowing_window": "10 Ekim – 15 Kasım",
        "harvest_window": "20 Haziran – 25 Temmuz",
        "sow_doy": 292,
        "peak_start_doy": 130,
        "peak_end_doy": 170,
        "harvest_doy": 190,
        "max_height_m": 0.95,
        "stubble_height_m": 0.08,
        "winter_crop": True,
    },
    "PAMUK": {
        "name": "Pamuk",
        "sowing_window": "15 Nisan – 20 Mayıs",
        "harvest_window": "10 Eylül – 25 Ekim",
        "sow_doy": 118,
        "peak_start_doy": 205,
        "peak_end_doy": 255,
        "harvest_doy": 282,
        "max_height_m": 1.25,
        "stubble_height_m": 0.05,
        "winter_crop": False,
    },
    "PANCAR": {
        "name": "Şeker Pancarı",
        "sowing_window": "1 Nisan – 30 Nisan",
        "harvest_window": "25 Eylül – 10 Kasım",
        "sow_doy": 100,
        "peak_start_doy": 185,
        "peak_end_doy": 265,
        "harvest_doy": 295,
        "max_height_m": 0.55,
        "stubble_height_m": 0.0,
        "winter_crop": False,
    },
    "YONCA": {
        "name": "Yonca / Çayır Mera",
        "sowing_window": "Çok yıllık (İlkbahar–Sonbahar biçim)",
        "harvest_window": "Mayıs – Eylül arası 4–5 biçim",
        "sow_doy": 85,
        "peak_start_doy": 125,
        "peak_end_doy": 260,
        "harvest_doy": 285,
        "max_height_m": 0.60,
        "stubble_height_m": 0.08,
        "winter_crop": False,
    },
    "BAHCE": {
        "name": "Meyve Bahçesi / Zeytinlik / Fındık",
        "sowing_window": "Çok yıllık ağaçlık / bahçe",
        "harvest_window": "Sonbahar hasadı (Yıl boyu gövde/dal engeli)",
        "max_height_m": 2.2,
        "stubble_height_m": 2.2,
        "perennial": True,
    },
    "BOS": {
        "name": "Boş Tarla / Nadas",
        "sowing_window": "Ekim yok",
        "harvest_window": "Hasat yok",
        "max_height_m": 0.0,
        "stubble_height_m": 0.0,
        "bare": True,
    },
}


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki WGS84 koordinatı arasındaki gerçek küresel mesafeyi (metre) döndürür."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(dlambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return float(EARTH_RADIUS_M * c)


def calculate_azimuth_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Nokta 1'den Nokta 2'ye saat yönünde pusula azimut açısını [0, 360) derece döndürür."""
    if abs(lat1 - lat2) < 1e-12 and abs(lon1 - lon2) < 1e-12:
        return 0.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    bearing = math.degrees(math.atan2(y, x))
    return float((bearing + 360.0) % 360.0)


def azimuth_to_compass_tr(deg: float) -> str:
    """Azimut açısını Türkçe 8'li pusula yönüne çevirir."""
    dirs = ["K", "KD", "D", "GD", "G", "GB", "B", "KB"]
    idx = int(((deg + 22.5) % 360.0) // 45.0)
    return dirs[idx]


def destination_point(
    lat: float, lon: float, distance_m: float, bearing_deg: float
) -> tuple[float, float]:
    """Başlangıç koordinatından verilen mesafe (m) ve azimut (°) yönündeki hedef koordinatı hesaplar."""
    if distance_m <= 0.0:
        return float(lat), float(lon)
    phi1 = math.radians(lat)
    lam1 = math.radians(lon)
    theta = math.radians(bearing_deg)
    delta = distance_m / EARTH_RADIUS_M

    sin_phi2 = math.sin(phi1) * math.cos(delta) + math.cos(phi1) * math.sin(delta) * math.cos(theta)
    phi2 = math.asin(max(-1.0, min(1.0, sin_phi2)))
    y = math.sin(theta) * math.sin(delta) * math.cos(phi1)
    x = math.cos(delta) - math.sin(phi1) * math.sin(phi2)
    lam2 = lam1 + math.atan2(y, x)
    lon2 = (math.degrees(lam2) + 540.0) % 360.0 - 180.0
    return float(math.degrees(phi2)), float(lon2)


def build_reference_scenario(
    center_lat: float = 39.5842, center_lon: float = 32.1456
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Tez/Makale Referans Arazisi (4 Tarla) senaryosunu kurar:
    - Ev / Ağ Geçidi: 0 m merkez
    - Düğüm 1: 725 m, 238°
    - Düğüm 2: 950 m, 188°
    - Düğüm 3 (Röle): 700 m, 132°
    - Düğüm 4: 1700 m, 132°
    """
    gateway = {
        "name": "Ana Ev / Ağ Geçidi",
        "lat": float(center_lat),
        "lon": float(center_lon),
    }
    specs = [
        ("Düğüm 1", 725.0, 238.0, False),
        ("Düğüm 2", 950.0, 188.0, False),
        ("Düğüm 3 (Röle)", 700.0, 132.0, True),
        ("Düğüm 4", 1700.0, 132.0, False),
    ]
    nodes: list[dict[str, Any]] = []
    for idx, (name, dist_m, az_deg, is_relay) in enumerate(specs, start=1):
        lat, lon = destination_point(center_lat, center_lon, dist_m, az_deg)
        nodes.append(
            {
                "id": idx,
                "name": name,
                "lat": lat,
                "lon": lon,
                "is_relay": is_relay,
            }
        )
    return gateway, nodes


def build_random_scenario(
    center_lat: float = 39.5842,
    center_lon: float = 32.1456,
    node_count: int = 4,
    max_dist_m: float = 1800.0,
    seed: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Kullanıcının seçtiği merkez etrafında 1–10 adet rastgele dağılmış tarla düğümü üretir.
    Uzak düğüm (>1300 m) varsa aynı yön sektöründe bir ara düğümü otomatik röle adayı işaretler.
    """
    n_count = max(1, min(10, int(node_count)))
    max_d = max(450.0, float(max_dist_m))
    rng = np.random.default_rng(seed)

    gateway = {
        "name": "Ana Ev / Ağ Geçidi",
        "lat": float(center_lat),
        "lon": float(center_lon),
    }

    base_angles = np.linspace(0.0, 360.0, n_count, endpoint=False)
    jitter = rng.uniform(-22.0, 22.0, size=n_count)
    azimuths = (base_angles + jitter + rng.uniform(0.0, 360.0)) % 360.0
    distances = rng.uniform(320.0, max_d, size=n_count)

    # Uzun menzil (>1300 m) varsa en az bir röle koridoru olabilsin
    far_idx = int(np.argmax(distances))
    relay_idx: int | None = None
    if distances[far_idx] > 1300.0 and n_count >= 2:
        relay_idx = (far_idx + 1) % n_count
        distances[relay_idx] = float(rng.uniform(550.0, 880.0))
        azimuths[relay_idx] = float((azimuths[far_idx] + rng.uniform(-14.0, 14.0)) % 360.0)

    nodes: list[dict[str, Any]] = []
    for idx in range(n_count):
        lat, lon = destination_point(center_lat, center_lon, float(distances[idx]), float(azimuths[idx]))
        is_rel = idx == relay_idx
        nodes.append(
            {
                "id": idx + 1,
                "name": f"Tarla {idx + 1}" + (" (Röle)" if is_rel else ""),
                "lat": lat,
                "lon": lon,
                "is_relay": is_rel,
            }
        )
    return gateway, nodes


def sample_path_points(
    lat1: float, lon1: float, lat2: float, lon2: float, num_points: int = 30
) -> list[tuple[float, float]]:
    """İki koordinat arasındaki hat boyunca Shapely LineString ile eşit aralıklı nokta üretir."""
    if num_points < 2:
        return [(float(lat1), float(lon1))]
    line = LineString([(float(lon1), float(lat1)), (float(lon2), float(lat2))])
    pts: list[tuple[float, float]] = []
    for frac in np.linspace(0.0, 1.0, num_points):
        p = line.interpolate(float(frac), normalized=True)
        pts.append((float(p.y), float(p.x)))
    return pts


def latlon_to_local_m(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> tuple[float, float]:
    """WGS84 koordinatını referans merkeze göre yerel metre (x: Doğu, y: Kuzey) düzlemine dönüştürür."""
    cos_lat = math.cos(math.radians(ref_lat))
    x_m = math.radians(lon - ref_lon) * EARTH_RADIUS_M * cos_lat
    y_m = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    return float(x_m), float(y_m)


def build_corridor_polygon_local_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    ref_lat: float,
    ref_lon: float,
    half_width_m: float = 35.0,
) -> Polygon:
    """İki nokta arasındaki hat etrafında Shapely koridor poligonu (metre cinsinden) oluşturur."""
    x1, y1 = latlon_to_local_m(lat1, lon1, ref_lat, ref_lon)
    x2, y2 = latlon_to_local_m(lat2, lon2, ref_lat, ref_lon)
    if abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6:
        return Point(x1, y1).buffer(half_width_m)
    return LineString([(x1, y1), (x2, y2)]).buffer(half_width_m)


def compute_study_area_bbox(
    gateway: dict[str, Any],
    nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Ev/Gateway + tüm aktif tarla düğümlerini kapsayan ortak çalışma alanı sınır kutusunu (BBox)
    ve arayüzde gösterilecek kapsam özetini döndürür.
    """
    active_nodes = list(nodes or [])
    lats = [float(gateway["lat"])] + [float(n["lat"]) for n in active_nodes]
    lons = [float(gateway["lon"])] + [float(n["lon"]) for n in active_nodes]
    pad_lat = 0.0055 if not active_nodes else 0.0032
    pad_lon = 0.0070 if not active_nodes else 0.0040
    south, north = min(lats) - pad_lat, max(lats) + pad_lat
    west, east = min(lons) - pad_lon, max(lons) + pad_lon

    mid_lat = 0.5 * (south + north)
    height_km = max(0.2, haversine_distance_m(south, west, north, west) / 1000.0)
    width_km = max(0.2, haversine_distance_m(mid_lat, west, mid_lat, east) / 1000.0)
    bbox_area_km2 = round(width_km * height_km, 2)

    if active_nodes:
        scope_summary = (
            f"Ev + {len(active_nodes)} tarla düğümü ortak çalışma alanı "
            f"(BBox: {width_km:.1f}×{height_km:.1f} km ≈ {bbox_area_km2:.1f} km², tüm hat koridorları ve düğüm çevreleri dahil)"
        )
    else:
        scope_summary = "Yalnızca Ana Ev / GW çevresi (600 m yarıçap ≈ 1.1 km²)"

    return {
        "south": round(south, 5),
        "west": round(west, 5),
        "north": round(north, 5),
        "east": round(east, 5),
        "width_km": round(width_km, 2),
        "height_km": round(height_km, 2),
        "bbox_area_km2": bbox_area_km2,
        "node_count": len(active_nodes),
        "scope_summary": scope_summary,
    }


@_cache_data(ttl=3600, show_spinner=False)
def _cached_nominatim_search(cleaned: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "q": cleaned,
            "format": "json",
            "limit": 5,
            "accept-language": "tr",
        },
        headers=DEFAULT_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return [
        {
            "display_name": item.get("display_name", cleaned),
            "lat": float(item["lat"]),
            "lon": float(item["lon"]),
        }
        for item in data
        if "lat" in item and "lon" in item
    ]


def search_location_nominatim(query: str, timeout: float = 5.0) -> dict[str, Any]:
    """Nominatim OpenStreetMap API ile ücretsiz ve anahtarsız köy/ilçe/şehir araması yapar."""
    cleaned = (query or "").strip()
    if not cleaned:
        return {"ok": False, "results": [], "error": "Lütfen aranacak köy, ilçe veya şehir adını girin."}
    try:
        results = _cached_nominatim_search(cleaned, timeout=float(timeout))
        if not results:
            return {"ok": True, "results": [], "error": "Eşleşen konum bulunamadı."}
        return {"ok": True, "results": results, "error": None}
    except Exception as exc:
        return {
            "ok": False,
            "results": [],
            "error": f"Nominatim bağlantı hatası ({type(exc).__name__}); manuel harita veya koordinat ile devam edebilirsiniz.",
        }


@_cache_data(ttl=3600, show_spinner=False)
def _cached_open_meteo_elevation_chunk(
    chunk_coords: tuple[tuple[float, float], ...],
    timeout: float = 6.0,
) -> tuple[float, ...]:
    lat_str = ",".join(f"{pt[0]:.5f}" for pt in chunk_coords)
    lon_str = ",".join(f"{pt[1]:.5f}" for pt in chunk_coords)
    payload = None
    for attempt in range(2):
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/elevation",
                params={"latitude": lat_str, "longitude": lon_str},
                headers=DEFAULT_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception:
            if attempt == 0:
                time.sleep(0.35)
    if payload is None:
        raise _TransientApiError("Open-Meteo elevation yanıt vermedi")
    elevs = payload.get("elevation")
    if not isinstance(elevs, list) or len(elevs) != len(chunk_coords):
        raise _TransientApiError("Open-Meteo geçersiz rakım dizisi")
    return tuple(float(v) for v in elevs)


def fetch_elevation_profile_batch(
    coord_pairs: list[tuple[float, float]],
    cache: dict[tuple[float, float], float] | None = None,
    timeout: float = 6.0,
    chunk_size: int = 90,
) -> tuple[list[float] | None, bool]:
    """
    Open-Meteo Elevation API üzerinden toplu rakım verisi çeker (@st.cache_data ttl=3600 destekli).
    API hata verirse (None, False) döndürerek uygulamanın çökmesini önler.
    """
    if not coord_pairs:
        return [], True

    local_cache = cache if cache is not None else {}
    rounded_keys = [(round(float(lat), 5), round(float(lon), 5)) for lat, lon in coord_pairs]
    missing_unique: list[tuple[float, float]] = []
    seen_missing: set[tuple[float, float]] = set()
    for key in rounded_keys:
        if key not in local_cache and key not in seen_missing:
            missing_unique.append(key)
            seen_missing.add(key)

    if missing_unique:
        try:
            for start in range(0, len(missing_unique), chunk_size):
                chunk = tuple(missing_unique[start : start + chunk_size])
                elevs = _cached_open_meteo_elevation_chunk(chunk, timeout=float(timeout))
                for key, val in zip(chunk, elevs):
                    local_cache[key] = float(val)
        except Exception:
            return None, False

    return [float(local_cache[k]) for k in rounded_keys], True


def get_link_elevation_profile(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    num_points: int = 30,
    offline_mode: bool = False,
    manual_delta_h: float = 0.0,
    base_elev_m: float = 850.0,
    cache: dict[tuple[float, float], float] | None = None,
) -> dict[str, Any]:
    """
    İki nokta arasındaki hat boyunca 30 ara noktanın rakım kesitini döndürür.
    İnternet/API yoksa veya manuel mod seçiliyse kullanıcı Δh sürgüsüne dayalı sentetik profil üretir.
    """
    total_dist_m = haversine_distance_m(lat1, lon1, lat2, lon2)
    distances_m = np.linspace(0.0, total_dist_m, num_points)
    coords = sample_path_points(lat1, lon1, lat2, lon2, num_points=num_points)

    elevations_list: list[float] | None = None
    api_ok = False
    if not offline_mode and total_dist_m > 0.5:
        elevations_list, api_ok = fetch_elevation_profile_batch(coords, cache=cache)

    if api_ok and elevations_list is not None and len(elevations_list) == num_points:
        elevations_m = np.asarray(elevations_list, dtype=float)
        source = "Open-Meteo Gerçek Rakım"
    else:
        frac = np.linspace(0.0, 1.0, num_points)
        undulation = 1.5 * np.sin(np.pi * frac) * (1.0 if manual_delta_h >= 0 else 0.5)
        elevations_m = base_elev_m + manual_delta_h * frac + undulation
        elevations_m[0] = base_elev_m
        elevations_m[-1] = base_elev_m + manual_delta_h
        source = "Manuel / Çevrimdışı Kot Modu"
        api_ok = False

    delta_h_m = float(elevations_m[-1] - elevations_m[0])
    return {
        "distances_m": distances_m,
        "elevations_m": elevations_m,
        "coords": coords,
        "total_dist_m": float(total_dist_m),
        "delta_h_m": delta_h_m,
        "api_ok": api_ok,
        "source": source,
    }


def _extract_element_geometry_local(
    elem: dict[str, Any], ref_lat: float, ref_lon: float
) -> Any | None:
    """Overpass öğesini yerel metre düzleminde Shapely geometrisine çevirir."""
    geom_pts = elem.get("geometry")
    if isinstance(geom_pts, list) and len(geom_pts) >= 2:
        pts_m = [latlon_to_local_m(float(p["lat"]), float(p["lon"]), ref_lat, ref_lon) for p in geom_pts]
        if len(pts_m) >= 3 and pts_m[0] == pts_m[-1]:
            return Polygon(pts_m)
        return LineString(pts_m)
    bounds = elem.get("bounds")
    if isinstance(bounds, dict) and all(k in bounds for k in ("minlat", "minlon", "maxlat", "maxlon")):
        x0, y0 = latlon_to_local_m(float(bounds["minlat"]), float(bounds["minlon"]), ref_lat, ref_lon)
        x1, y1 = latlon_to_local_m(float(bounds["maxlat"]), float(bounds["maxlon"]), ref_lat, ref_lon)
        if abs(x1 - x0) < 2.0 and abs(y1 - y0) < 2.0:
            return Point((x0 + x1) * 0.5, (y0 + y1) * 0.5).buffer(12.0)
        return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    center = elem.get("center")
    if isinstance(center, dict) and "lat" in center and "lon" in center:
        xm, ym = latlon_to_local_m(float(center["lat"]), float(center["lon"]), ref_lat, ref_lon)
        return Point(xm, ym).buffer(15.0)
    if "lat" in elem and "lon" in elem:
        xm, ym = latlon_to_local_m(float(elem["lat"]), float(elem["lon"]), ref_lat, ref_lon)
        return Point(xm, ym).buffer(8.0)
    return None


@_cache_data(ttl=3600, show_spinner=False)
def _cached_clutter_overpass(
    gw_lat: float,
    gw_lon: float,
    nodes_key: tuple[tuple[float, float, bool], ...],
    timeout: float = 9.0,
) -> dict[str, Any]:
    gateway = {"lat": gw_lat, "lon": gw_lon}
    nodes = [{"lat": la, "lon": lo, "is_relay": ir} for (la, lo, ir) in nodes_key]
    bbox_info = compute_study_area_bbox(gateway, nodes)
    south, west, north, east = (
        bbox_info["south"],
        bbox_info["west"],
        bbox_info["north"],
        bbox_info["east"],
    )

    bbox = f"{south:.5f},{west:.5f},{north:.5f},{east:.5f}"
    overpass_ql = f"""[out:json][timeout:10];
(
  way["building"]({bbox});
  relation["building"]({bbox});
);
out center 2500;
(
  way["landuse"~"residential|commercial|retail|industrial|forest|orchard|farmland"]({bbox});
  relation["landuse"~"residential|commercial|retail|industrial|forest|orchard"]({bbox});
  way["natural"~"wood|tree_row|scrub"]({bbox});
  way["waterway"~"stream|river|canal|drain|ditch"]({bbox});
);
out bb 500;
node["natural"="tree"]({bbox});
out 600;"""

    elements = None
    used_endpoint = ""
    last_reason = "Yanıt alınamadı"
    for endpoint in OVERPASS_MIRRORS:
        try:
            resp = requests.post(
                endpoint,
                data={"data": overpass_ql},
                headers=DEFAULT_HEADERS,
                timeout=timeout,
            )
            if resp.status_code != 200:
                last_reason = f"HTTP {resp.status_code}"
                continue
            if "json" not in (resp.headers.get("content-type") or "").lower():
                last_reason = "HTML/Hız Sınırı yanıtı"
                continue
            payload = resp.json()
            if payload.get("error"):
                last_reason = "Sunucu erişim kısıtı"
                continue
            elements = payload.get("elements", [])
            used_endpoint = endpoint.split("//")[-1].split("/")[0]
            break
        except Exception as exc:
            last_reason = type(exc).__name__

    if elements is None:
        raise _TransientApiError(last_reason)

    ref_lat, ref_lon = gw_lat, gw_lon
    if nodes:
        corridors = [
            build_corridor_polygon_local_m(
                gw_lat, gw_lon, n["lat"], n["lon"], ref_lat, ref_lon, half_width_m=60.0
            )
            for n in nodes
        ]
        # Ev/GW 250 m çevresi + her bir tarla/röle düğümünün 200 m çevresi + röle-tarla ara hatları
        corridors.append(Point(0.0, 0.0).buffer(250.0))
        relay_nodes = [n for n in nodes if n.get("is_relay")]
        for n in nodes:
            xn, yn = latlon_to_local_m(n["lat"], n["lon"], ref_lat, ref_lon)
            corridors.append(Point(xn, yn).buffer(200.0))
            for rn in relay_nodes:
                if (rn["lat"], rn["lon"]) != (n["lat"], n["lon"]):
                    corridors.append(
                        build_corridor_polygon_local_m(
                            rn["lat"], rn["lon"], n["lat"], n["lon"], ref_lat, ref_lon, half_width_m=50.0
                        )
                    )
        study_geom = unary_union(corridors)
        area_m2 = float(study_geom.area)
    else:
        study_geom = Point(0.0, 0.0).buffer(600.0)
        area_m2 = math.pi * 600.0 * 600.0
    area_km2 = max(0.10, area_m2 / 1_000_000.0)

    tree_hits = 0
    bldg_hits = 0
    urban_lu_hits = 0
    commercial_hits = 0
    farm_hits = 0
    waterway_hits = 0

    for elem in elements:
        tags = elem.get("tags", {})
        if not tags:
            continue
        geom = _extract_element_geometry_local(elem, ref_lat, ref_lon)
        if geom is None:
            continue
        if not study_geom.intersects(geom):
            continue

        nat = tags.get("natural", "")
        lu = tags.get("landuse", "")
        if "building" in tags:
            bldg_hits += 1
        elif lu in {"residential", "commercial", "retail", "industrial"}:
            urban_lu_hits += 1
            if lu in {"commercial", "retail"}:
                commercial_hits += 1
        elif "waterway" in tags:
            waterway_hits += 1
        elif nat in {"wood", "tree_row", "scrub", "tree"} or lu in {"forest", "orchard"}:
            tree_hits += 1
        elif lu == "farmland":
            farm_hits += 1

    bldg_per_km2 = bldg_hits / area_km2
    if bldg_hits > 0:
        bldg_score = min(74.0, 82.0 * ((bldg_per_km2 / (bldg_per_km2 + 280.0)) ** 1.35))
    else:
        bldg_score = 0.0

    if bldg_hits < 15 and urban_lu_hits > 0 and farm_hits == 0:
        urban_lu_score = min(48.0, 25.0 + urban_lu_hits * 6.0 + commercial_hits * 7.0)
    elif bldg_per_km2 >= 250.0:
        urban_lu_score = min(14.0, urban_lu_hits * 3.5 + commercial_hits * 4.5)
    else:
        urban_lu_score = min(5.0, urban_lu_hits * 1.5 + commercial_hits * 2.0)

    tree_score = min(28.0, tree_hits * 2.5)
    waterway_score = min(10.0, waterway_hits * 2.0)
    farm_score = min(4.0, farm_hits * 0.8) if bldg_per_km2 < 50.0 else 0.0

    raw_score = 10.0 + bldg_score + urban_lu_score + tree_score + waterway_score + farm_score
    if bldg_hits == 0 and urban_lu_hits == 0 and tree_hits == 0 and waterway_hits == 0:
        raw_score = 10.0 if farm_hits > 0 else 15.0

    clutter_pct = int(max(10, min(90, round(raw_score / 5.0) * 5)))
    clutter_pct_step10 = int(max(10, min(90, round(clutter_pct / 10.0) * 10)))
    n_exp = round(2.5 + 0.9 * (clutter_pct_step10 / 100.0), 2)
    clutter_loss_db = round(18.0 * (clutter_pct_step10 / 100.0), 1)

    zone_tag = (
        "Yoğun Şehir İçi" if clutter_pct_step10 >= 60
        else ("Yarı Kentsel / Ağaçlık" if clutter_pct_step10 >= 35 else "Kırsal / Açık Tarım")
    )
    scope_short = f"Ev + {len(nodes)} tarla" if nodes else "Ev çevresi (600 m)"

    return {
        "ok": True,
        "clutter_pct": clutter_pct_step10,
        "clutter_pct_exact": clutter_pct,
        "bldg_per_km2": round(bldg_per_km2, 1),
        "zone_label": zone_tag,
        "n_exp": n_exp,
        "clutter_loss_db": clutter_loss_db,
        "endpoint": used_endpoint,
        "bbox": [south, west, north, east],
        "covered_node_count": len(nodes),
        "scan_area_km2": round(area_km2, 2),
        "scope_summary": bbox_info["scope_summary"],
        "counts": {
            "tree": tree_hits,
            "building": bldg_hits,
            "urban_landuse": urban_lu_hits,
            "farmland": farm_hits,
            "waterway": waterway_hits,
        },
        "message": (
            f"Overpass ({used_endpoint}) analizi [{zone_tag} | Kapsam: {scope_short}, {area_km2:.2f} km²]: "
            f"{bldg_hits} bina ({bldg_per_km2:.0f}/km²), {urban_lu_hits} yerleşim/ticari alan, "
            f"{tree_hits} ağaç/orman, {waterway_hits} dere/kanal, {farm_hits} tarım parseli "
            f"(Önerilen yoğunluk: %{clutter_pct_step10}, n={n_exp:.2f})."
        ),
    }


def estimate_clutter_overpass(
    gateway: dict[str, Any],
    nodes: list[dict[str, Any]],
    timeout: float = 9.0,
) -> dict[str, Any]:
    """
    Ev/Gateway + tüm aktif tarla düğümlerini kapsayan BBox, hat koridorları ve düğüm çevrelerinde
    tek bir önbellekli Overpass API sorgusuyla bina, ağaç/orman, dere ve tarım yoğunluğunu kestirir.
    """
    bbox_info = compute_study_area_bbox(gateway, nodes)
    gw_lat = round(float(gateway["lat"]), 5)
    gw_lon = round(float(gateway["lon"]), 5)
    nodes_key = tuple(
        (round(float(n["lat"]), 5), round(float(n["lon"]), 5), bool(n.get("is_relay", False)))
        for n in (nodes or [])
    )
    try:
        return _cached_clutter_overpass(gw_lat, gw_lon, nodes_key, timeout=float(timeout))
    except Exception as exc:
        last_reason = str(exc) if isinstance(exc, _TransientApiError) else type(exc).__name__
        return {
            "ok": False,
            "clutter_pct": None,
            "n_exp": None,
            "clutter_loss_db": None,
            "bbox": [bbox_info["south"], bbox_info["west"], bbox_info["north"], bbox_info["east"]],
            "covered_node_count": len(nodes or []),
            "scan_area_km2": bbox_info["bbox_area_km2"],
            "scope_summary": bbox_info["scope_summary"],
            "counts": {"tree": 0, "building": 0, "urban_landuse": 0, "farmland": 0, "waterway": 0},
            "endpoint": None,
            "message": (
                f"Tüm Overpass OSM sunucuları zaman aşımına uğradı veya erişilemedi ({last_reason}). "
                "Bina/engel yoğunluğu otomatik güncellenemedi; lütfen manuel sürgüyü kullanın veya tekrar deneyin."
            ),
        }


@_cache_data(ttl=3600, show_spinner=False)
def _cached_sentinel2_imagery_and_ndvi(
    gw_lat: float,
    gw_lon: float,
    nodes_key: tuple[tuple[float, float], ...],
    ref_date_iso: str,
    timeout: float = 6.0,
) -> dict[str, Any]:
    ref_date = datetime.date.fromisoformat(ref_date_iso)
    today = datetime.date.today()
    end_dt = min(ref_date, today)
    start_15 = end_dt - datetime.timedelta(days=15)
    start_45 = end_dt - datetime.timedelta(days=50)

    gateway = {"lat": gw_lat, "lon": gw_lon}
    nodes = [{"lat": la, "lon": lo} for (la, lo) in nodes_key]
    bbox_info = compute_study_area_bbox(gateway, nodes)
    stac_bbox = [bbox_info["west"], bbox_info["south"], bbox_info["east"], bbox_info["north"]]

    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    chosen_item: dict[str, Any] | None = None
    window_note = "Son 15 gün"

    try:
        r15 = requests.post(
            stac_url,
            json={
                "collections": ["sentinel-2-l2a"],
                "bbox": stac_bbox,
                "datetime": f"{start_15.isoformat()}T00:00:00Z/{end_dt.isoformat()}T23:59:59Z",
                "limit": 6,
                "sortby": [{"field": "properties.datetime", "direction": "desc"}],
            },
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        r15.raise_for_status()
        feats15 = r15.json().get("features", [])
        clear15 = [f for f in feats15 if float(f.get("properties", {}).get("eo:cloud_cover", 100.0)) <= 45.0]
        if clear15:
            chosen_item = clear15[0]
        else:
            r45 = requests.post(
                stac_url,
                json={
                    "collections": ["sentinel-2-l2a"],
                    "bbox": stac_bbox,
                    "datetime": f"{start_45.isoformat()}T00:00:00Z/{end_dt.isoformat()}T23:59:59Z",
                    "query": {"eo:cloud_cover": {"lt": 35}},
                    "limit": 5,
                    "sortby": [{"field": "properties.datetime", "direction": "desc"}],
                },
                headers=DEFAULT_HEADERS,
                timeout=timeout,
            )
            r45.raise_for_status()
            feats45 = r45.json().get("features", [])
            if feats45:
                chosen_item = feats45[0]
                window_note = "Bulutsuz en güncel (son 50 gün)"
            elif feats15:
                chosen_item = feats15[0]
                window_note = "Son 15 gün (kısmen bulutlu)"
    except Exception as exc:
        raise _TransientApiError(type(exc).__name__) from exc

    if chosen_item is None:
        return {
            "ok": False,
            "scope_summary": bbox_info["scope_summary"],
            "message": "Seçili bölgede son dönemde uygun Sentinel-2 L2A uydu sahnesi bulunamadı.",
        }

    iid = str(chosen_item["id"])
    props = chosen_item.get("properties", {})
    dt_str = str(props.get("datetime", ""))[:10]
    cloud_pct = float(props.get("eo:cloud_cover", 0.0))
    baseline = float(props.get("s2:processing_baseline", 5.0) or 5.0)
    boa_offset = 1000.0 if baseline >= 4.0 else 0.0

    try:
        acq_date = datetime.date.fromisoformat(dt_str)
        days_ago = (end_dt - acq_date).days
    except Exception:
        days_ago = 0

    visual_tile_url = (
        f"https://planetarycomputer.microsoft.com/api/data/v1/collections/sentinel-2-l2a/"
        f"items/{iid}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x?assets=visual"
    )
    ndvi_tile_url = (
        f"https://planetarycomputer.microsoft.com/api/data/v1/collections/sentinel-2-l2a/"
        f"items/{iid}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x"
        f"?expression=((B08-{int(boa_offset)})-(B04-{int(boa_offset)}))/((B08-{int(boa_offset)})%2B(B04-{int(boa_offset)}))"
        f"&rescale=-0.1,0.8&colormap_name=rdylgn&asset_as_band=true"
    )

    # Ev + tüm aktif tarla düğümleri ve hat orta noktaları için canlı B08, B04 ve SCL örnekle
    raw_pts: list[tuple[float, float]] = [(gw_lat, gw_lon)]
    for la, lo in nodes_key:
        raw_pts.append((la, lo))
        raw_pts.append((0.5 * (gw_lat + la), 0.5 * (gw_lon + lo)))

    sample_pts: list[tuple[float, float]] = []
    seen_grid: set[tuple[float, float]] = set()
    for la, lo in raw_pts:
        gkey = (round(la, 4), round(lo, 4))
        if gkey not in seen_grid and len(sample_pts) < 11:
            seen_grid.add(gkey)
            sample_pts.append((la, lo))

    ndvi_vals: list[float] = []
    scl_codes: list[int] = []
    for slat, slon in sample_pts:
        try:
            pr = requests.get(
                f"https://planetarycomputer.microsoft.com/api/data/v1/item/point/{slon:.5f},{slat:.5f}",
                params={"collection": "sentinel-2-l2a", "item": iid, "assets": ["B08", "B04", "SCL"]},
                headers=DEFAULT_HEADERS,
                timeout=4.0,
            )
            if not pr.ok:
                continue
            vals = pr.json().get("values", [])
            if len(vals) >= 3:
                b08, b04, scl = float(vals[0]), float(vals[1]), int(round(float(vals[2])))
                scl_codes.append(scl)
                if scl not in {3, 8, 9, 10}:
                    nir = max(0.0001, (b08 - boa_offset) / 10000.0)
                    red = max(0.0001, (b04 - boa_offset) / 10000.0)
                    ndvi = (nir - red) / max(nir + red, 1e-6)
                    ndvi_vals.append(float(np.clip(ndvi, -1.0, 1.0)))
        except Exception:
            continue

    mean_ndvi: float | None = round(float(np.mean(ndvi_vals)), 3) if ndvi_vals else None
    dominant_scl = max(set(scl_codes), key=scl_codes.count) if scl_codes else None
    scl_label = SCL_LABELS_TR.get(dominant_scl, "Bilinmiyor") if dominant_scl is not None else "Ölçülemedi"

    if mean_ndvi is None:
        sat_clutter_pct = None
    elif mean_ndvi < 0.18:
        sat_clutter_pct = 10
    elif mean_ndvi < 0.32:
        sat_clutter_pct = 20
    elif mean_ndvi < 0.45:
        sat_clutter_pct = 30
    elif mean_ndvi < 0.58:
        sat_clutter_pct = 50
    elif mean_ndvi < 0.70:
        sat_clutter_pct = 60
    else:
        sat_clutter_pct = 70

    ndvi_txt = f"{mean_ndvi:.2f}" if mean_ndvi is not None else "Bulutlu/Ölçülemedi"
    scope_short = f"Ev + {len(nodes_key)} tarla ({len(sample_pts)} örnek nokta)" if nodes_key else "Ev konumu"
    return {
        "ok": True,
        "item_id": iid,
        "date": dt_str,
        "days_ago": days_ago,
        "cloud_pct": round(cloud_pct, 1),
        "window_note": window_note,
        "mean_ndvi": mean_ndvi,
        "scl_code": dominant_scl,
        "scl_label": scl_label,
        "sat_clutter_pct": sat_clutter_pct,
        "visual_tile_url": visual_tile_url,
        "ndvi_tile_url": ndvi_tile_url,
        "bbox": [bbox_info["south"], bbox_info["west"], bbox_info["north"], bbox_info["east"]],
        "sampled_points_count": len(sample_pts),
        "scope_summary": bbox_info["scope_summary"],
        "message": (
            f"Sentinel-2 ({dt_str}, {days_ago} gün önce, bulut %{cloud_pct:.0f} | Kapsam: {scope_short}): "
            f"Ort. NDVI = {ndvi_txt} | Yüzey: {scl_label}."
        ),
    }


def fetch_recent_sentinel2_imagery_and_ndvi(
    gateway: dict[str, Any],
    nodes: list[dict[str, Any]] | None = None,
    target_date: datetime.date | None = None,
    timeout: float = 6.0,
) -> dict[str, Any]:
    """
    Microsoft Planetary Computer STAC + Titiler API üzerinden Ev + tüm aktif tarla BBox'ını kapsayan
    güncel Sentinel-2 L2A uydu katmanını ve tüm düğümlerin canlı NDVI yoğunluğunu önbellekli çeker.
    """
    ref_date = target_date or datetime.date.today()
    bbox_info = compute_study_area_bbox(gateway, nodes)
    gw_lat = round(float(gateway["lat"]), 5)
    gw_lon = round(float(gateway["lon"]), 5)
    nodes_key = tuple(
        (round(float(n["lat"]), 5), round(float(n["lon"]), 5))
        for n in (nodes or [])
    )
    try:
        return _cached_sentinel2_imagery_and_ndvi(
            gw_lat, gw_lon, nodes_key, ref_date.isoformat(), timeout=float(timeout)
        )
    except Exception as exc:
        err_name = str(exc) if isinstance(exc, _TransientApiError) else type(exc).__name__
        return {
            "ok": False,
            "scope_summary": bbox_info["scope_summary"],
            "message": f"Sentinel-2 uydu servisine erişilemedi ({err_name}); takvim/manuel mod aktif.",
        }


def detect_agro_region_tr(lat: float, lon: float) -> dict[str, Any]:
    """Koordinata göre Türkiye tarımsal iklim bölgesini ve baskın yaz/kış ürün desenini belirler."""
    if lat >= 40.0 and lon < 29.8:
        return {
            "region_name": "Trakya & Marmara",
            "default_summer_crop": "AYCICEGI",
            "default_winter_crop": "BUGDAY",
            "sow_shift_days": -4,
        }
    if lon < 29.5 and 36.5 <= lat < 40.0:
        return {
            "region_name": "Ege Kıyı & İç Ege",
            "default_summer_crop": "PAMUK",
            "default_winter_crop": "BUGDAY",
            "sow_shift_days": -10,
        }
    if lat < 37.6 and 29.5 <= lon <= 36.8:
        return {
            "region_name": "Akdeniz / Çukurova",
            "default_summer_crop": "MISIR",
            "default_winter_crop": "BUGDAY",
            "sow_shift_days": -18,
        }
    if lat < 38.2 and lon > 36.8:
        return {
            "region_name": "Güneydoğu Anadolu",
            "default_summer_crop": "PAMUK",
            "default_winter_crop": "BUGDAY",
            "sow_shift_days": -12,
        }
    if lat >= 40.4 and lon >= 29.8:
        return {
            "region_name": "Karadeniz Bölgesi",
            "default_summer_crop": "MISIR",
            "default_winter_crop": "BAHCE",
            "sow_shift_days": 4,
        }
    if lon >= 38.5 and lat >= 38.2:
        return {
            "region_name": "Doğu Anadolu",
            "default_summer_crop": "YONCA",
            "default_winter_crop": "BUGDAY",
            "sow_shift_days": 14,
        }
    return {
        "region_name": "İç Anadolu",
        "default_summer_crop": "AYCICEGI",
        "default_winter_crop": "BUGDAY",
        "sow_shift_days": 0,
    }


def _doy_to_tr_date_str(doy: int, year: int) -> str:
    months_tr = [
        "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
        "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
    ]
    doy_clamped = ((doy - 1) % 365) + 1
    dt = datetime.date(year, 1, 1) + datetime.timedelta(days=doy_clamped - 1)
    return f"{dt.day} {months_tr[dt.month - 1]}"


def estimate_daily_crop_and_season(
    lat: float,
    lon: float,
    target_date: datetime.date | None = None,
    crop_code: str = "AUTO",
    sentinel_info: dict[str, Any] | None = None,
    overpass_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Günlük takvim tarihine, bölgesel ekim/biçim dönemlerine, Overpass sabit engellerine
    ve varsa canlı Sentinel-2 NDVI gözlemine göre güncel mevsim, ürün boyu (m) ve
    arazi engel yoğunluğu (%) tahminini üretir.
    """
    dt = target_date or datetime.date.today()
    doy = dt.timetuple().tm_yday
    month = dt.month

    if month in {12, 1, 2}:
        season_tr = "Kış"
    elif month in {3, 4, 5}:
        season_tr = "İlkbahar"
    elif month in {6, 7, 8}:
        season_tr = "Yaz"
    else:
        season_tr = "Sonbahar"

    region = detect_agro_region_tr(lat, lon)
    shift = int(region["sow_shift_days"])

    resolved_code = crop_code
    if crop_code == "AUTO":
        # Nisan–Eylül arası yazlık ana ürün, Ekim–Mart arası kışlık/nadas değerlendirmesi
        resolved_code = region["default_summer_crop"] if 95 <= doy <= 275 else region["default_summer_crop"]

    prof = CROP_PROFILES_TR.get(resolved_code, CROP_PROFILES_TR["AYCICEGI"])
    crop_name = prof["name"]

    if prof.get("bare"):
        crop_height_m = 0.0
        stage_tr = f"Boş Tarla / Nadas ({season_tr})"
        sow_txt = "Ekim yok"
        harv_txt = "Hasat yok"
    elif prof.get("perennial"):
        crop_height_m = float(prof["max_height_m"])
        stage_tr = f"Çok Yıllık Ağaçlık / Bahçe ({season_tr})"
        sow_txt = prof["sowing_window"]
        harv_txt = prof["harvest_window"]
    elif prof.get("winter_crop"):
        # Kışlık Buğday / Arpa döngüsü (Ekim-Kasım ekim, Haziran-Temmuz hasat)
        sow_doy = int(prof["sow_doy"]) + shift
        p_start = int(prof["peak_start_doy"]) + shift
        p_end = int(prof["peak_end_doy"]) + shift
        harv_doy = int(prof["harvest_doy"]) + shift
        max_h = float(prof["max_height_m"])
        stub_h = float(prof["stubble_height_m"])
        sow_txt = f"~{_doy_to_tr_date_str(sow_doy, dt.year)}"
        harv_txt = f"~{_doy_to_tr_date_str(harv_doy, dt.year)}"

        if doy >= sow_doy or doy < 60:
            crop_height_m = 0.12
            stage_tr = "Kışlık Çıkış / Kardeşlenme (Alçak Yeşil Örtü)"
        elif 60 <= doy < p_start:
            frac = (doy - 60) / max(1, p_start - 60)
            crop_height_m = 0.12 + frac * (max_h - 0.12)
            stage_tr = "Sapa Kalkma / Bahar Büyümesi"
        elif p_start <= doy <= p_end:
            crop_height_m = max_h
            stage_tr = "Başaklanma & Olgunlaşma (Tepe Boy)"
        elif p_end < doy <= harv_doy:
            crop_height_m = max_h * 0.9
            stage_tr = "Hasat Dönemi"
        else:
            crop_height_m = stub_h
            stage_tr = "Hasat Sonrası Anız / Yaz Boşluğu"
    else:
        # Yazlık ürünler (Ayçiçeği, Mısır, Pamuk, Pancar, Yonca)
        sow_doy = int(prof["sow_doy"]) + shift
        p_start = int(prof["peak_start_doy"]) + shift
        p_end = int(prof["peak_end_doy"]) + shift
        harv_doy = int(prof["harvest_doy"]) + shift
        max_h = float(prof["max_height_m"])
        stub_h = float(prof["stubble_height_m"])
        sow_txt = f"~{_doy_to_tr_date_str(sow_doy, dt.year)}"
        harv_txt = f"~{_doy_to_tr_date_str(harv_doy, dt.year)}"

        if doy < sow_doy:
            crop_height_m = 0.0
            stage_tr = f"Ekim Öncesi Boş Tarla / Sürüm ({season_tr})"
        elif sow_doy <= doy < sow_doy + 18:
            crop_height_m = 0.15
            stage_tr = "Ekim & Çimlenme Dönemi"
        elif sow_doy + 18 <= doy < p_start:
            frac = (doy - (sow_doy + 18)) / max(1, p_start - (sow_doy + 18))
            crop_height_m = 0.15 + frac * (max_h - 0.15)
            stage_tr = "Vejetatif Boy Uzama Dönemi"
        elif p_start <= doy <= p_end:
            crop_height_m = max_h
            stage_tr = "Tepe Boy / Çiçeklenme & Dane Dolum"
        elif p_end < doy <= harv_doy:
            crop_height_m = max_h * 0.85
            stage_tr = "Olgunlaşma & Biçim/Hasat Dönemi"
        else:
            crop_height_m = 0.0 if doy > harv_doy + 25 else stub_h
            stage_tr = f"Hasat Sonrası Boş / Anız ({season_tr})"

    crop_height_m = round(float(np.clip(crop_height_m, 0.0, 2.5)), 2)

    # Taban engel yoğunluğu: Overpass sabit arazi varsa ondan başla, yoksa 15%
    has_overpass = bool(overpass_info and overpass_info.get("ok") and overpass_info.get("clutter_pct") is not None)
    base_clutter = float(overpass_info["clutter_pct"]) if has_overpass else 15.0
    crop_clutter_add = (crop_height_m / 2.5) * 35.0
    if prof.get("perennial"):
        base_clutter = max(base_clutter, 40.0)

    combined = base_clutter + crop_clutter_add
    if sentinel_info and sentinel_info.get("ok") and sentinel_info.get("sat_clutter_pct") is not None:
        sat_c = float(sentinel_info["sat_clutter_pct"])
        # Canlı uydu NDVI yalnızca bitki örtüsünü yansıtır; şehir içi beton/bina yoğunluğunu aşağı çekmesin
        blended = 0.55 * sat_c + 0.45 * combined
        combined = max(base_clutter, blended) if has_overpass else blended

    rec_clutter_pct = int(max(0, min(100, round(combined / 10.0) * 10)))

    return {
        "date_str": dt.isoformat(),
        "season_tr": season_tr,
        "region_name": region["region_name"],
        "crop_code": resolved_code,
        "crop_name": crop_name,
        "sowing_est": sow_txt,
        "harvest_est": harv_txt,
        "stage_tr": stage_tr,
        "crop_height_m": crop_height_m,
        "recommended_clutter_pct": rec_clutter_pct,
    }


def _parse_kml_coords(coord_text: str) -> list[list[float]]:
    coords: list[list[float]] = []
    for token in (coord_text or "").replace("\n", " ").replace("\t", " ").split():
        parts = token.split(",")
        if len(parts) >= 2:
            try:
                lon = float(parts[0])
                lat = float(parts[1])
                coords.append([lon, lat])
            except ValueError:
                continue
    return coords


def parse_parcel_file(filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """
    TKGM / Parsel KML veya GeoJSON dosyalarını okuyup haritada gösterilebilir GeoJSON
    FeatureCollection, parsel merkez koordinatı ve toplam alanı (dekar) döndürür.
    """
    if not raw_bytes:
        return {"ok": False, "error": "Dosya boş."}
    try:
        text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    except Exception as exc:
        return {"ok": False, "error": f"Dosya metni okunamadı: {exc}"}

    features: list[dict[str, Any]] = []
    lower_name = (filename or "").lower()

    if lower_name.endswith(".kml") or text.startswith("<"):
        try:
            root = ET.fromstring(text)
        except Exception as exc:
            return {"ok": False, "error": f"KML ayrıştırma hatası: {exc}"}

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag != "Placemark":
                continue
            props: dict[str, str] = {}
            for child in elem.iter():
                ctag = child.tag.split("}")[-1]
                if ctag == "name" and child.text:
                    props.setdefault("Ad", child.text.strip())
                elif ctag == "SimpleData" and child.text:
                    k = child.attrib.get("name", "Alan")
                    props[k] = child.text.strip()
                elif ctag == "Data":
                    k = child.attrib.get("name", "Veri")
                    val_el = next((c for c in child if c.tag.split("}")[-1] == "value"), None)
                    if val_el is not None and val_el.text:
                        props[k] = val_el.text.strip()

            geom_obj: dict[str, Any] | None = None
            poly_rings: list[list[list[float]]] = []
            for sub in elem.iter():
                stag = sub.tag.split("}")[-1]
                if stag == "outerBoundaryIs":
                    coord_el = next((c for c in sub.iter() if c.tag.split("}")[-1] == "coordinates"), None)
                    if coord_el is not None and coord_el.text:
                        ring = _parse_kml_coords(coord_el.text)
                        if len(ring) >= 3:
                            if ring[0] != ring[-1]:
                                ring.append(ring[0])
                            poly_rings.append(ring)
            if poly_rings:
                geom_obj = {"type": "Polygon", "coordinates": poly_rings}
            else:
                line_el = next((c for c in elem.iter() if c.tag.split("}")[-1] == "LineString"), None)
                if line_el is not None:
                    coord_el = next((c for c in line_el.iter() if c.tag.split("}")[-1] == "coordinates"), None)
                    if coord_el is not None and coord_el.text:
                        pts = _parse_kml_coords(coord_el.text)
                        if len(pts) >= 2:
                            geom_obj = {"type": "LineString", "coordinates": pts}
                else:
                    pt_el = next((c for c in elem.iter() if c.tag.split("}")[-1] == "Point"), None)
                    if pt_el is not None:
                        coord_el = next((c for c in pt_el.iter() if c.tag.split("}")[-1] == "coordinates"), None)
                        if coord_el is not None and coord_el.text:
                            pts = _parse_kml_coords(coord_el.text)
                            if pts:
                                geom_obj = {"type": "Point", "coordinates": pts[0]}

            if geom_obj is not None:
                if "Ad" not in props:
                    props["Ad"] = f"Parsel {len(features) + 1}"
                features.append({"type": "Feature", "properties": props, "geometry": geom_obj})
    else:
        try:
            gj = json.loads(text)
        except Exception as exc:
            return {"ok": False, "error": f"GeoJSON ayrıştırma hatası: {exc}"}
        if gj.get("type") == "FeatureCollection":
            features = [f for f in gj.get("features", []) if f.get("geometry")]
        elif gj.get("type") == "Feature" and gj.get("geometry"):
            features = [gj]
        elif gj.get("type") in {"Polygon", "MultiPolygon", "LineString", "Point"}:
            features = [{"type": "Feature", "properties": {"Ad": "Parsel 1"}, "geometry": gj}]
        else:
            return {"ok": False, "error": "Desteklenen GeoJSON geometrisi bulunamadı."}

    if not features:
        return {"ok": False, "error": "Dosya içinde geçerli parsel geometrisi bulunamadı."}

    all_lons: list[float] = []
    all_lats: list[float] = []

    def _collect_pts(coords_any: Any) -> None:
        if isinstance(coords_any, (list, tuple)) and coords_any:
            if isinstance(coords_any[0], (int, float)) and len(coords_any) >= 2:
                all_lons.append(float(coords_any[0]))
                all_lats.append(float(coords_any[1]))
            else:
                for sub in coords_any:
                    _collect_pts(sub)

    for feat in features:
        _collect_pts(feat["geometry"].get("coordinates", []))

    if not all_lats or not all_lons:
        return {"ok": False, "error": "Parsel koordinatları çıkarılamadı."}

    center_lat = float(np.mean(all_lats))
    center_lon = float(np.mean(all_lons))

    area_m2 = 0.0
    perimeter_m = 0.0
    for feat in features:
        g = feat["geometry"]
        gtype = g.get("type")
        polys_coords = []
        if gtype == "Polygon":
            polys_coords = [g.get("coordinates", [])]
        elif gtype == "MultiPolygon":
            polys_coords = g.get("coordinates", [])
        for rings in polys_coords:
            if rings and len(rings[0]) >= 3:
                outer_m = [latlon_to_local_m(float(pt[1]), float(pt[0]), center_lat, center_lon) for pt in rings[0]]
                area_m2 += Polygon(outer_m).area
                perimeter_m += Polygon(outer_m).length

    area_dekar = round(area_m2 / 1000.0, 2)
    fc = {"type": "FeatureCollection", "features": features}
    return {
        "ok": True,
        "geojson": fc,
        "feature_count": len(features),
        "center_lat": center_lat,
        "center_lon": center_lon,
        "area_dekar": area_dekar,
        "perimeter_m": round(perimeter_m, 1),
        "summary": f"{len(features)} parsel yüklendi (Toplam alan: {area_dekar:.2f} dekar / dönüm, yaklaşık çevre: {perimeter_m:,.0f} m).",
    }


def get_cached_fx_info() -> dict[str, Any]:
    """Diskteki son kayıtlı USD/TRY kurunu (yoksa baz piyasa kurunu) döndürür."""
    if FX_CACHE_FILE.exists():
        try:
            data = json.loads(FX_CACHE_FILE.read_text(encoding="utf-8"))
            rate = float(data["rate"])
            if rate > 1.0:
                return {
                    "ok": True,
                    "rate": rate,
                    "updated_at": data.get("updated_at", "Kayıtlı"),
                    "source": "Kayıtlı Kur (.fx_cache.json)",
                    "is_live": False,
                }
        except Exception:
            pass
    return {
        "ok": True,
        "rate": BASE_USD_TRY,
        "updated_at": "Baz Piyasa Kuru",
        "source": "Sabit Baz",
        "is_live": False,
    }


def fetch_usd_try_rate(timeout: float = 5.0) -> dict[str, Any]:
    """
    Ücretsiz ve anahtarsız https://open.er-api.com/v6/latest/USD üzerinden canlı USD/TRY
    kurunu çeker; internet/API yoksa son kayıtlı kuru döndürerek çökmeden devam eder.
    """
    try:
        resp = requests.get(
            "https://open.er-api.com/v6/latest/USD",
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        rate = float(payload["rates"]["TRY"])
        if rate <= 1.0:
            raise ValueError("Geçersiz TRY kuru")
        now_str = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
        cache_payload = {
            "rate": round(rate, 4),
            "updated_at": now_str,
            "api_date": payload.get("time_last_update_utc", ""),
        }
        try:
            FX_CACHE_FILE.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        return {
            "ok": True,
            "rate": round(rate, 4),
            "updated_at": now_str,
            "source": "Canlı Kur (open.er-api.com)",
            "is_live": True,
        }
    except Exception as exc:
        cached = get_cached_fx_info()
        return {
            "ok": False,
            "rate": cached["rate"],
            "updated_at": cached["updated_at"],
            "source": f"Son Kayıtlı Kur (Çevrimdışı: {type(exc).__name__})",
            "is_live": False,
        }



STD_WEATHER = {"temp_c": 15.0, "rh_pct": 60.0, "pressure_hpa": 1013.25, "precip_mm": 0.0, "solar_wm2": 0.0}


@_cache_data(ttl=3600, show_spinner=False)
def _cached_live_weather(lat_r: float, lon_r: float, timeout: float = 5.0) -> dict[str, Any]:
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat_r:.5f}&longitude={lon_r:.5f}"
        "&current=temperature_2m,relative_humidity_2m,surface_pressure,precipitation,shortwave_radiation"
    )
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    cur = resp.json()["current"]
    return {
        "ok": True,
        "temp_c": float(cur["temperature_2m"]),
        "rh_pct": float(cur["relative_humidity_2m"]),
        "pressure_hpa": float(cur["surface_pressure"]),
        "precip_mm": float(cur["precipitation"]),
        "solar_wm2": float(cur["shortwave_radiation"]),
        "source": "Open-Meteo (canlı)",
    }


def fetch_live_weather(lat: float, lon: float, timeout: float = 5.0) -> dict[str, Any]:
    """Open-Meteo (anahtarsız) anlık hava durumu; hata/çevrimdışı ise standart atmosfer değerleri."""
    try:
        return _cached_live_weather(round(float(lat), 4), round(float(lon), 4), timeout=float(timeout))
    except Exception:
        return {"ok": False, **STD_WEATHER, "source": "Standart atmosfer (çevrimdışı varsayılan)"}
