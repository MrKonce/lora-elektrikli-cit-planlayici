"""
profile_manager.py
JSON tabanlı Kullanıcı / Saha Profili Yöneticisi (profiles/*.json).
Ev, tarla koordinatları/adları, anten yükseklik/kazanç ayarları, LoRa modülü,
mahsul/mevsim/tarih ayarları ve yüklenen KML parsel verisini ayrı ayrı saklar.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

from geo_services import destination_point

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"

DEFAULT_PROFILE_NAMES = (
    "Kendi Arazim",
    "Hoca Sunum / Demo Profili",
)

_TR_MAP = str.maketrans(
    "çÇğĞıİöÖşŞüÜ",
    "cCgGiIoOsSuU",
)


def slugify_profile_name(name: str) -> str:
    clean = str(name or "").strip().translate(_TR_MAP).lower()
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    return clean or "profil"


def _make_nodes_from_specs(
    center_lat: float,
    center_lon: float,
    specs: list[tuple[str, float, float, bool]],
    default_h_node_m: float = 2.5,
    default_g_node_dbi: int = 2,
) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for idx, (n_name, dist_m, az_deg, is_relay) in enumerate(specs, start=1):
        lat, lon = destination_point(center_lat, center_lon, dist_m, az_deg)
        nodes.append(
            {
                "id": idx,
                "name": n_name,
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "is_relay": bool(is_relay),
                "h_node_m": float(default_h_node_m),
                "g_node_dbi": int(default_g_node_dbi),
            }
        )
    return nodes


def build_default_profiles() -> list[dict[str, Any]]:
    """Hazır 2 varsayılan profili döndürür: Kendi Arazim ve Hoca Sunum / Demo Profili."""
    # 1. Kendi Arazim: Trakya kırsalı gerçek 4 tarlalı çalışma senaryosu (+14 dBm ETSI, yaz ayçiçeği/mısır)
    home_lat, home_lon = 41.2150, 27.5150
    kendi_nodes = _make_nodes_from_specs(
        home_lat,
        home_lon,
        [
            ("Tarla 1", 725.0, 238.0, False),
            ("Tarla 2", 950.0, 188.0, False),
            ("Tarla 3 (Röle)", 700.0, 132.0, True),
            ("Tarla 4", 1700.0, 132.0, False),
        ],
    )
    kendi_profile: dict[str, Any] = {
        "name": "Kendi Arazim",
        "description": "Trakya kırsalı 4 tarlalı gerçek çalışma verisi (725 m, 950 m, 700 m Röle, 1700 m Uzak Tarla).",
        "gateway": {
            "name": "Ana Ev / Ağ Geçidi",
            "lat": home_lat,
            "lon": home_lon,
        },
        "nodes": kendi_nodes,
        "module_key": "E32_14DBM",
        "h_gw_m": 7.0,
        "g_gw_dbi": 3,
        "h_node_m": 2.5,
        "g_node_dbi": 2,
        "crop_code": "AYCICEGI",
        "season_mode": "Takvim & Uydu Otomatik (Güncel)",
        "analysis_date": datetime.date.today().isoformat(),
        "clutter_pct": 50,
        "crop_height_m": 1.9,
        "offline_mode": False,
        "manual_delta_h": 0.0,
        "use_weather": True,
        "failover_mode": False,
        "p2p_mode": False,
        "parcel_data": None,
        "map_center": [home_lat, home_lon],
        "map_zoom": 14,
        "map_basemap": "Esri Uydu",
        "click_mode": "Sadece Gezin",
        "cov_view_mode": "Ev Kapsaması",
        "show_heatmap": True,
    }

    # 2. Hoca Sunum / Demo Profili: Tek tıkla geçilebilecek temiz 4 tarlalı Trakya sunum senaryosu
    demo_lat, demo_lon = 41.3650, 27.3200
    demo_nodes = _make_nodes_from_specs(
        demo_lat,
        demo_lon,
        [
            ("Batı Tarla (Engelli)", 725.0, 238.0, False),
            ("Güney Tarla", 950.0, 188.0, False),
            ("Ara Tarla (Röle)", 700.0, 132.0, True),
            ("Uzak Doğu Tarla", 1700.0, 132.0, False),
        ],
    )
    demo_profile: dict[str, Any] = {
        "name": "Hoca Sunum / Demo Profili",
        "description": "Sunumda tek tıkla açılabilen 4 tarlalı temiz Trakya demo senaryosu (Tek vs. Çoklu Atlama).",
        "gateway": {
            "name": "Demo Çiftlik Evi (GW)",
            "lat": demo_lat,
            "lon": demo_lon,
        },
        "nodes": demo_nodes,
        "module_key": "E32_14DBM",
        "h_gw_m": 7.0,
        "g_gw_dbi": 3,
        "h_node_m": 2.5,
        "g_node_dbi": 2,
        "crop_code": "MISIR",
        "season_mode": "Yaz Tepe Boy (2 m Mısır / Ayçiçeği)",
        "analysis_date": "2026-07-25",
        "clutter_pct": 40,
        "crop_height_m": 2.0,
        "offline_mode": False,
        "manual_delta_h": 0.0,
        "use_weather": True,
        "failover_mode": False,
        "parcel_data": None,
        "map_center": [demo_lat, demo_lon],
        "map_zoom": 14,
        "map_basemap": "Esri Uydu",
        "click_mode": "Sadece Gezin",
        "cov_view_mode": "Ev Kapsaması",
        "show_heatmap": True,
    }
    return [kendi_profile, demo_profile]


def ensure_default_profiles(profiles_dir: Path = PROFILES_DIR) -> None:
    """profiles/ klasörünü ve 2 varsayılan JSON profilini yoksa oluşturur."""
    profiles_dir.mkdir(parents=True, exist_ok=True)
    existing_names: set[str] = set()
    for p in profiles_dir.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("name"):
                existing_names.add(str(data["name"]))
        except Exception:
            continue

    for prof in build_default_profiles():
        target = profiles_dir / f"{slugify_profile_name(prof['name'])}.json"
        if prof["name"] not in existing_names and not target.exists():
            target.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[dict[str, Any]]:
    """profiles/*.json dosyalarını okur; varsayılan profilleri üstte sıralar."""
    ensure_default_profiles(profiles_dir)
    items: list[dict[str, Any]] = []
    for p in sorted(profiles_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "gateway" in data:
                data.setdefault("name", p.stem)
                data["_file"] = str(p)
                items.append(data)
        except Exception:
            continue

    priority = {name: i for i, name in enumerate(DEFAULT_PROFILE_NAMES)}
    items.sort(key=lambda d: (priority.get(d["name"], 99), d["name"].lower()))
    return items


def load_profile(name: str, profiles_dir: Path = PROFILES_DIR) -> dict[str, Any] | None:
    """Ada veya dosya adına göre tek profili yükler."""
    for prof in list_profiles(profiles_dir):
        if prof["name"] == name or slugify_profile_name(prof["name"]) == slugify_profile_name(name):
            return prof
    return None


def save_profile(profile: dict[str, Any], profiles_dir: Path = PROFILES_DIR) -> Path:
    """Profili profiles/<slug>.json olarak kaydeder."""
    profiles_dir.mkdir(parents=True, exist_ok=True)
    name = str(profile.get("name") or "").strip()
    if not name:
        raise ValueError("Profil adı boş olamaz.")

    clean_data = {k: v for k, v in profile.items() if not str(k).startswith("_")}
    clean_data["name"] = name
    clean_data["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(clean_data.get("analysis_date"), (datetime.date, datetime.datetime)):
        clean_data["analysis_date"] = clean_data["analysis_date"].isoformat()[:10]

    target = profiles_dir / f"{slugify_profile_name(name)}.json"
    target.write_text(json.dumps(clean_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def delete_profile(name: str, profiles_dir: Path = PROFILES_DIR) -> bool:
    """İlgili profilin JSON dosyasını siler."""
    if not profiles_dir.exists():
        return False
    for p in profiles_dir.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("name") == name or p.stem == slugify_profile_name(name):
                p.unlink()
                return True
        except Exception:
            continue
    return False
