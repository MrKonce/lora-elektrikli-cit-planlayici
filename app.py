"""
app.py
868 MHz LoRa Elektrikli Çit Saha Planlama, Simülasyon ve Donanım Öneri Platformu.
"""

from __future__ import annotations

import datetime
import io
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from branca.element import MacroElement, Template
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

from coverage_map import (
    build_combined_coverage_png,
    build_coverage_png,
    compute_radial_coverage,
    coverage_boundary,
)
from export_ieee import build_summary_tables, export_all_ieee_outputs
from profile_manager import (
    delete_profile,
    ensure_default_profiles,
    list_profiles,
    load_profile,
    save_profile,
)
from geo_services import (
    CLUTTER_GUIDE_PRESETS_TR,
    CROP_PROFILES_TR,
    build_random_scenario,
    build_reference_scenario,
    compute_study_area_bbox,
    destination_point,
    estimate_clutter_overpass,
    estimate_daily_crop_and_season,
    fetch_live_weather,
    fetch_recent_sentinel2_imagery_and_ndvi,
    fetch_usd_try_rate,
    get_cached_fx_info,
    get_last_dem_status,
    haversine_distance_m,
    parse_parcel_file,
    search_location_nominatim,
)
from rf_engine import (
    CABLE_MISC_LOSS_DB,
    GW_ANTENNA_OPTIONS,
    LAMBDA_M,
    MAX_ANTENNA_HEIGHT_M,
    MODULE_PROFILES,
    MONTE_CARLO_OPTIONS,
    NODE_ANTENNA_OPTIONS,
    SHADOWING_SIGMA_OPTIONS,
    TARGET_MARGIN_OPTIONS,
    build_hop_decision_summaries,
    build_sample_validation_csv,
    calculate_daily_energy,
    calculate_ns_itu_p453,
    calculate_toa_ms,
    check_etsi_compliance,
    classify_lora_link_status,
    clutter_to_rf_params,
    compute_wet_foliage_loss_db,
    evaluate_field_validation_csv,
    evaluate_network,
    generate_recommendations_and_bom,
    get_node_g_dbi,
    get_node_h_m,
    solve_fresnel_clearance_targets,
)

st.set_page_config(
    page_title="868 MHz LoRa Elektrikli Çit Planlayıcı",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; color: #475569; font-weight: 600; margin-bottom: 4px; }
    .kpi-val { font-size: 1.32rem; color: #0F172A; font-weight: 700; line-height: 1.2; }
    .kpi-sub { font-size: 0.74rem; color: #64748B; margin-top: 4px; }
    .advice-box {
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        border-left: 4px solid #1D4ED8;
        background: #FFFFFF;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
    }
    .advice-basari { border-left-color: #16A34A; background: #F0FDF4; }
    .advice-uyari { border-left-color: #DC2626; background: #FEF2F2; }
    .advice-turuncu { border-left-color: #EA580C; background: #FFF7ED; }
    .advice-oneri { border-left-color: #2563EB; background: #EFF6FF; }
    .advice-bilgi { border-left-color: #64748B; background: #F8FAFC; }
    .pheno-card {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 0.83rem;
        line-height: 1.45;
        margin-bottom: 8px;
    }
    .health-strip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 999px;
        padding: 3px 9px;
        font-size: 0.74rem;
    }
    .health-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        cursor: help;
        box-shadow: 0 0 0 1px rgba(15, 23, 42, 0.12);
    }
    .etsi-badge-yellow {
        background: #FEFCE8;
        border: 1px solid #FACC15;
        border-left: 4px solid #CA8A04;
        color: #713F12;
        border-radius: 7px;
        padding: 8px 10px;
        font-size: 0.79rem;
        line-height: 1.38;
        margin: 6px 0 8px 0;
    }
    .etsi-badge-red {
        background: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 4px solid #DC2626;
        color: #7F1D1D;
        border-radius: 7px;
        padding: 8px 10px;
        font-size: 0.79rem;
        line-height: 1.38;
        margin: 6px 0 8px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


class DraggableMarkerSync(MacroElement):
    """Sürüklenen Folium işaretçilerinin yeni koordinatını streamlit-folium'a bildirir."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        setTimeout(function() {
            var mp = window.map;
            if (!mp) return;
            mp.eachLayer(function(layer) {
                if (layer && layer.options && layer.options.draggable && !layer.dragBoundOk) {
                    layer.dragBoundOk = true;
                    layer.on('dragend', function(ev) {
                        var mk = ev.target;
                        var pos = mk.getLatLng();
                        mk.fire('click', {latlng: pos, sourceTarget: mk, target: mk});
                    });
                }
            });
        }, 120);
        {% endmacro %}
        """
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_weather(lat: float, lon: float) -> dict:
    return fetch_live_weather(lat, lon)


_CLICK_MODES = ("Sadece Gezin", "Tarla Ekle", "Ev Seç")
_COV_VIEW_MODES = (
    "Ev Kapsaması",
    "Tarla/Röle Kapsaması",
    "İkisi Birlikte (Kesişim Vurgulu + Kesikli Dış Sınır)",
)
_SEASON_OPTS = (
    "Takvim & Uydu Otomatik (Güncel)",
    "İlkbahar / Boş Tarla (0 m)",
    "Yaz Tepe Boy (2 m Mısır / Ayçiçeği)",
    "Özel Manuel Ayar",
)
_GW_GAIN_OPTS = tuple(GW_ANTENNA_OPTIONS.keys())
_NODE_GAIN_OPTS = tuple(NODE_ANTENNA_OPTIONS.keys())
_PACKET_INTERVAL_OPTS: dict[float, str] = {
    0.5: "30 sn (0.5 dk — Yoğun Test)",
    1.0: "1 dk",
    2.0: "2 dk",
    5.0: "5 dk",
    10.0: "10 dk",
    15.0: "15 dk",
    30.0: "30 dk",
    60.0: "60 dk (1 Saat — Makale)",
}


def _clear_node_widget_keys() -> None:
    """Düğüm listesi değiştiğinde veya profil yüklendiğinde eski düğüm widget anahtarlarını temizler."""
    prefixes = ("rel_", "hnode_", "gnode_", "nname_")
    for k in list(st.session_state.keys()):
        if str(k).startswith(prefixes):
            del st.session_state[k]


def _normalize_node_dict(
    raw_node: dict[str, Any],
    fallback_id: int,
    default_h_node_m: float = 2.5,
    default_g_node_dbi: int = 2,
) -> dict[str, Any]:
    nid = int(raw_node.get("id", fallback_id))
    h_val = round(get_node_h_m(raw_node, default_h_node_m), 1)
    g_raw = int(round(get_node_g_dbi(raw_node, float(default_g_node_dbi))))
    g_val = g_raw if g_raw in _NODE_GAIN_OPTS else (default_g_node_dbi if default_g_node_dbi in _NODE_GAIN_OPTS else 2)
    return {
        "id": nid,
        "name": str(raw_node.get("name", f"Tarla {nid}")).strip() or f"Tarla {nid}",
        "lat": float(raw_node["lat"]),
        "lon": float(raw_node["lon"]),
        "is_relay": bool(raw_node.get("is_relay", False)),
        "h_node_m": h_val,
        "g_node_dbi": g_val,
    }


def _seed_node_widget_keys(nodes: list[dict[str, Any]]) -> None:
    """Her düğümün ad, röle, h_node ve kazanç widget anahtarlarını session_state'e yazar."""
    for nd in nodes:
        nid = int(nd["id"])
        st.session_state[f"nname_{nid}"] = str(nd.get("name", f"Tarla {nid}"))
        st.session_state[f"rel_{nid}"] = bool(nd.get("is_relay", False))
        st.session_state[f"hnode_{nid}"] = float(get_node_h_m(nd, 2.5))
        g_nd = int(round(get_node_g_dbi(nd, 2.0)))
        st.session_state[f"gnode_{nid}"] = g_nd if g_nd in _NODE_GAIN_OPTS else 2


def _sync_nodes_from_widgets() -> None:
    """Düğüm widget'larındaki değişiklikleri st.session_state.nodes listesine güvenli senkronize eder."""
    default_h = float(st.session_state.get("w_h_node_m", 2.5))
    default_g = int(st.session_state.get("w_g_node_dbi", 2))
    for nd in st.session_state.get("nodes", []):
        nid = int(nd["id"])
        if f"nname_{nid}" in st.session_state:
            cleaned = str(st.session_state[f"nname_{nid}"]).strip()
            if cleaned:
                nd["name"] = cleaned
        if f"rel_{nid}" in st.session_state:
            nd["is_relay"] = bool(st.session_state[f"rel_{nid}"])
        if f"hnode_{nid}" in st.session_state:
            nd["h_node_m"] = round(float(np.clip(float(st.session_state[f"hnode_{nid}"]), 0.5, MAX_ANTENNA_HEIGHT_M)), 1)
        else:
            nd["h_node_m"] = get_node_h_m(nd, default_h)
        if f"gnode_{nid}" in st.session_state:
            gv = int(round(float(st.session_state[f"gnode_{nid}"])))
            nd["g_node_dbi"] = gv if gv in _NODE_GAIN_OPTS else default_g
        else:
            nd["g_node_dbi"] = int(round(get_node_g_dbi(nd, float(default_g))))


def _on_apply_default_antenna_to_all_nodes() -> None:
    """Varsayılan tarla anten yüksekliği ve kazancını mevcut tüm düğümlere uygular."""
    target_h = round(float(np.clip(float(st.session_state.get("w_h_node_m", 2.5)), 0.5, MAX_ANTENNA_HEIGHT_M)), 1)
    target_g = int(st.session_state.get("w_g_node_dbi", 2))
    for nd in st.session_state.get("nodes", []):
        nd["h_node_m"] = target_h
        nd["g_node_dbi"] = target_g
    _seed_node_widget_keys(st.session_state.get("nodes", []))


def _on_delete_node_click(node_id: int) -> None:
    """Düğümü callback içinde güvenli siler (ekstra st.rerun çakışması yaratmaz)."""
    _sync_nodes_from_widgets()
    st.session_state.nodes = [n for n in st.session_state.get("nodes", []) if int(n["id"]) != int(node_id)]
    _clear_node_widget_keys()
    _seed_node_widget_keys(st.session_state.nodes)
    st.session_state.overpass_info = None


def _apply_profile_to_state(prof: dict[str, Any]) -> None:
    """Seçilen JSON saha profilini tüm session_state ve widget anahtarlarına geriye dönük uyumlu uygular."""
    gw = prof.get("gateway") or {"name": "Ana Ev / Ağ Geçidi", "lat": 41.2150, "lon": 27.5150}
    prof_h_gw = float(np.clip(float(prof.get("h_gw_m", 7.0)), 2.0, MAX_ANTENNA_HEIGHT_M))
    g_gw = int(round(float(prof.get("g_gw_dbi", 3))))
    prof_g_gw = g_gw if g_gw in _GW_GAIN_OPTS else 3

    prof_h_node = float(np.clip(float(prof.get("h_node_m", 2.5)), 0.5, MAX_ANTENNA_HEIGHT_M))
    g_nd = int(round(float(prof.get("g_node_dbi", 2))))
    prof_g_node = g_nd if g_nd in _NODE_GAIN_OPTS else 2

    raw_nodes = prof.get("nodes") or []
    nodes = [
        _normalize_node_dict(dict(n), idx, default_h_node_m=prof_h_node, default_g_node_dbi=prof_g_node)
        for idx, n in enumerate(raw_nodes, start=1)
        if isinstance(n, dict) and "lat" in n and "lon" in n
    ]

    prof_name = str(prof.get("name", "Kendi Arazim"))
    st.session_state.active_profile_name = prof_name
    st.session_state.w_profile_select = prof_name
    _clear_node_widget_keys()

    st.session_state.gateway = {
        "name": str(gw.get("name", "Ana Ev / Ağ Geçidi")),
        "lat": float(gw["lat"]),
        "lon": float(gw["lon"]),
    }
    st.session_state.nodes = nodes
    _seed_node_widget_keys(nodes)

    st.session_state.map_center = list(
        prof.get("map_center") or [st.session_state.gateway["lat"], st.session_state.gateway["lon"]]
    )
    st.session_state.map_zoom = int(prof.get("map_zoom", 14))
    basemap_val = str(prof.get("map_basemap", "Esri Uydu"))
    st.session_state.map_basemap = (
        basemap_val if basemap_val in ("Esri Uydu", "OpenStreetMap (Sokak)") else "Esri Uydu"
    )
    cmode = str(prof.get("click_mode", "Sadece Gezin"))
    st.session_state.click_mode = cmode if cmode in _CLICK_MODES else "Sadece Gezin"
    cvmode = str(prof.get("cov_view_mode", "Ev Kapsaması"))
    st.session_state.cov_view_mode = cvmode if cvmode in _COV_VIEW_MODES else "Ev Kapsaması"
    st.session_state.w_show_heatmap = bool(prof.get("show_heatmap", True))
    saved_fcov = prof.get("field_cov_node")
    node_ids = [n["id"] for n in nodes]
    if saved_fcov is not None and int(saved_fcov) in node_ids:
        st.session_state.field_cov_node = int(saved_fcov)
    elif node_ids:
        st.session_state.field_cov_node = node_ids[0]

    mod_keys = list(MODULE_PROFILES.keys())
    mkey = str(prof.get("module_key", ""))
    if mkey not in mod_keys:
        tx_p = float(prof.get("tx_power_dbm", 14.0))
        mkey = "E32_30DBM" if tx_p >= 27.0 else ("E32_20DBM" if tx_p >= 18.0 else "E32_14DBM")
    st.session_state.w_module_key = mkey
    st.session_state.w_h_gw_m = prof_h_gw
    st.session_state.w_g_gw_dbi = prof_g_gw
    st.session_state.w_h_node_m = prof_h_node
    st.session_state.w_g_node_dbi = prof_g_node

    crop_keys = list(CROP_PROFILES_TR.keys())
    ccode = str(prof.get("crop_code", "AYCICEGI"))
    st.session_state.w_crop_code = ccode if ccode in crop_keys else "AUTO"

    smode = str(prof.get("season_mode", _SEASON_OPTS[0]))
    st.session_state.w_season_mode = smode if smode in _SEASON_OPTS else _SEASON_OPTS[0]
    st.session_state.last_season_mode = st.session_state.w_season_mode

    manual_date_flag = bool(prof.get("analysis_date_manual_override", False))
    adate_raw = prof.get("analysis_date")
    if st.session_state.w_season_mode == "Takvim & Uydu Otomatik (Güncel)" and not manual_date_flag:
        adate = datetime.date.today()
    else:
        try:
            adate = datetime.date.fromisoformat(str(adate_raw)[:10]) if adate_raw else datetime.date.today()
        except Exception:
            adate = datetime.date.today()
    st.session_state.w_analysis_date = adate
    st.session_state.analysis_date_manual_override = manual_date_flag

    clutter_val = int(max(0, min(100, round(float(prof.get("clutter_pct", 20)) / 5.0) * 5)))
    st.session_state.clutter_pct = clutter_val
    st.session_state.w_clutter_pct = clutter_val
    st.session_state.w_use_per_link_clutter = bool(prof.get("use_per_link_clutter", False))
    st.session_state.w_crop_height_m = float(max(0.0, min(2.5, float(prof.get("crop_height_m", 0.0)))))
    is_urban_prof = st.session_state.w_crop_code == "SEHIR"
    raw_bh = float(prof.get("building_height_m", 9.6 if is_urban_prof else 0.0))
    st.session_state.w_building_height_m = float(np.clip(raw_bh, 0.0, 45.0))
    if st.session_state.w_season_mode == "Takvim & Uydu Otomatik (Güncel)" and "crop_height_m" not in prof:
        _sync_auto_phenology_for_date(adate)

    sigma_raw = float(prof.get("shadowing_sigma_db", 4.0))
    st.session_state.w_shadowing_sigma_db = sigma_raw if sigma_raw in SHADOWING_SIGMA_OPTIONS else 4.0
    mc_raw = int(prof.get("mc_trials", 1000))
    st.session_state.w_mc_trials = mc_raw if mc_raw in MONTE_CARLO_OPTIONS else 1000
    tm_raw = float(prof.get("target_margin_db", 10.0))
    st.session_state.w_target_margin_db = tm_raw if tm_raw in TARGET_MARGIN_OPTIONS else 10.0
    pi_raw = float(prof.get("packet_interval_min", 60.0))
    st.session_state.w_packet_interval_min = pi_raw if pi_raw in _PACKET_INTERVAL_OPTS else 60.0
    aa_raw = int(prof.get("alarm_attempts", 1))
    st.session_state.w_alarm_attempts = aa_raw if aa_raw in (1, 2, 3) else 1

    st.session_state.w_offline_mode = bool(prof.get("offline_mode", False))
    st.session_state.w_manual_delta_h = float(prof.get("manual_delta_h", 0.0))
    st.session_state.w_use_weather = bool(prof.get("use_weather", True))
    st.session_state.w_failover_mode = bool(prof.get("failover_mode", False))
    st.session_state.p2p_mode = bool(prof.get("p2p_mode", False))
    st.session_state.blank_awaiting_home = False
    st.session_state.parcel_data = prof.get("parcel_data")
    st.session_state.overpass_info = None
    st.session_state.sentinel_info = None
    st.session_state.export_result = None


def _collect_state_to_profile(name: str, description: str = "") -> dict[str, Any]:
    """Mevcut tüm uygulama ve düğüm ayarlarını eksiksiz JSON profil sözlüğüne toplar."""
    _sync_nodes_from_widgets()
    mkey = str(st.session_state.get("w_module_key", "E32_14DBM"))
    mod_meta = MODULE_PROFILES.get(mkey, MODULE_PROFILES["E32_14DBM"])
    default_h_nd = float(st.session_state.get("w_h_node_m", 2.5))
    default_g_nd = int(st.session_state.get("w_g_node_dbi", 2))
    serialized_nodes = [
        _normalize_node_dict(dict(n), idx, default_h_node_m=default_h_nd, default_g_node_dbi=default_g_nd)
        for idx, n in enumerate(st.session_state.get("nodes", []), start=1)
    ]
    return {
        "name": name.strip(),
        "description": description,
        "gateway": dict(st.session_state.gateway),
        "nodes": serialized_nodes,
        "module_key": mkey,
        "tx_power_dbm": float(mod_meta["tx_power_dbm"]),
        "etsi_legal": bool(mod_meta["etsi_legal"]),
        "h_gw_m": float(st.session_state.get("w_h_gw_m", 7.0)),
        "g_gw_dbi": int(st.session_state.get("w_g_gw_dbi", 3)),
        "h_node_m": default_h_nd,
        "g_node_dbi": default_g_nd,
        "crop_code": st.session_state.get("w_crop_code", "AYCICEGI"),
        "season_mode": st.session_state.get("w_season_mode", "Takvim & Uydu Otomatik (Güncel)"),
        "analysis_date": (
            st.session_state.w_analysis_date.isoformat()
            if isinstance(st.session_state.get("w_analysis_date"), datetime.date)
            else str(st.session_state.get("w_analysis_date", datetime.date.today().isoformat()))
        ),
        "analysis_date_manual_override": bool(st.session_state.get("analysis_date_manual_override", False)),
        "clutter_pct": int(st.session_state.get("w_clutter_pct", st.session_state.get("clutter_pct", 20))),
        "crop_height_m": float(st.session_state.get("w_crop_height_m", 0.0)),
        "building_height_m": float(st.session_state.get("w_building_height_m", 0.0)),
        "shadowing_sigma_db": float(st.session_state.get("w_shadowing_sigma_db", 4.0)),
        "mc_trials": int(st.session_state.get("w_mc_trials", 1000)),
        "target_margin_db": float(st.session_state.get("w_target_margin_db", 10.0)),
        "packet_interval_min": float(st.session_state.get("w_packet_interval_min", 60.0)),
        "alarm_attempts": int(st.session_state.get("w_alarm_attempts", 1)),
        "offline_mode": bool(st.session_state.get("w_offline_mode", False)),
        "manual_delta_h": float(st.session_state.get("w_manual_delta_h", 0.0)),
        "use_weather": bool(st.session_state.get("w_use_weather", True)),
        "failover_mode": bool(st.session_state.get("w_failover_mode", False)),
        "p2p_mode": bool(st.session_state.get("p2p_mode", False)),
        "parcel_data": st.session_state.get("parcel_data"),
        "map_center": list(
            st.session_state.get("map_center", [st.session_state.gateway["lat"], st.session_state.gateway["lon"]])
        ),
        "map_zoom": int(st.session_state.get("map_zoom", 14)),
        "map_basemap": st.session_state.get("map_basemap", "Esri Uydu"),
        "click_mode": st.session_state.get("click_mode", "Sadece Gezin"),
        "cov_view_mode": st.session_state.get("cov_view_mode", "Ev Kapsaması"),
        "show_heatmap": bool(st.session_state.get("w_show_heatmap", True)),
        "field_cov_node": st.session_state.get("field_cov_node"),
    }


def _sync_auto_phenology_for_date(target_date: datetime.date) -> None:
    """Otomatik takvim modunda seçili tarihe göre önerilen yoğunluk ve ürün boyunu günceller (Overpass çöktüyse %20'ye zorlamaz)."""
    gw = st.session_state.get("gateway") or {"lat": 41.2150, "lon": 27.5150}
    ov_info = st.session_state.get("overpass_info")
    pheno_now = estimate_daily_crop_and_season(
        gw["lat"],
        gw["lon"],
        target_date=target_date,
        crop_code=st.session_state.get("w_crop_code", "AYCICEGI"),
        sentinel_info=st.session_state.get("sentinel_info"),
        overpass_info=ov_info,
    )
    if not pheno_now.get("overpass_failed"):
        rec_clutter = int(pheno_now["recommended_clutter_pct"])
        st.session_state.clutter_pct = rec_clutter
        st.session_state.w_clutter_pct = rec_clutter
    st.session_state.w_crop_height_m = float(pheno_now["crop_height_m"])
    if st.session_state.get("w_crop_code") == "SEHIR" and pheno_now.get("est_building_height_m", 0.0) > 0:
        st.session_state.w_building_height_m = float(pheno_now["est_building_height_m"])


def _on_today_btn_click() -> None:
    """Analiz tarihini bugüne döndürür (widget çizilmeden önce çalışır)."""
    today = datetime.date.today()
    st.session_state.w_analysis_date = today
    st.session_state.analysis_date_manual_override = False
    if st.session_state.get("w_season_mode") == "Takvim & Uydu Otomatik (Güncel)":
        _sync_auto_phenology_for_date(today)


def _on_analysis_date_change() -> None:
    """Kullanıcı takvim tarihini elle değiştirdiğinde seçimini korur ve otomatik moddaysa fenolojiyi günceller."""
    st.session_state.analysis_date_manual_override = True
    picked_dt = st.session_state.get("w_analysis_date")
    if (
        st.session_state.get("w_season_mode") == "Takvim & Uydu Otomatik (Güncel)"
        and isinstance(picked_dt, datetime.date)
    ):
        _sync_auto_phenology_for_date(picked_dt)


def _on_crop_code_change() -> None:
    """Mahsül / Şehir modu değiştiğinde ürün boyu, bina boyu ve gölgeleme ayarlarını senkronize eder."""
    picked_crop = st.session_state.get("w_crop_code", "AYCICEGI")
    if picked_crop == "SEHIR":
        st.session_state.w_crop_height_m = 0.0
        ov = st.session_state.get("overpass_info")
        est_bh = float(ov["est_building_height_m"]) if (ov and ov.get("ok") and ov.get("est_building_height_m")) else 9.6
        if float(st.session_state.get("w_building_height_m", 0.0)) <= 0.1:
            st.session_state.w_building_height_m = est_bh
        if float(st.session_state.get("w_shadowing_sigma_db", 4.0)) <= 4.0:
            st.session_state.w_shadowing_sigma_db = 8.0
    else:
        st.session_state.w_building_height_m = 0.0
    if st.session_state.get("w_season_mode") == "Takvim & Uydu Otomatik (Güncel)":
        cur_dt = st.session_state.get("w_analysis_date")
        if not isinstance(cur_dt, datetime.date):
            cur_dt = datetime.date.today()
            st.session_state.w_analysis_date = cur_dt
        _sync_auto_phenology_for_date(cur_dt)


def _on_clutter_guide_select() -> None:
    """Tahmini Yoğunluk Rehberi seçildiğinde manuel yoğunluk kaydırıcısını anında günceller."""
    label = st.session_state.get("w_clutter_guide_pick", "")
    preset_map = dict(CLUTTER_GUIDE_PRESETS_TR)
    picked_val = preset_map.get(label)
    if picked_val is not None:
        st.session_state.w_clutter_pct = int(picked_val)
        st.session_state.clutter_pct = int(picked_val)
        if st.session_state.get("w_season_mode") != "Özel Manuel Ayar":
            st.session_state.w_season_mode = "Özel Manuel Ayar"
            st.session_state.last_season_mode = "Özel Manuel Ayar"
        st.session_state.w_clutter_guide_pick = CLUTTER_GUIDE_PRESETS_TR[0][0]


def _on_season_mode_change() -> None:
    """Mevsim modu değiştiğinde tarih, yoğunluk ve ürün boyunu widget'lar çizilmeden önce günceller."""
    season_mode = st.session_state.get("w_season_mode", "Takvim & Uydu Otomatik (Güncel)")
    st.session_state.last_season_mode = season_mode
    if season_mode == "Takvim & Uydu Otomatik (Güncel)":
        today = datetime.date.today()
        st.session_state.w_analysis_date = today
        st.session_state.analysis_date_manual_override = False
        _sync_auto_phenology_for_date(today)
    elif season_mode == "İlkbahar / Boş Tarla (0 m)":
        st.session_state.w_clutter_pct = min(int(st.session_state.get("w_clutter_pct", 20)), 20)
        st.session_state.clutter_pct = st.session_state.w_clutter_pct
        st.session_state.w_crop_height_m = 0.0
    elif season_mode == "Yaz Tepe Boy (2 m Mısır / Ayçiçeği)":
        st.session_state.w_clutter_pct = max(int(st.session_state.get("w_clutter_pct", 40)), 40)
        st.session_state.clutter_pct = st.session_state.w_clutter_pct
        st.session_state.w_crop_height_m = 2.0


def _execute_profile_action(action_type: str, target_name: str = "") -> None:
    """Profil seçme/kaydetme/silme/yeni oluşturma işlemlerini widget'lar çizilmeden önce uygular."""
    if action_type == "select":
        picked = target_name.strip()
        if picked and picked != st.session_state.get("active_profile_name"):
            loaded_prof = load_profile(picked)
            if loaded_prof is not None:
                _apply_profile_to_state(loaded_prof)
                st.session_state.profile_feedback = ("success", f"'{loaded_prof['name']}' profili yüklendi.")
    elif action_type == "save":
        active_name = str(st.session_state.get("active_profile_name", "Kendi Arazim")).strip() or "Kendi Arazim"
        cur_meta = load_profile(active_name) or {}
        prof_payload = _collect_state_to_profile(
            active_name,
            description=str(cur_meta.get("description", "")),
        )
        save_profile(prof_payload)
        st.session_state.active_profile_name = prof_payload["name"]
        st.session_state.w_profile_select = prof_payload["name"]
        st.session_state.profile_feedback = ("success", f"'{prof_payload['name']}' profili kaydedildi.")
    elif action_type == "delete":
        all_profs = list_profiles()
        prof_names = [p["name"] for p in all_profs]
        if len(prof_names) <= 1:
            st.session_state.profile_feedback = ("warning", "Son kalan profil silinemez; önce yeni bir profil oluşturun.")
            return
        del_name = str(st.session_state.get("active_profile_name", "")).strip()
        delete_profile(del_name)
        rem_profiles = list_profiles()
        if rem_profiles:
            _apply_profile_to_state(rem_profiles[0])
        st.session_state.profile_feedback = ("info", f"'{del_name}' profili silindi.")
    elif action_type == "create":
        clean_new = target_name.strip()
        if not clean_new:
            st.session_state.profile_feedback = ("warning", "Lütfen yeni profil için bir ad girin.")
            return
        gw_lat = float((st.session_state.get("gateway") or {}).get("lat", 41.2150))
        gw_lon = float((st.session_state.get("gateway") or {}).get("lon", 27.5150))
        prof_payload = {
            "name": clean_new,
            "description": "Kullanıcı tarafından oluşturulan boş saha profili.",
            "gateway": {"name": "Ana Ev / Ağ Geçidi", "lat": gw_lat, "lon": gw_lon},
            "nodes": [],
            "module_key": "E32_14DBM",
            "h_gw_m": 7.0,
            "g_gw_dbi": 3,
            "h_node_m": 2.5,
            "g_node_dbi": 2,
            "crop_code": "AYCICEGI",
            "season_mode": "Takvim & Uydu Otomatik (Güncel)",
            "analysis_date": datetime.date.today().isoformat(),
            "analysis_date_manual_override": False,
            "clutter_pct": 20,
            "crop_height_m": 0.0,
            "building_height_m": 0.0,
            "offline_mode": False,
            "manual_delta_h": 0.0,
            "use_weather": True,
            "failover_mode": False,
            "p2p_mode": False,
            "parcel_data": None,
            "map_center": [gw_lat, gw_lon],
            "map_zoom": 14,
            "map_basemap": st.session_state.get("map_basemap", "Esri Uydu"),
            "click_mode": "Tarla Ekle",
            "cov_view_mode": "Ev Kapsaması",
            "show_heatmap": True,
        }
        save_profile(prof_payload)
        loaded_new = load_profile(clean_new) or prof_payload
        _apply_profile_to_state(loaded_new)
        st.session_state.blank_awaiting_home = True
        st.session_state.new_prof_name_box = ""
        st.session_state.profile_feedback = (
            "success",
            f"'{loaded_new['name']}' boş saha profili oluşturuldu. Haritada 1. tıklama Ana Ev, sonraki tıklamalar tarla/röle olarak eklenir.",
        )


    elif action_type == "load_dict":
        payload = st.session_state.pop("_pending_loaded_json_dict", None)
        if isinstance(payload, dict) and "gateway" in payload:
            merged = dict(payload)
            merged.setdefault("name", st.session_state.get("active_profile_name", "Kendi Arazim"))
            if isinstance(merged.get("nodes"), list):
                merged["nodes"] = merged["nodes"][:10]
            _apply_profile_to_state(merged)
            st.session_state.profile_feedback = ("success", "Senaryo JSON dosyası tüm ayarlarıyla yüklendi.")


def _process_pending_profile_action() -> None:
    pending = st.session_state.get("pending_profile_action")
    if isinstance(pending, dict) and pending.get("type"):
        st.session_state.pending_profile_action = None
        _execute_profile_action(str(pending["type"]), str(pending.get("name", "")))


def _on_profile_select_change() -> None:
    _execute_profile_action("select", str(st.session_state.get("w_profile_select", "")))


def _on_profile_save_click() -> None:
    _execute_profile_action("save")


def _on_profile_delete_click() -> None:
    _execute_profile_action("delete")


def _on_profile_create_click() -> None:
    _execute_profile_action("create", str(st.session_state.get("new_prof_name_box", "")))


def _init_session_state() -> None:
    ensure_default_profiles()
    if "gateway" not in st.session_state:
        default_prof = load_profile("Kendi Arazim")
        if default_prof is None:
            profs = list_profiles()
            default_prof = profs[0] if profs else None
        if default_prof is not None:
            _apply_profile_to_state(default_prof)
            st.session_state.w_season_mode = "Takvim & Uydu Otomatik (Güncel)"
            st.session_state.last_season_mode = "Takvim & Uydu Otomatik (Güncel)"
            st.session_state.w_analysis_date = datetime.date.today()
            st.session_state.analysis_date_manual_override = False
            _sync_auto_phenology_for_date(st.session_state.w_analysis_date)
        else:
            st.session_state.active_profile_name = "Kendi Arazim"
            st.session_state.w_profile_select = "Kendi Arazim"
            st.session_state.gateway = {
                "name": "Ana Ev / Ağ Geçidi",
                "lat": 41.2150,
                "lon": 27.5150,
            }
            st.session_state.nodes = []
            st.session_state.map_center = [41.2150, 27.5150]
            st.session_state.map_zoom = 14
            st.session_state.map_basemap = "Esri Uydu"
    if "elevation_cache" not in st.session_state:
        st.session_state.elevation_cache = {}
    if "last_map_click" not in st.session_state:
        st.session_state.last_map_click = None
    if "last_obj_drag" not in st.session_state:
        st.session_state.last_obj_drag = None
    if "clutter_pct" not in st.session_state:
        st.session_state.clutter_pct = 20
    if "overpass_info" not in st.session_state:
        st.session_state.overpass_info = None
    if "sentinel_info" not in st.session_state:
        st.session_state.sentinel_info = None
    if "search_results" not in st.session_state:
        st.session_state.search_results = []
    if "export_result" not in st.session_state:
        st.session_state.export_result = None
    if "fx_info" not in st.session_state:
        st.session_state.fx_info = get_cached_fx_info()
    if "use_live_fx" not in st.session_state:
        st.session_state.use_live_fx = False
    if "bom_price_overrides" not in st.session_state:
        st.session_state.bom_price_overrides = {}
    if "bom_qty_overrides" not in st.session_state:
        st.session_state.bom_qty_overrides = {}
    if "bom_editor_ver" not in st.session_state:
        st.session_state.bom_editor_ver = 0
    if "parcel_data" not in st.session_state:
        st.session_state.parcel_data = None
    if "map_basemap" not in st.session_state:
        st.session_state.map_basemap = "Esri Uydu"
    if "click_mode" not in st.session_state:
        st.session_state.click_mode = "Sadece Gezin"
    if "cov_view_mode" not in st.session_state:
        st.session_state.cov_view_mode = "Ev Kapsaması"
    if "w_show_heatmap" not in st.session_state:
        st.session_state.w_show_heatmap = True
    if "profile_feedback" not in st.session_state:
        st.session_state.profile_feedback = None
    if "pending_profile_action" not in st.session_state:
        st.session_state.pending_profile_action = None
    if "analysis_date_manual_override" not in st.session_state:
        st.session_state.analysis_date_manual_override = False
    if "blank_awaiting_home" not in st.session_state:
        st.session_state.blank_awaiting_home = False
    if "p2p_mode" not in st.session_state:
        st.session_state.p2p_mode = False
    if "last_uploaded_json_sig" not in st.session_state:
        st.session_state.last_uploaded_json_sig = None
    _widget_defaults = {
        "w_profile_select": st.session_state.get("active_profile_name", "Kendi Arazim"),
        "new_prof_name_box": "",
        "w_module_key": "E32_14DBM",
        "w_h_gw_m": 7.0,
        "w_g_gw_dbi": 3,
        "w_h_node_m": 2.5,
        "w_g_node_dbi": 2,
        "w_cable_loss_db": 2.0,
        "w_enable_two_ray": False,
        "w_analysis_date": datetime.date.today(),
        "w_crop_code": "AYCICEGI",
        "w_season_mode": "Takvim & Uydu Otomatik (Güncel)",
        "last_season_mode": "Takvim & Uydu Otomatik (Güncel)",
        "w_clutter_pct": 20,
        "w_use_per_link_clutter": False,
        "w_clutter_guide_pick": CLUTTER_GUIDE_PRESETS_TR[0][0],
        "w_crop_height_m": 0.0,
        "w_building_height_m": 0.0,
        "w_shadowing_sigma_db": 4.0,
        "w_mc_trials": 1000,
        "w_target_margin_db": 10.0,
        "w_packet_interval_min": 60.0,
        "w_alarm_attempts": 1,
        "w_offline_mode": False,
        "w_manual_delta_h": 0.0,
        "w_failover_mode": False,
        "w_use_weather": True,
    }
    for _k, _v in _widget_defaults.items():
        if _k not in st.session_state:
            st.session_state[_k] = _v



def _build_folium_map(
    gateway: dict[str, Any],
    network_result: dict[str, Any],
    params: dict[str, Any],
    show_heatmap: bool,
    cov_view_mode: str,
    field_node: dict[str, Any] | None,
    sentinel_info: dict[str, Any] | None,
    parcel_data: dict[str, Any] | None = None,
    basemap: str = "Esri Uydu",
) -> folium.Map:
    m = folium.Map(
        location=st.session_state.map_center,
        zoom_start=st.session_state.map_zoom,
        tiles=None,
        control_scale=True,
    )
    use_sat = basemap != "OpenStreetMap (Sokak)"
    # Aktif altlık katmanı en son eklenir ve show=True olur; böylece rerun'da sıfırlanmaz.
    if use_sat:
        folium.TileLayer(
            "OpenStreetMap",
            name="OpenStreetMap (Sokak)",
            overlay=False,
            control=True,
            show=False,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Esri Uydu Görüntüsü (Yüksek Çözünürlük)",
            overlay=False,
            control=True,
            show=True,
        ).add_to(m)
    else:
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Esri Uydu Görüntüsü (Yüksek Çözünürlük)",
            overlay=False,
            control=True,
            show=False,
        ).add_to(m)
        folium.TileLayer(
            "OpenStreetMap",
            name="OpenStreetMap (Sokak)",
            overlay=False,
            control=True,
            show=True,
        ).add_to(m)

    if sentinel_info and sentinel_info.get("ok"):
        folium.TileLayer(
            tiles=sentinel_info["visual_tile_url"],
            attr="Copernicus Sentinel-2 L2A (Planetary Computer)",
            name=f"Sentinel-2 Güncel Uydu ({sentinel_info['date']})",
            overlay=True,
            control=True,
            show=False,
            opacity=0.88,
        ).add_to(m)
        folium.TileLayer(
            tiles=sentinel_info["ndvi_tile_url"],
            attr="Copernicus Sentinel-2 L2A NDVI",
            name=f"Sentinel-2 Canlı NDVI Bitki Örtüsü ({sentinel_info['date']})",
            overlay=True,
            control=True,
            show=False,
            opacity=0.68,
        ).add_to(m)

    mod = MODULE_PROFILES[params["module_key"]]
    max_dist = min(8000.0, max([1900.0] + [r["dist_m"] * 1.25 for r in network_result["nodes"]]))
    ecache = st.session_state.elevation_cache
    if show_heatmap:
        want_home = cov_view_mode == "Ev Kapsaması" or (field_node is None)
        want_field = cov_view_mode == "Tarla/Röle Kapsaması" and field_node is not None
        want_both = cov_view_mode.startswith("İkisi Birlikte") and field_node is not None

        if want_home:
            cov = compute_radial_coverage(
                gateway["lat"], gateway["lon"], params["h_gw_m"], params["h_node_m"],
                mod["tx_power_dbm"] + params["g_gw_dbi"], params["g_node_dbi"], params, max_dist, ecache,
            )
            rgba, bounds = build_coverage_png(cov, "home")
            grp = folium.FeatureGroup(name="Ev Kapsaması (Gerçek Arazi RSSI)", show=True)
            folium.raster_layers.ImageOverlay(image=rgba, bounds=bounds, opacity=0.62, interactive=False).add_to(grp)
            folium.PolyLine(
                coverage_boundary(cov), color="#15803D", weight=1.5, dash_array="5, 5", opacity=0.9,
                tooltip="Ev dış kapsama sınırı (-126 dBm)",
            ).add_to(grp)
            grp.add_to(m)
        elif want_field and field_node is not None:
            fn_h = float(field_node.get("h_node_m", params["h_node_m"]))
            fn_g = float(field_node.get("g_node_dbi", params["g_node_dbi"]))
            covf = compute_radial_coverage(
                field_node["lat"], field_node["lon"], fn_h, params["h_gw_m"],
                mod["tx_power_dbm"] + fn_g, params["g_gw_dbi"], params,
                min(max_dist, 4000.0), ecache,
            )
            rgbaf, boundsf = build_coverage_png(covf, "field")
            grpf = folium.FeatureGroup(name=f"Tarla / Röle Kapsaması ({field_node['name']})", show=True)
            folium.raster_layers.ImageOverlay(image=rgbaf, bounds=boundsf, opacity=0.62, interactive=False).add_to(grpf)
            folium.PolyLine(
                coverage_boundary(covf), color="#1D4ED8", weight=1.8, dash_array="6, 6", opacity=0.95,
                tooltip=f"{field_node['name']} dış kapsama sınırı (-126 dBm)",
            ).add_to(grpf)
            grpf.add_to(m)
        elif want_both and field_node is not None:
            fn_h = float(field_node.get("h_node_m", params["h_node_m"]))
            fn_g = float(field_node.get("g_node_dbi", params["g_node_dbi"]))
            cov_h = compute_radial_coverage(
                gateway["lat"], gateway["lon"], params["h_gw_m"], fn_h,
                mod["tx_power_dbm"] + params["g_gw_dbi"], fn_g, params, max_dist, ecache,
            )
            cov_f = compute_radial_coverage(
                field_node["lat"], field_node["lon"], fn_h, params["h_gw_m"],
                mod["tx_power_dbm"] + fn_g, params["g_gw_dbi"], params,
                min(max_dist, 4000.0), ecache,
            )
            rgba_c, bounds_c = build_combined_coverage_png(cov_h, cov_f)
            grpc = folium.FeatureGroup(name=f"Ev + {field_node['name']} Birleşik Kapsama (Kesişim Vurgulu)", show=True)
            folium.raster_layers.ImageOverlay(image=rgba_c, bounds=bounds_c, opacity=0.64, interactive=False).add_to(grpc)
            folium.PolyLine(
                coverage_boundary(cov_h), color="#15803D", weight=1.8, dash_array="5, 5", opacity=0.95,
                tooltip="Ev dış kapsama sınırı (-126 dBm)",
            ).add_to(grpc)
            folium.PolyLine(
                coverage_boundary(cov_f), color="#1D4ED8", weight=2.0, dash_array="7, 5", opacity=0.95,
                tooltip=f"{field_node['name']} dış kapsama sınırı (-126 dBm)",
            ).add_to(grpc)
            grpc.add_to(m)

    if parcel_data and parcel_data.get("ok"):
        folium.GeoJson(
            parcel_data["geojson"],
            name="TKGM / Parsel Sınırı",
            style_function=lambda _feat: {
                "color": "#F59E0B",
                "weight": 3.0,
                "fillColor": "#FDE68A",
                "fillOpacity": 0.22,
            },
            tooltip=folium.GeoJsonTooltip(fields=["Ad"], aliases=["Parsel:"], sticky=True)
            if all("Ad" in f.get("properties", {}) for f in parcel_data["geojson"].get("features", []))
            else "TKGM / Parsel Sınırı",
        ).add_to(m)

    # Sürüklenebilir Ana Ev / Ağ Geçidi İşaretçisi
    folium.Marker(
        location=[gateway["lat"], gateway["lon"]],
        draggable=True,
        popup=folium.Popup(
            f"<b>{gateway['name']}</b><br>Merkez (0 m) — Haritada sürükleyerek taşıyabilirsiniz.<br>"
            f"Anten: {params['h_gw_m']:.1f} m / {params['g_gw_dbi']:.0f} dBi",
            max_width=250,
        ),
        tooltip="[EV] Ana Ev / Ağ Geçidi (Sürükleyerek Taşı)",
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
    ).add_to(m)

    node_map = {r["id"]: r for r in network_result["nodes"]}
    for r in network_result["nodes"]:
        rt = r["route"]
        if r["is_failed_relay"]:
            color_hex = "#DC2626"
            icon_color = "red"
        elif rt["active_pdr_pct"] >= 95.0 and rt["active_margin_db"] >= 10.0:
            color_hex = "#16A34A"
            icon_color = "green"
        elif rt["active_pdr_pct"] >= 90.0:
            color_hex = "#D97706"
            icon_color = "orange"
        else:
            color_hex = "#DC2626"
            icon_color = "red"

        popup_html = (
            f"<b>{r['name']}</b> (Sürüklenebilir)<br>"
            f"Anten: <b>{r.get('h_node_m', params['h_node_m']):.1f} m / {r.get('g_node_dbi', params['g_node_dbi']):.0f} dBi</b><br>"
            f"Mesafe: <b>{r['dist_m']:.1f} m</b> | Azimut: <b>{r['azimuth_deg']:.1f}° ({r['compass_tr']})</b><br>"
            f"Rota: {rt['route_type']}<br>"
            f"Aktif SF: SF{rt['active_sf']} | Marj: {rt['active_margin_db']:.1f} dB | PDR: %{rt['active_pdr_pct']:.1f}<br>"
            f"Fresnel: %{rt['active_fresnel_pct']:.1f} | Δh: {r['delta_h_m']:+.1f} m"
        )
        folium.Marker(
            location=[r["lat"], r["lon"]],
            draggable=True,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"[TARLA:{r['id']}] {r['name']} ({r['dist_m']:.0f} m, {r['azimuth_deg']:.0f}°)",
            icon=folium.Icon(color=icon_color, icon="wifi", prefix="fa"),
        ).add_to(m)

        if r["is_failed_relay"]:
            continue

        rid = rt["relay_id"]
        if rid is not None and rid in node_map:
            rel = node_map[rid]
            folium.PolyLine(
                locations=[[r["lat"], r["lon"]], [rel["lat"], rel["lon"]]],
                color="#0284C7",
                weight=3.2,
                opacity=0.9,
                tooltip=f"Çoklu Atlama: {r['name']} → {rel['name']}",
            ).add_to(m)
        else:
            folium.PolyLine(
                locations=[[gateway["lat"], gateway["lon"]], [r["lat"], r["lon"]]],
                color=color_hex,
                weight=2.8,
                dash_array="6, 6" if rt["active_pdr_pct"] < 95.0 else None,
                opacity=0.88,
                tooltip=f"Tek Atlama: Ev ↔ {r['name']} ({r['dist_m']:.0f} m)",
            ).add_to(m)

    DraggableMarkerSync().add_to(m)
    folium.LayerControl(collapsed=True, position="topright").add_to(m)
    return m


def _render_kpi_cards(summary: dict[str, Any], failover_report: dict[str, Any] | None) -> None:
    cols = st.columns(5)
    cards = [
        ("Tarla Düğümü", f"{summary['node_count']} Adet", "1–10 düğüm destekli"),
        ("Maks. Menzil & Azimut", f"{summary['max_dist_m']:.0f} m", f"Pusula: {summary['max_dist_az_deg']:.1f}°"),
        ("Min. Link Marjı", f"{summary['min_margin_db']:.1f} dB", "Hedef: ≥ 10.0 dB"),
        ("En Düşük / Ort. PDR", f"%{summary['min_pdr_pct']:.1f} / %{summary['avg_pdr_pct']:.1f}", "1000x Monte Carlo (σ=4 dB)"),
        ("Maks. Günlük Enerji", f"{summary['max_mah_day']:.1f} mAh", f"12V 7Ah Akü: %{summary['max_battery_pct']:.2f}/gün"),
    ]
    for col, (lbl, val, sub) in zip(cols, cards):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
            f'<div class="kpi-val">{val}</div><div class="kpi-sub">{sub}</div></div>',
            unsafe_allow_html=True,
        )
    if failover_report and failover_report.get("triggered"):
        st.warning(f"**Röle Arıza Testi (Failover):** {failover_report['message']}")


def _build_data_health_badge_html(
    dem_status: dict[str, Any],
    overpass_info: dict[str, Any] | None,
    sentinel_info: dict[str, Any] | None,
    weather_info: dict[str, Any],
    fx_info: dict[str, Any],
    offline_mode: bool,
) -> tuple[str, list[tuple[str, str, str]], bool]:
    """
    Sol üst Saha Profili yanındaki 5 noktalı veri kaynakları sağlık rozetini üretir:
    [1] Rakım (DEM), [2] OSM Arazi/Bina, [3] Sentinel-2 NDVI, [4] Canlı Hava, [5] USD/TRY Kuru.
    """
    color_hex = {"green": "#16A34A", "yellow": "#EAB308", "red": "#DC2626"}
    items: list[tuple[str, str, str]] = []

    # 1. Rakım (DEM)
    if offline_mode:
        items.append(("1. Rakım (DEM)", "yellow", "Manuel / Çevrimdışı Kot Modu aktif"))
    elif dem_status.get("synthetic_fallback") or not dem_status.get("ok", True):
        items.append(("1. Rakım (DEM)", "red", "3 DEM kaynağı da erişilemedi (Sentetik profil — 🔄 Yenile ile deneyin)"))
    elif dem_status.get("is_cached"):
        items.append(("1. Rakım (DEM)", "green", f"Gerçek DEM (Önbellek): {dem_status.get('source', '.geo_cache.json')}"))
    elif dem_status.get("is_live"):
        items.append(("1. Rakım (DEM)", "green", f"Canlı: {dem_status.get('source', 'Open-Meteo DEM')}"))
    else:
        items.append(("1. Rakım (DEM)", "yellow", f"Hazır: {dem_status.get('source', 'Beklemede')}"))

    # 2. OSM Arazi/Bina (Overpass)
    if overpass_info is None:
        items.append(("2. OSM Arazi/Bina", "yellow", "Henüz sorgulanmadı — 🔄 Yenile veya 'Uydu + Overpass Çek' ile güncelleyin"))
    elif not overpass_info.get("ok"):
        items.append(("2. OSM Arazi/Bina", "red", "Overpass erişilemedi — 🔄 Yenile ile deneyin veya Yoğunluk Rehberi seçin"))
    elif overpass_info.get("is_cached"):
        items.append(("2. OSM Arazi/Bina", "yellow", f"Önbellek (.geo_cache.json): %{overpass_info.get('clutter_pct')} yoğunluk"))
    else:
        items.append(("2. OSM Arazi/Bina", "green", f"Canlı ({overpass_info.get('endpoint', 'Overpass')}): %{overpass_info.get('clutter_pct')} yoğunluk"))

    # 3. Sentinel-2 NDVI
    if sentinel_info is None:
        items.append(("3. Sentinel-2 NDVI", "yellow", "Henüz sorgulanmadı — 🔄 Yenile veya 'Uydu + Overpass Çek' ile güncelleyin"))
    elif not sentinel_info.get("ok"):
        items.append(("3. Sentinel-2 NDVI", "red", "Sentinel-2 STAC erişilemedi — 🔄 Yenile ile tekrar deneyin"))
    elif sentinel_info.get("is_cached") or int(sentinel_info.get("days_ago", 0)) > 30:
        d_tr = sentinel_info.get("date_tr") or sentinel_info.get("date", "-")
        items.append(("3. Sentinel-2 NDVI", "yellow", f"Önbellek / Eski sahne ({d_tr}, {sentinel_info.get('days_ago', 0)} gün önce)"))
    else:
        d_tr = sentinel_info.get("date_tr") or sentinel_info.get("date", "-")
        items.append(("3. Sentinel-2 NDVI", "green", f"Canlı & Güncel ({d_tr}, {sentinel_info.get('days_ago', 0)} gün önce, bulut %{sentinel_info.get('cloud_pct', 0):.0f})"))

    # 4. Canlı Hava
    if not weather_info.get("ok"):
        items.append(("4. Canlı Hava", "red", "Open-Meteo hava servisine erişilemedi (Standart atmosfer — 🔄 Yenile)"))
    elif weather_info.get("is_cached"):
        wx_fresh = False
        wx_ts_str = str(weather_info.get("updated_at") or "").strip()
        if wx_ts_str:
            try:
                wx_dt = datetime.datetime.strptime(wx_ts_str, "%d.%m.%Y %H:%M")
                wx_fresh = (datetime.datetime.now() - wx_dt).total_seconds() <= 6 * 3600
            except Exception:
                wx_fresh = False
        if wx_fresh:
            items.append(("4. Canlı Hava", "green", f"Güncel Önbellek (<6 sa): {weather_info.get('temp_c', 15):.1f} °C, %{weather_info.get('rh_pct', 60):.0f} nem ({wx_ts_str})"))
        else:
            items.append(("4. Canlı Hava", "yellow", f"Önbellek hava verisi (>6 sa / eski): {weather_info.get('source', '')}"))
    else:
        items.append(("4. Canlı Hava", "green", f"Canlı: {weather_info.get('temp_c', 15):.1f} °C, %{weather_info.get('rh_pct', 60):.0f} nem"))

    # 5. USD/TRY Kuru
    if fx_info.get("is_live"):
        items.append(("5. USD/TRY Kuru", "green", f"Canlı Kur: 1 USD = {fx_info.get('rate', 50.0):.2f} TL ({fx_info.get('updated_at', '')})"))
    elif not fx_info.get("ok") and not fx_info.get("is_cached"):
        items.append(("5. USD/TRY Kuru", "red", "Kur servisine erişilemedi — 🔄 Yenile ile tekrar deneyin"))
    else:
        items.append(("5. USD/TRY Kuru", "yellow", f"Önbellek / Baz Kur: 1 USD = {fx_info.get('rate', 50.0):.2f} TL ({fx_info.get('source', '')})"))

    dots_html = []
    any_non_green = False
    for name_lbl, lvl, desc in items:
        if lvl != "green":
            any_non_green = True
        safe_tip = f"[{name_lbl}] {desc}".replace('"', "'")
        dots_html.append(
            f'<span class="health-dot" style="background:{color_hex[lvl]};" title="{safe_tip}"></span>'
        )
    all_tip = " &#10;".join(f"• {nm}: {ds}".replace('"', "'") for nm, _, ds in items)
    strip_html = (
        f'<div style="display:flex;align-items:center;justify-content:flex-end;margin-top:4px;">'
        f'<span class="health-strip" title="{all_tip}">'
        + "".join(dots_html)
        + "</span></div>"
    )
    return strip_html, items, any_non_green


def main() -> None:
    _init_session_state()
    _process_pending_profile_action()

    st.title("Elektrikli Çit Saha Planlama ve Simülasyon Platformu")
    st.caption(
        "Serbest/Rastgele/Referans saha kurulumu, sürüklenebilir Ana Ev & tarlalar, günlük takvim & bölgesel mahsül fenolojisi, "
        "güncel Sentinel-2 uydu/NDVI + Overpass arazi analizi ve IEEE 300 DPI çıktı dışa aktarıcısı"
    )

    # ------------------------------------------------------------------
    # ÜST KÖY ARAMA & HIZLI SENARYO ARAÇ ÇUBUĞU
    # ------------------------------------------------------------------
    with st.container(border=True):
        c_search, c_btn, c_badge = st.columns([3.8, 1.4, 1.55], vertical_alignment="center")
        search_q = c_search.text_input(
            "Köy / İlçe / Şehir Ara (Nominatim OSM - Anahtarsız)",
            placeholder="Köy/ilçe ara (ör. Polatlı Ankara, Lüleburgaz)...",
            label_visibility="collapsed",
        )
        if c_btn.button("🔍 Haritada Bul", use_container_width=True):
            res = search_location_nominatim(search_q)
            if res["ok"] and res["results"]:
                st.session_state.search_results = res["results"]
                top = res["results"][0]
                st.session_state.map_center = [top["lat"], top["lon"]]
                st.session_state.map_zoom = 14
                st.session_state.gateway["lat"] = top["lat"]
                st.session_state.gateway["lon"] = top["lon"]
                st.session_state.overpass_info = None
                st.session_state.sentinel_info = None
                st.success(f"Harita ve Ana Ev odaklandı: {top['display_name']}")
            else:
                st.warning(res["error"] or "Sonuç bulunamadı.")

        node_cnt = len(st.session_state.nodes)
        if st.session_state.get("p2p_mode"):
            badge_txt = "📡 P2P: Nokta A ↔ B"
        elif st.session_state.get("blank_awaiting_home"):
            badge_txt = "📍 Boş Saha (Ev Bekleniyor)"
        else:
            badge_txt = f"📡 Aktif Düğüm: {node_cnt}"
        c_badge.markdown(
            f'<div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:8px;padding:7px 10px;'
            f'text-align:center;font-weight:600;color:#1E3A8A;font-size:0.88rem;white-space:nowrap;">{badge_txt}</div>',
            unsafe_allow_html=True,
        )

        c_blank, c_p2p, c_rand_n, c_rand_btn, c_preset = st.columns([1.45, 1.85, 1.2, 1.85, 2.45], vertical_alignment="bottom")
        if c_blank.button("🏠 Yeni Boş Saha", help="Tüm test tarlalarını temizle, 1. tık Ana Ev, sonraki tıklar tarla olur", use_container_width=True):
            st.session_state.nodes = []
            _clear_node_widget_keys()
            st.session_state.gateway["name"] = "Ana Ev / Ağ Geçidi"
            st.session_state.p2p_mode = False
            st.session_state.blank_awaiting_home = True
            st.session_state.click_mode = "Tarla Ekle"
            st.session_state.overpass_info = None
            st.rerun()

        if c_p2p.button("📡 P2P (2 Nokta / Röle)", help="Ev tanımlamadan doğrudan Nokta A ↔ Nokta B arası RF, Fresnel, kırınım ve Monte Carlo analizi", use_container_width=True):
            gw_lat = float(st.session_state.gateway["lat"])
            gw_lon = float(st.session_state.gateway["lon"])
            st.session_state.gateway["name"] = "Nokta A (Röle 1)"
            def_g = int(st.session_state.get("w_g_node_dbi", 2))
            def_h = float(st.session_state.get("w_h_node_m", 2.5))
            if st.session_state.nodes:
                b_raw = dict(st.session_state.nodes[0])
                b_raw["id"] = 1
                b_raw["name"] = "Nokta B (Röle 2)"
                b_raw["is_relay"] = False
            else:
                b_lat, b_lon = destination_point(gw_lat, gw_lon, 850.0, 90.0)
                b_raw = {"id": 1, "name": "Nokta B (Röle 2)", "lat": b_lat, "lon": b_lon, "is_relay": False, "h_node_m": def_h, "g_node_dbi": def_g}
            p2p_nodes = [_normalize_node_dict(b_raw, 1, default_h_node_m=def_h, default_g_node_dbi=def_g)]
            st.session_state.nodes = p2p_nodes
            _clear_node_widget_keys()
            _seed_node_widget_keys(p2p_nodes)
            st.session_state.p2p_mode = True
            st.session_state.blank_awaiting_home = False
            st.session_state.click_mode = "Tarla Ekle"
            st.session_state.overpass_info = None
            st.rerun()

        rand_count = c_rand_n.number_input("Rastgele Düğüm", min_value=1, max_value=10, value=4)
        if c_rand_btn.button("🎲 Rastgele Tarla", help="Ana Ev etrafında rastgele konumlarda tarla senaryosu üret", use_container_width=True):
            gw, nodes = build_random_scenario(
                st.session_state.gateway["lat"],
                st.session_state.gateway["lon"],
                node_count=int(rand_count),
            )
            def_g = int(st.session_state.get("w_g_node_dbi", 2))
            nodes = [_normalize_node_dict(n, i, default_h_node_m=2.5, default_g_node_dbi=def_g) for i, n in enumerate(nodes, start=1)]
            st.session_state.gateway = gw
            st.session_state.nodes = nodes
            st.session_state.p2p_mode = False
            st.session_state.blank_awaiting_home = False
            _clear_node_widget_keys()
            _seed_node_widget_keys(nodes)
            st.session_state.overpass_info = None
            st.rerun()

        if c_preset.button("📐 Referans Senaryo (4 Tarla)", type="primary", use_container_width=True):
            gw, nodes = build_reference_scenario(
                st.session_state.gateway["lat"],
                st.session_state.gateway["lon"],
            )
            def_g = int(st.session_state.get("w_g_node_dbi", 2))
            nodes = [_normalize_node_dict(n, i, default_h_node_m=2.5, default_g_node_dbi=def_g) for i, n in enumerate(nodes, start=1)]
            st.session_state.gateway = gw
            st.session_state.nodes = nodes
            st.session_state.p2p_mode = False
            st.session_state.blank_awaiting_home = False
            _clear_node_widget_keys()
            _seed_node_widget_keys(nodes)
            st.session_state.overpass_info = None
            st.rerun()

        if st.session_state.search_results:
            options = {r["display_name"]: (r["lat"], r["lon"]) for r in st.session_state.search_results}
            picked = st.selectbox("Bulunan konumlar (seçerek odaklayın):", list(options.keys()))
            if st.button("Seçilen Konuma Odakla & Ana Evi Taşı"):
                plat, plon = options[picked]
                st.session_state.map_center = [plat, plon]
                st.session_state.map_zoom = 14
                st.session_state.gateway["lat"] = plat
                st.session_state.gateway["lon"] = plon
                st.session_state.overpass_info = None
                st.session_state.sentinel_info = None
                st.rerun()

    # ------------------------------------------------------------------
    # SOL KENAR ÇUBUĞU (Kontroller, Takvim/Uydu, Dışa Aktarım)
    # ------------------------------------------------------------------
    with st.sidebar:
        hdr_c1, hdr_c2 = st.columns([1.6, 1.4], vertical_alignment="center")
        hdr_c1.markdown("**📂 Saha Profili**")
        sidebar_health_slot = hdr_c2.empty()
        sidebar_health_details_slot = st.empty()
        refresh_sources_clicked = st.button(
            "🔄 Veri Kaynaklarını Yenile",
            key="btn_refresh_all_sources",
            use_container_width=True,
            help="5 açık kaynak veri servisini (DEM, Overpass, Sentinel-2, Hava, USD/TRY) canlı yenile",
        )
        all_profiles = list_profiles()
        profile_names = [p["name"] for p in all_profiles]
        if profile_names:
            if st.session_state.get("active_profile_name") not in profile_names:
                st.session_state.active_profile_name = profile_names[0]
            if (
                st.session_state.get("w_profile_select") not in profile_names
                or st.session_state.get("w_profile_select") != st.session_state.get("active_profile_name")
            ):
                st.session_state.w_profile_select = st.session_state.active_profile_name

        st.selectbox(
            "Profil Seç",
            profile_names,
            key="w_profile_select",
            on_change=_on_profile_select_change,
            help="Profiller proje içinde profiles/*.json dosyalarında saklanır.",
        )

        pb1, pb2 = st.columns(2)
        pb1.button(
            "💾 Kaydet",
            key="btn_save_profile",
            on_click=_on_profile_save_click,
            use_container_width=True,
            help="Aktif profili mevcut Ev/Tarla/RF/KML ayarlarıyla üzerine kaydet",
        )
        pb2.button(
            "🗑️ Sil",
            key="btn_delete_profile",
            on_click=_on_profile_delete_click,
            use_container_width=True,
            help="Seçili profili profiles/ klasöründen sil",
        )

        np_col1, np_col2 = st.columns([2.2, 1.3])
        np_col1.text_input(
            "Yeni Profil Adı",
            placeholder="Yeni profil adı...",
            key="new_prof_name_box",
            label_visibility="collapsed",
        )
        np_col2.button(
            "➕ Yeni",
            key="btn_create_profile",
            on_click=_on_profile_create_click,
            use_container_width=True,
            help="Mevcut saha ve ayarlarla yeni JSON profil oluştur",
        )

        if st.session_state.profile_feedback:
            fb_lvl, fb_msg = st.session_state.profile_feedback
            if fb_lvl == "success":
                st.success(fb_msg)
            elif fb_lvl == "warning":
                st.warning(fb_msg)
            else:
                st.info(fb_msg)
            st.session_state.profile_feedback = None

        st.divider()
        st.header("Saha ve RF Kontrol Paneli")

        click_mode = st.radio(
            "Harita Tıklama Modu",
            ["Sadece Gezin", "Tarla Ekle", "Ev Seç"],
            key="click_mode",
            help="Yanlışlıkla tarla eklememek için varsayılan olarak 'Sadece Gezin' seçilidir. İşaretçileri her modda sürükleyebilirsiniz.",
        )

        with st.expander("Düğüm Yönetimi & JSON Kayıt", expanded=False):
            if st.session_state.nodes:
                for nd in list(st.session_state.nodes):
                    nid = int(nd["id"])
                    if f"nname_{nid}" not in st.session_state:
                        st.session_state[f"nname_{nid}"] = str(nd.get("name", f"Tarla {nid}"))
                    if f"rel_{nid}" not in st.session_state:
                        st.session_state[f"rel_{nid}"] = bool(nd.get("is_relay", False))
                    cc1, cc2, cc3 = st.columns([3.2, 1.5, 1.1], vertical_alignment="center")
                    cc1.text_input(
                        f"Düğüm {nid} Adı",
                        key=f"nname_{nid}",
                        on_change=_sync_nodes_from_widgets,
                        label_visibility="collapsed",
                    )
                    cc2.checkbox(
                        "Röle",
                        key=f"rel_{nid}",
                        on_change=_sync_nodes_from_widgets,
                    )
                    cc3.button(
                        "Sil",
                        key=f"del_{nid}",
                        on_click=_on_delete_node_click,
                        args=(nid,),
                    )
                _sync_nodes_from_widgets()
            else:
                st.info("Henüz tarla düğümü eklenmedi. Haritaya tıklayarak veya üstteki Rastgele/Referans butonlarıyla ekleyebilirsiniz.")

            if st.button("Tüm Tarlaları Temizle", use_container_width=True):
                st.session_state.nodes = []
                _clear_node_widget_keys()
                st.session_state.overpass_info = None
                st.rerun()

            full_export_dict = _collect_state_to_profile(
                st.session_state.get("active_profile_name", "Kendi Arazim"),
                description="Dışa aktarılan tam saha ve RF profili.",
            )
            scenario_json = json.dumps(full_export_dict, ensure_ascii=False, indent=2)
            st.download_button(
                "Senaryoyu JSON Kaydet (Tüm Ayarlar)",
                data=scenario_json.encode("utf-8"),
                file_name="lora_cit_senaryo.json",
                mime="application/json",
                use_container_width=True,
            )
            uploaded_json = st.file_uploader("Senaryo JSON Yükle", type=["json"])
            if uploaded_json is not None:
                raw_bytes = uploaded_json.getvalue()
                up_sig = (uploaded_json.name, len(raw_bytes), hash(raw_bytes))
                if up_sig != st.session_state.get("last_uploaded_json_sig"):
                    st.session_state.last_uploaded_json_sig = up_sig
                    try:
                        loaded = json.loads(raw_bytes.decode("utf-8"))
                        if isinstance(loaded, dict) and "gateway" in loaded and "nodes" in loaded:
                            st.session_state._pending_loaded_json_dict = loaded
                            st.session_state.pending_profile_action = {"type": "load_dict"}
                            st.rerun()
                    except Exception as exc:
                        st.error(f"JSON okunamadı: {exc}")

            st.divider()
            st.markdown("**TKGM / Parsel KML veya GeoJSON Yükle**")
            uploaded_parcel = st.file_uploader(
                "Parsel Dosyası (.kml / .geojson)",
                type=["kml", "geojson", "json"],
                key="parcel_uploader",
                help="TKGM Parsel Sorgu üzerinden indirdiğiniz KML veya GeoJSON dosyasını harita üzerinde gösterir.",
            )
            if uploaded_parcel is not None:
                parsed_p = parse_parcel_file(uploaded_parcel.name, uploaded_parcel.getvalue())
                if parsed_p["ok"]:
                    st.session_state.parcel_data = parsed_p
                    st.success(parsed_p["summary"])
                else:
                    st.error(parsed_p["error"])

            if st.session_state.parcel_data and st.session_state.parcel_data.get("ok"):
                st.info(
                    f"Parsel çevresi ≈ **{st.session_state.parcel_data.get('perimeter_m', 0):,.0f} m** "
                    "(gereken elektrikli çit ipi uzunluğu, köşe/kapı payı hariç)."
                )
                pc1, pc2 = st.columns(2)
                if pc1.button("Parsele Odakla", use_container_width=True):
                    pd_info = st.session_state.parcel_data
                    st.session_state.map_center = [pd_info["center_lat"], pd_info["center_lon"]]
                    st.session_state.map_zoom = 15
                    st.rerun()
                if pc2.button("Parseli Kaldır", use_container_width=True):
                    st.session_state.parcel_data = None
                    st.rerun()

        st.subheader("1. LoRa Modül & Antenler")
        mod_keys = list(MODULE_PROFILES.keys())
        module_key = st.selectbox(
            "LoRa Modül Profili (868 MHz)",
            mod_keys,
            format_func=lambda k: MODULE_PROFILES[k]["label"],
            key="w_module_key",
        )

        h_gw_m = st.slider(
            "Ev / Gateway — Zeminden Toplam Anten Yüksekliği (bina + direk, m)",
            2.0,
            MAX_ANTENNA_HEIGHT_M,
            step=0.5,
            key="w_h_gw_m",
            help="Zeminden Toplam Anten Yüksekliği (bina + direk, m): Kırsal direk kurulumları için 2–15 m, çatı/bina üstü kurulumlar için 50 m'ye kadar ayarlanabilir.",
        )
        g_gw_dbi = float(
            st.selectbox(
                "Ev / Gateway Anten Seçimi (Kazanç)",
                options=list(_GW_GAIN_OPTS),
                format_func=lambda g: GW_ANTENNA_OPTIONS.get(int(g), f"{g} dBi"),
                key="w_g_gw_dbi",
            )
        )
        node_count = len(st.session_state.nodes)
        multi_node_mode = node_count >= 2
        h_node_m = st.slider(
            "Varsayılan Tarla / Düğüm — Zeminden Toplam Anten Yüksekliği (bina + direk, m)",
            0.5,
            MAX_ANTENNA_HEIGHT_M,
            step=0.5,
            key="w_h_node_m",
            disabled=multi_node_mode,
            help="Zeminden Toplam Anten Yüksekliği (bina + direk, m). 2+ tarla düğümü varken düğümler aşağıdaki 'Anten Yüksekliği & Kazanç' panelinden ayrı yönetilir.",
        )
        g_node_dbi = float(
            st.selectbox(
                "Varsayılan Tarla / Düğüm Anten Kazancı",
                options=list(_NODE_GAIN_OPTS),
                format_func=lambda g: NODE_ANTENNA_OPTIONS.get(int(g), f"{g} dBi"),
                key="w_g_node_dbi",
                disabled=multi_node_mode,
            )
        )
        _cable_loss_labels = {
            2.0: "Standart (2.0 dB)",
            0.5: "Kısa/Doğrudan (0.5 dB)",
            1.5: "LMR-400 10m (1.5 dB)",
            2.5: "RG58 5m (2.5 dB)",
            4.0: "Uzun RG58 10m (4.0 dB)",
        }
        cable_loss_db = float(
            st.selectbox(
                "Kablo & Konnektör Kaybı",
                options=list(_cable_loss_labels.keys()),
                format_func=lambda v: _cable_loss_labels.get(float(v), f"{v:.1f} dB"),
                key="w_cable_loss_db",
            )
        )
        if node_count == 1:
            only_nd = st.session_state.nodes[0]
            only_nd["h_node_m"] = round(float(h_node_m), 1)
            only_nd["g_node_dbi"] = int(round(g_node_dbi))
            st.session_state[f"hnode_{only_nd['id']}"] = only_nd["h_node_m"]
            st.session_state[f"gnode_{only_nd['id']}"] = only_nd["g_node_dbi"]

        if st.session_state.nodes:
            with st.expander("📏 Anten Yüksekliği & Kazanç", expanded=multi_node_mode):
                if not multi_node_mode:
                    st.caption("Tek düğüm modunda üstteki genel varsayılan anten ayarları aktiftir (düğüm bazlı panel pasif).")
                else:
                    st.caption("Her tarla/röle/bina düğümü için zeminden toplam anten yüksekliği (bina + direk, 0.5–50.0 m) ve kazanç (Omni / Yagi dBi):")
                for nd in st.session_state.nodes:
                    nid = int(nd["id"])
                    if f"hnode_{nid}" not in st.session_state:
                        st.session_state[f"hnode_{nid}"] = float(get_node_h_m(nd, h_node_m))
                    if f"gnode_{nid}" not in st.session_state:
                        g0 = int(round(get_node_g_dbi(nd, g_node_dbi)))
                        st.session_state[f"gnode_{nid}"] = g0 if g0 in _NODE_GAIN_OPTS else 2
                    role_tag = (
                        " *(Röle)*"
                        if (nd.get("is_relay") and "(röle)" not in str(nd.get("name", "")).lower())
                        else ""
                    )
                    st.markdown(f"<small><b>{nd['name']}</b>{role_tag}</small>", unsafe_allow_html=True)
                    nh_c2, nh_c3 = st.columns([1.0, 1.45], vertical_alignment="center")
                    nh_c2.number_input(
                        f"{nd['name']} h_node (m)",
                        min_value=0.5,
                        max_value=MAX_ANTENNA_HEIGHT_M,
                        step=0.5,
                        format="%.1f",
                        key=f"hnode_{nid}",
                        on_change=_sync_nodes_from_widgets,
                        label_visibility="collapsed",
                        disabled=not multi_node_mode,
                    )
                    nh_c3.selectbox(
                        f"{nd['name']} Kazanç (dBi)",
                        options=list(_NODE_GAIN_OPTS),
                        format_func=lambda x: f"{x} dBi Yagi" if int(x) in (6, 9, 12) else f"{x} dBi",
                        key=f"gnode_{nid}",
                        on_change=_sync_nodes_from_widgets,
                        label_visibility="collapsed",
                        disabled=not multi_node_mode,
                    )
                if multi_node_mode:
                    _sync_nodes_from_widgets()
                st.button(
                    "↕️ Varsayılan Boy/Kazancı Tüm Düğümlere Uygula",
                    key="btn_apply_all_hnode",
                    on_click=_on_apply_default_antenna_to_all_nodes,
                    use_container_width=True,
                    disabled=not multi_node_mode,
                )

        etsi_live = check_etsi_compliance(
            module_key,
            g_gw_dbi,
            [get_node_g_dbi(n, g_node_dbi) for n in st.session_state.nodes],
            default_g_node_dbi=g_node_dbi,
        )
        if not etsi_live["is_compliant"]:
            b_cls = "etsi-badge-red" if etsi_live["severity"] == "red" else "etsi-badge-yellow"
            b_icon = "⛔" if etsi_live["severity"] == "red" else "⚠️"
            st.markdown(
                f'<div class="{b_cls}"><b>{b_icon} ETSI EN 300 220 yasal sınırının üzerinde — yalnızca teorik kıyaslama</b><br>'
                f'<small>P<sub>tx</sub> = +{etsi_live["tx_power_dbm"]:.0f} dBm | Maks. G<sub>tx</sub> = {etsi_live["max_g_tx_dbi"]:.0f} dBi → '
                f'<b>{etsi_live["max_eirp_dbm"]:.2f} dBm EIRP</b> ({etsi_live["max_erp_dbm"]:.2f} dBm ERP &gt; 14 dBm)</small></div>',
                unsafe_allow_html=True,
            )

        st.subheader("2. Takvim, Mahsül & Güncel Uydu Analizi")
        if (
            st.session_state.get("w_season_mode") == "Takvim & Uydu Otomatik (Güncel)"
            and st.session_state.get("last_season_mode") != "Takvim & Uydu Otomatik (Güncel)"
        ):
            _on_season_mode_change()

        dt_col1, dt_col2 = st.columns([1.65, 1.35], vertical_alignment="bottom")
        analysis_date = dt_col1.date_input(
            "Analiz Tarihi (Günlük Takvim)",
            key="w_analysis_date",
            on_change=_on_analysis_date_change,
        )
        dt_col2.button(
            "📅 Bugün",
            key="btn_set_today",
            on_click=_on_today_btn_click,
            use_container_width=True,
            help="Analiz tarihini bugünün tarihine döndür",
        )
        crop_keys = list(CROP_PROFILES_TR.keys())
        crop_code = st.selectbox(
            "Bölge Mahsülü Seçimi",
            crop_keys,
            format_func=lambda k: CROP_PROFILES_TR[k]["name"],
            key="w_crop_code",
            on_change=_on_crop_code_change,
        )

        study_bbox = compute_study_area_bbox(st.session_state.gateway, st.session_state.nodes)
        st.caption(f"📐 **Yoğunluk Sorgu Kapsamı:** {study_bbox['scope_summary']}")

        if st.button("🛰️ Güncel Uydu (Sentinel-2 NDVI) + Overpass Çek", use_container_width=True) or refresh_sources_clicked:
            with st.spinner("Açık kaynak uydu, Overpass arazi, DEM, hava ve kur servisleri sorgulanıyor..."):
                if refresh_sources_clicked:
                    st.cache_data.clear()
                    st.session_state.elevation_cache = {}
                    st.session_state.fx_info = fetch_usd_try_rate()
                s2 = fetch_recent_sentinel2_imagery_and_ndvi(
                    st.session_state.gateway, st.session_state.nodes, target_date=analysis_date
                )
                ov = estimate_clutter_overpass(st.session_state.gateway, st.session_state.nodes)
                st.session_state.sentinel_info = s2
                st.session_state.overpass_info = ov
                if ov.get("ok"):
                    pheno_preview = estimate_daily_crop_and_season(
                        st.session_state.gateway["lat"],
                        st.session_state.gateway["lon"],
                        target_date=analysis_date,
                        crop_code=crop_code,
                        sentinel_info=s2,
                        overpass_info=ov,
                    )
                    st.session_state.clutter_pct = int(pheno_preview["recommended_clutter_pct"])
                    st.session_state.w_clutter_pct = int(pheno_preview["recommended_clutter_pct"])
                    if st.session_state.get("w_season_mode") == "Takvim & Uydu Otomatik (Güncel)":
                        st.session_state.w_crop_height_m = float(pheno_preview["crop_height_m"])
                    if crop_code == "SEHIR" and ov.get("est_building_height_m"):
                        st.session_state.w_building_height_m = float(ov["est_building_height_m"])

        pheno = estimate_daily_crop_and_season(
            st.session_state.gateway["lat"],
            st.session_state.gateway["lon"],
            target_date=analysis_date,
            crop_code=crop_code,
            sentinel_info=st.session_state.sentinel_info,
            overpass_info=st.session_state.overpass_info,
        )

        ov_cur = st.session_state.overpass_info
        ov_zone_lbl = str((ov_cur or {}).get("zone_label", ""))
        is_urban_overpass = bool(ov_cur and ov_cur.get("ok") and ("Şehir İçi" in ov_zone_lbl))
        is_urban_display = bool(pheno.get("is_urban") or crop_code == "SEHIR" or is_urban_overpass)
        urban_detail_str = ""
        if is_urban_display:
            ov_counts = (ov_cur or {}).get("counts") or {}
            bldg_cnt = ov_counts.get("building") if (ov_cur and ov_cur.get("ok")) else None
            avg_lvls = (ov_cur or {}).get("avg_building_levels") if (ov_cur and ov_cur.get("ok")) else None
            est_bh = (
                (ov_cur or {}).get("est_building_height_m")
                or pheno.get("est_building_height_m")
                or st.session_state.get("w_building_height_m", 9.6)
            )
            parts: list[str] = []
            if bldg_cnt is not None:
                parts.append(f"{int(bldg_cnt)} bina")
            if avg_lvls is not None and est_bh:
                parts.append(f"Ort. {float(avg_lvls):.1f} kat (~{float(est_bh):.1f} m)")
            elif est_bh:
                parts.append(f"Ort. Bina Boyu: ~{float(est_bh):.1f} m")
            urban_detail_str = " | ".join(parts) if parts else "Yapılaşmış alan"

            st.markdown(
                f'<div class="pheno-card">'
                f'<b>Bölge:</b> {pheno["region_name"]} | <b>Mevsim:</b> {pheno["season_tr"]}<br>'
                f'<b>Ortam:</b> Kentsel Alan / Yapılaşma<br>'
                f'<b>Yapılaşma ({pheno["date_str"]}):</b> {urban_detail_str}<br>'
                f'<b>Önerilen Yoğunluk:</b> <code>%{pheno["recommended_clutter_pct"]}</code>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="pheno-card">'
                f'<b>Bölge:</b> {pheno["region_name"]} | <b>Mevsim:</b> {pheno["season_tr"]}<br>'
                f'<b>Mahsül:</b> {pheno["crop_name"]}<br>'
                f'<b>Ekim / Hasat:</b> {pheno["sowing_est"]} → {pheno["harvest_est"]}<br>'
                f'<b>Güncel Evre ({pheno["date_str"]}):</b> {pheno["stage_tr"]}<br>'
                f'<b>Tahmini Ürün Boyu:</b> <code>{pheno["crop_height_m"]:.2f} m</code> | '
                f'<b>Önerilen Yoğunluk:</b> <code>%{pheno["recommended_clutter_pct"]}</code>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if st.session_state.sentinel_info is not None:
            s2 = st.session_state.sentinel_info
            if s2.get("ok"):
                st.success(s2["message"] + " (Harita katmanlarından açılabilir.)")
            else:
                st.warning(s2["message"])

        if st.session_state.overpass_info is not None:
            ov = st.session_state.overpass_info
            if ov.get("ok"):
                st.success(ov["message"])
            else:
                st.warning(f"⚠️ **Bina / Çevre Yoğunluğu Uyarısı:** {ov['message']}")

        season_mode = st.radio(
            "Mevsim & Ürün Boyu Modu",
            [
                "Takvim & Uydu Otomatik (Güncel)",
                "İlkbahar / Boş Tarla (0 m)",
                "Yaz Tepe Boy (2 m Mısır / Ayçiçeği)",
                "Özel Manuel Ayar",
            ],
            key="w_season_mode",
            on_change=_on_season_mode_change,
        )

        clutter_pct = st.slider(
            "Bitki / Ağaç / Bina Yoğunluğu (%)",
            min_value=0,
            max_value=100,
            step=5,
            key="w_clutter_pct",
            help="%0: n=2.5, +0 dB | %100: n=3.4, +18 dB ITU-R P.833 / Weissberger zayıflama",
        )
        st.session_state.clutter_pct = clutter_pct
        ov_node_corridors = (
            st.session_state.overpass_info.get("node_corridors")
            if isinstance(st.session_state.overpass_info, dict)
            else None
        ) or []
        use_per_link_clutter = st.checkbox(
            "Düğüm bazlı hat koridoru yoğunluğu (OSM)",
            key="w_use_per_link_clutter",
            help="OSM Overpass sonucu mevcut olduğunda her düğümün kendi Ev↔Tarla hat koridorundaki yoğunluğunu (%clutter) bağımsız olarak uygular.",
        )
        if use_per_link_clutter and not ov_node_corridors:
            st.caption("ℹ️ Hat koridoru verisi için üstteki **🛰️ Güncel Uydu + Overpass Çek** butonunu çalıştırın (şimdilik genel yoğunluk kullanılıyor).")

        st.selectbox(
            "🧭 Tahmini Yoğunluk Rehberi (Hızlı Seçim)",
            options=[lbl for lbl, _ in CLUTTER_GUIDE_PRESETS_TR],
            key="w_clutter_guide_pick",
            on_change=_on_clutter_guide_select,
            help="Overpass erişilemediğinde veya hızlı ortam karşılaştırmasında yoğunluk kaydırıcısını tek tıkla ayarlar.",
        )

        is_urban_mode = crop_code == "SEHIR"
        hb_col1, hb_col2 = st.columns(2)
        crop_height_m = hb_col1.slider(
            "Mevsimlik Ürün Boyu (m)",
            0.0,
            2.5,
            step=0.1,
            key="w_crop_height_m",
            disabled=is_urban_mode,
        )
        raw_building_height_m = hb_col2.number_input(
            "Ort. Bina Boyu (m)",
            min_value=0.0,
            max_value=45.0,
            step=0.5,
            format="%.1f",
            key="w_building_height_m",
            disabled=not is_urban_mode,
            help="Şehir / Yapılaşmış Alan Modunda aktiftir (OSM building:levels × 3.2 m tahmini). Kırsal tarla modunda pasiftir ve tarla hesabını etkilemez.",
        )
        effective_building_height_m = float(raw_building_height_m) if is_urban_mode else 0.0
        if (
            not is_urban_mode
            and st.session_state.overpass_info
            and st.session_state.overpass_info.get("high_building_density")
            and st.session_state.overpass_info.get("est_building_height_m")
        ):
            st.caption(
                f"🏙️ OSM yüksek bina yoğunluğu algıladı (~`{st.session_state.overpass_info['est_building_height_m']:.1f} m`). "
                "Kırsal tarla modeli korundu; kentsel analiz için **Şehir / Yapılaşmış Alan Modu** seçebilirsiniz."
            )

        shadowing_sigma_db = float(
            st.selectbox(
                "Log-Normal Gölgeleme Standart Sapması (σ)",
                options=list(SHADOWING_SIGMA_OPTIONS.keys()),
                format_func=lambda s: SHADOWING_SIGMA_OPTIONS.get(float(s), f"{s} dB"),
                key="w_shadowing_sigma_db",
            )
        )

        offline_mode = st.checkbox("Çevrimdışı / Manuel Kot Farkı Modu", key="w_offline_mode")
        manual_delta_h = 0.0
        if offline_mode:
            manual_delta_h = st.slider("Manuel Kot Farkı Δh (m) [Tarla - Ev]", -30.0, 60.0, step=1.0, key="w_manual_delta_h")

        st.subheader("3. Topoloji & Dayanıklılık")
        mc_trials = int(
            st.selectbox(
                "Monte Carlo Deneme Sayısı",
                options=list(MONTE_CARLO_OPTIONS.keys()),
                format_func=lambda n: MONTE_CARLO_OPTIONS.get(int(n), f"{n:,}"),
                key="w_mc_trials",
                help="1.000.000 denemede hız ve düşük RAM için np.float32 ve düğüm bazlı bağımsız seed (RANDOM_SEED + node_id) kullanılır.",
            )
        )
        target_margin_db = float(
            st.radio(
                "Hedef Güvenlik Marjı",
                options=list(TARGET_MARGIN_OPTIONS.keys()),
                format_func=lambda m: TARGET_MARGIN_OPTIONS.get(float(m), f"{m} dB"),
                horizontal=True,
                key="w_target_margin_db",
            )
        )
        packet_interval_min = float(
            st.selectbox(
                "Periyodik Paket Aralığı (ETSI %1 Görev Döngüsü)",
                options=list(_PACKET_INTERVAL_OPTS.keys()),
                format_func=lambda m: _PACKET_INTERVAL_OPTS.get(float(m), f"{m} dk"),
                key="w_packet_interval_min",
            )
        )
        alarm_attempts = int(
            st.select_slider(
                "Alarm Tekrar Gönderimi (ACK / Deneme k)",
                options=[1, 2, 3],
                format_func=lambda k: "1 Deneme (Makale)" if int(k) == 1 else f"{k} Deneme (ACK + {int(k)-1} Tekrar)",
                key="w_alarm_attempts",
                help="Efektif alarm teslim oranını 1 - (1 - PDR)^k formülüyle ve günlük ek enerji etkisini hesaplar.",
            )
        )
        failover_mode = st.checkbox(
            "Röle Arıza Testi (Failover)",
            key="w_failover_mode",
            help="Ana röle devre dışı kaldığında uzak düğümlerin yedek rota veya yüksek SF ile haberleşip haberleşemediğini test eder.",
        )
        show_heatmap = st.checkbox("Haritada 868 MHz Kapsama Isı Haritası", key="w_show_heatmap")
        use_weather = st.checkbox(
            "Canlı hava etkisini RF modeline uygula",
            key="w_use_weather",
            help="Yüksek nem (>%75) veya yağışta ıslak bitki örtüsü için +1…+4 dB ek zayıflama uygular.",
        )
        enable_two_ray = st.checkbox(
            "Açık Tarla Yeryüzü Yansıması (Two-Ray)",
            key="w_enable_two_ray",
            help="Açık tarlada (yoğunluk ≤ %25) ve kırınım yokken (0 dB) kırılma mesafesi sonrasında Two-Ray yeryüzü yansıması modelini uygular.",
        )
        sidebar_duty_slot = st.empty()

        st.divider()
        export_clicked = st.button(
            "Makale İçin Tüm 300 DPI Grafikleri ve CSV Tabloları Dışa Aktar",
            type="primary",
            use_container_width=True,
        )

    weather = _cached_weather(round(st.session_state.gateway["lat"], 3), round(st.session_state.gateway["lon"], 3))
    s2_info = st.session_state.get("sentinel_info")
    s2_ndvi = s2_info.get("mean_ndvi") if isinstance(s2_info, dict) and s2_info.get("ok") else None
    wet_loss_db = compute_wet_foliage_loss_db(weather["rh_pct"], weather["precip_mm"], ndvi=s2_ndvi)
    n_s = calculate_ns_itu_p453(weather["temp_c"], weather["rh_pct"], weather["pressure_hpa"])

    node_clutter_map: dict[int, float] = {}
    if use_per_link_clutter and ov_node_corridors:
        corr_by_id = {
            int(c["id"]): float(c["clutter_pct"])
            for c in ov_node_corridors
            if isinstance(c, dict) and "id" in c and c.get("clutter_pct") is not None
        }
        for idx, nd in enumerate(st.session_state.nodes):
            nid = int(nd["id"])
            if nid in corr_by_id:
                node_clutter_map[nid] = corr_by_id[nid]
            elif (
                idx < len(ov_node_corridors)
                and isinstance(ov_node_corridors[idx], dict)
                and ov_node_corridors[idx].get("clutter_pct") is not None
            ):
                node_clutter_map[nid] = float(ov_node_corridors[idx]["clutter_pct"])
    per_link_clutter_active = bool(use_per_link_clutter and node_clutter_map)

    params = {
        "weather_extra_loss_db": wet_loss_db if use_weather else 0.0,
        "module_key": module_key,
        "h_gw_m": h_gw_m,
        "g_gw_dbi": g_gw_dbi,
        "h_node_m": h_node_m,
        "g_node_dbi": g_node_dbi,
        "cable_loss_db": cable_loss_db,
        "enable_two_ray": enable_two_ray,
        "clutter_pct": clutter_pct,
        "crop_height_m": 0.0 if is_urban_mode else crop_height_m,
        "building_height_m": effective_building_height_m,
        "offline_mode": offline_mode,
        "manual_delta_h": manual_delta_h,
        "failover_mode": failover_mode,
        "mc_trials": mc_trials,
        "shadowing_sigma_db": shadowing_sigma_db,
        "target_margin_db": target_margin_db,
        "packet_interval_min": packet_interval_min,
        "alarm_attempts": alarm_attempts,
    }
    if per_link_clutter_active:
        params["use_per_link_clutter"] = True
        params["node_clutter_map"] = node_clutter_map

    network_result = evaluate_network(
        st.session_state.gateway,
        st.session_state.nodes,
        params,
        elevation_cache=st.session_state.elevation_cache,
    )

    # Sol üst 5 noktalı veri kaynakları sağlık rozeti ve ETSI %1 Duty Cycle uyarısını doldur
    dem_status = get_last_dem_status()
    badge_html, badge_items, badge_has_issue = _build_data_health_badge_html(
        dem_status,
        st.session_state.overpass_info,
        st.session_state.sentinel_info,
        weather,
        st.session_state.fx_info,
        offline_mode,
    )
    sidebar_health_slot.markdown(badge_html, unsafe_allow_html=True)
    with sidebar_health_details_slot.container():
        dot_emoji = {"green": "🟢", "yellow": "🟡", "red": "🔴"}
        with st.expander("Veri Kaynakları Durumu (5 Servis)", expanded=any(lv == "red" for _, lv, _ in badge_items)):
            for nm, lv, ds in badge_items:
                st.caption(f"{dot_emoji[lv]} **{nm}:** {ds}")
            if badge_has_issue:
                st.caption("💡 Önbellekteki veya erişilemeyen servisleri canlı çekmek için üstteki **🔄 Veri Kaynaklarını Yenile** butonuna basın.")

    dc_violations = network_result.get("duty_cycle_violations", [])
    if dc_violations:
        v_lines = ", ".join(
            f"**{v['name']}** (SF{v['sf']}, ToA {v['toa_ms']:.0f} ms → `%{max(v['duty_cycle_pct'], v['hourly_with_alarm_dc_pct']):.2f}`, min. yasal aralık ≥ `{v['min_legal_interval_s']:.0f} sn`)"
            for v in dc_violations
        )
        sidebar_duty_slot.warning(f"⚠️ **ETSI %1 Görev Döngüsü (Duty Cycle) Aşıldı:** {v_lines}")
    elif network_result["nodes"]:
        max_dc = max(
            (r["duty_cycle"]["duty_cycle_pct"] for r in network_result["nodes"] if not r["is_failed_relay"]),
            default=0.0,
        )
        sidebar_duty_slot.caption(f"✅ ETSI Görev Döngüsü Uyumlu: Maks. `%{max_dc:.3f}` ≤ `%1,00`")
    active_fx_rate = st.session_state.fx_info["rate"] if st.session_state.use_live_fx else None
    advisor_result = generate_recommendations_and_bom(
        network_result,
        elevation_cache=st.session_state.elevation_cache,
        fx_rate=active_fx_rate,
    )

    # Kullanıcının BOM tablosundaki elle fiyat/adet düzenlemelerini uygula
    bom_df_effective = advisor_result["bom_df"].copy()
    for r_i, row_b in bom_df_effective.iterrows():
        cat = str(row_b["Kategori"])
        if cat in st.session_state.bom_price_overrides:
            bom_df_effective.at[r_i, "Birim Fiyat (TL)"] = float(st.session_state.bom_price_overrides[cat])
        if cat in st.session_state.bom_qty_overrides:
            bom_df_effective.at[r_i, "Adet"] = float(st.session_state.bom_qty_overrides[cat])
    bom_df_effective["Toplam Tutar (TL)"] = (
        bom_df_effective["Adet"] * bom_df_effective["Birim Fiyat (TL)"]
    ).round(2)

    if export_clicked:
        out_res = export_all_ieee_outputs(
            network_result,
            bom_df_effective,
            out_dir=Path(__file__).resolve().parent / "cikti_makale",
            elevation_cache=st.session_state.elevation_cache,
        )
        st.session_state.export_result = out_res

    if st.session_state.export_result is not None:
        ex = st.session_state.export_result
        with st.sidebar:
            st.success(f"{len(ex['files'])} dosya `cikti_makale/` klasörüne kaydedildi (300 DPI).")
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for fpath in ex["files"]:
                    p = Path(fpath)
                    if p.exists():
                        zf.write(p, arcname=p.name)
            st.download_button(
                "Tüm Makale Çıktılarını ZIP İndir",
                data=zip_buf.getvalue(),
                file_name="lora_cit_makale_300dpi.zip",
                mime="application/zip",
                use_container_width=True,
            )

    if network_result.get("synthetic_dem_fallback") and st.session_state.nodes:
        st.warning(
            "⚠️ **3 DEM Rakım Kaynağına Erişilemedi:** Open-Meteo, OpenTopoData ve Open-Elevation "
            "servisleri yanıt vermedi ve yerel `.geo_cache.json` önbelleğinde bu koordinatlar bulunamadı. "
            "Geçici olarak sentetik Δh arazi profili kullanılıyor (sol üstteki 🔄 Yenile butonuyla tekrar deneyebilirsiniz)."
        )
    elif not network_result["api_online"] and st.session_state.nodes:
        st.info(
            f"Rakım Kaynağı: **{network_result['elevation_source']}** — "
            "Çevrimdışı / manuel kot farkı sürgüsü kullanılıyor."
        )

    _render_kpi_cards(network_result["summary"], network_result["failover_report"])
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # 6 SEKMELİ ANA MÜHENDİSLİK ARAYÜZÜ
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Kapsama Haritası",
            "2. Fresnel Profili",
            "3. Atlama Analizi",
            "4. Enerji & ToA",
            "5. Donanım & Maliyet",
            "6. Saha Doğrulama (Validation)",
        ]
    )

    tables = build_summary_tables(network_result, bom_df_effective)

    # SEKME 1: Uydu Haritası
    with tab1:
        col_map, col_info = st.columns([3.0, 1.3])
        with col_map:
            if st.session_state.get("blank_awaiting_home"):
                st.info(
                    "📍 **Boş Saha Modu:** Haritada **1. tıklamanız** Ana Ev / Başlangıç Noktası olarak ayarlanacaktır. "
                    "Sonraki tıklamalar **Tarla / Röle** düğümü olarak eklenir."
                )
            elif st.session_state.get("p2p_mode"):
                st.info(
                    "📡 **Noktadan Noktaya (P2P / 2 Röle) Modu:** Ev tanımlamadan doğrudan **Nokta A ↔ Nokta B** arası "
                    "RF, Fresnel, kırınım ve Monte Carlo analizi yapılıyor. İşaretçileri sürükleyebilir veya haritaya tıklayarak **Nokta B** konumunu güncelleyebilirsiniz."
                )
            field_node = None
            mc_top1, mc_top2 = st.columns([1.35, 2.25])
            selected_basemap = mc_top1.radio(
                "Harita Altlığı (Kalıcı)",
                ["Esri Uydu", "OpenStreetMap (Sokak)"],
                horizontal=True,
                key="map_basemap",
            )
            cov_modes = [
                "Ev Kapsaması",
                "Tarla/Röle Kapsaması",
                "İkisi Birlikte (Kesişim Vurgulu + Kesikli Dış Sınır)",
            ]
            if st.session_state.nodes:
                cov_view_mode = mc_top2.selectbox(
                    "Kapsama Görünüm Modu (Gerçek Arazi RSSI)",
                    cov_modes,
                    key="cov_view_mode",
                    disabled=not show_heatmap,
                )
                nres = network_result["nodes"]
                crit = min(nres, key=lambda r: r["route"]["active_margin_db"])
                relays = {r["id"] for r in nres if r["is_acting_relay"]}
                ids = [r["id"] for r in nres]
                labels = {
                    r["id"]: r["name"] + (" [röle]" if r["id"] in relays else "") + (" [kritik]" if r["id"] == crit["id"] else "")
                    for r in nres
                }
                if st.session_state.get("field_cov_node") not in ids:
                    st.session_state.field_cov_node = crit["id"]
                if cov_view_mode != "Ev Kapsaması":
                    sel_id = st.selectbox("Kapsaması gösterilecek Tarla / Röle düğümü", ids, format_func=labels.get, key="field_cov_node")
                    field_node = next(r for r in nres if r["id"] == sel_id)
                else:
                    field_node = next(r for r in nres if r["id"] == st.session_state.field_cov_node)
            else:
                cov_view_mode = "Ev Kapsaması"
                mc_top2.caption("Tarla eklendiğinde Tarla/Röle ve Birleşik Kesişim kapsaması aktif olur.")

            fmap = _build_folium_map(
                st.session_state.gateway,
                network_result,
                params,
                show_heatmap,
                cov_view_mode,
                field_node,
                st.session_state.sentinel_info,
                st.session_state.parcel_data,
                basemap=selected_basemap,
            )
            map_out = st_folium(
                fmap,
                key="lora_main_map",
                height=520,
                use_container_width=True,
                returned_objects=["last_clicked", "last_object_clicked", "last_object_clicked_tooltip"],
            )

            cv = st.columns(4)
            cv[0].markdown("🟢 **Güçlü** SF7–8 (≥ -105 dBm)")
            cv[1].markdown("🟡 **Orta** SF9–10 (-105…-118)")
            cv[2].markdown("🟠 **Sınır** SF11–12 (-118…-126)")
            cv[3].markdown("🔷 **Kesişim & Kesikli Sınır** (Ev yeşil / Tarla mavi)")
            rk = st.columns(4)
            rk[0].markdown(":green[●] **Güvenli** (Marj ≥ 10 dB, PDR ≥ %95)")
            rk[1].markdown(":orange[●] **Sınırda** (PDR %90–95)")
            rk[2].markdown(":red[●] **Zayıf / Röle Arızalı**")
            rk[3].markdown(":blue[●] **Çoklu Atlama** (Multi-Hop)")

            # 1) Sürüklenen işaretçi kontrolü (Ana Ev veya Tarla Düğümü)
            obj_click = map_out.get("last_object_clicked") if isinstance(map_out, dict) else None
            obj_tip = str(map_out.get("last_object_clicked_tooltip") or "") if isinstance(map_out, dict) else ""
            handled_drag = False
            if obj_click and "lat" in obj_click and "lng" in obj_click and obj_tip:
                nlat, nlon = float(obj_click["lat"]), float(obj_click["lng"])
                drag_sig = (round(nlat, 6), round(nlon, 6), obj_tip)
                if drag_sig != st.session_state.last_obj_drag:
                    if "[EV]" in obj_tip:
                        moved_m = haversine_distance_m(
                            st.session_state.gateway["lat"], st.session_state.gateway["lon"], nlat, nlon
                        )
                        if moved_m > 1.5:
                            st.session_state.last_obj_drag = drag_sig
                            st.session_state.gateway["lat"] = nlat
                            st.session_state.gateway["lon"] = nlon
                            st.session_state.map_center = [nlat, nlon]
                            handled_drag = True
                            st.rerun()
                    elif "[TARLA:" in obj_tip:
                        m_id = re.search(r"\[TARLA:(\d+)\]", obj_tip)
                        if m_id:
                            tid = int(m_id.group(1))
                            for nd in st.session_state.nodes:
                                if int(nd["id"]) == tid:
                                    moved_m = haversine_distance_m(nd["lat"], nd["lon"], nlat, nlon)
                                    if moved_m > 1.5:
                                        st.session_state.last_obj_drag = drag_sig
                                        nd["lat"] = nlat
                                        nd["lon"] = nlon
                                        handled_drag = True
                                        st.rerun()
                                    break

            # 2) Boş alana harita tıklaması (Boş Saha 1. tık = Ev, Ev Seç, P2P veya Tarla Ekle)
            clicked = map_out.get("last_clicked") if isinstance(map_out, dict) else None
            if not handled_drag and clicked and "lat" in clicked and "lng" in clicked:
                coord_sig = (round(float(clicked["lat"]), 6), round(float(clicked["lng"]), 6), click_mode)
                if coord_sig != st.session_state.last_map_click:
                    st.session_state.last_map_click = coord_sig
                    if st.session_state.get("blank_awaiting_home") and click_mode in ("Tarla Ekle", "Ev Seç"):
                        st.session_state.gateway["lat"] = float(clicked["lat"])
                        st.session_state.gateway["lon"] = float(clicked["lng"])
                        st.session_state.map_center = [float(clicked["lat"]), float(clicked["lng"])]
                        st.session_state.blank_awaiting_home = False
                        st.session_state.click_mode = "Tarla Ekle"
                        st.session_state.overpass_info = None
                        st.session_state.sentinel_info = None
                        st.rerun()
                    elif click_mode == "Ev Seç":
                        st.session_state.gateway["lat"] = float(clicked["lat"])
                        st.session_state.gateway["lon"] = float(clicked["lng"])
                        st.session_state.map_center = [float(clicked["lat"]), float(clicked["lng"])]
                        st.rerun()
                    elif click_mode == "Tarla Ekle":
                        if st.session_state.get("p2p_mode"):
                            if st.session_state.nodes:
                                st.session_state.nodes[0]["lat"] = float(clicked["lat"])
                                st.session_state.nodes[0]["lon"] = float(clicked["lng"])
                            else:
                                new_nd = {
                                    "id": 1,
                                    "name": "Nokta B (Röle 2)",
                                    "lat": float(clicked["lat"]),
                                    "lon": float(clicked["lng"]),
                                    "is_relay": False,
                                    "h_node_m": float(st.session_state.get("w_h_node_m", 2.5)),
                                    "g_node_dbi": int(st.session_state.get("w_g_node_dbi", 2)),
                                }
                                st.session_state.nodes.append(new_nd)
                                _seed_node_widget_keys([new_nd])
                            st.session_state.overpass_info = None
                            st.rerun()
                        elif len(st.session_state.nodes) >= 10:
                            st.warning("En fazla 10 tarla düğümü eklenebilir.")
                        else:
                            next_id = max([n["id"] for n in st.session_state.nodes], default=0) + 1
                            new_nd = {
                                "id": next_id,
                                "name": f"Tarla {next_id}",
                                "lat": float(clicked["lat"]),
                                "lon": float(clicked["lng"]),
                                "is_relay": False,
                                "h_node_m": 2.5,
                                "g_node_dbi": int(st.session_state.get("w_g_node_dbi", 2)),
                            }
                            st.session_state.nodes.append(new_nd)
                            _seed_node_widget_keys([new_nd])
                            st.session_state.overpass_info = None
                            st.rerun()

        with col_info:
            st.subheader("Aktif Senaryo Özeti")
            n_exp, c_loss = clutter_to_rf_params(clutter_pct)
            if is_urban_display:
                summary_env_line = (
                    f"- **Bölge & Ortam:** {pheno['region_name']} / Kentsel Alan / Yapılaşma ({urban_detail_str})\n"
                    f"- **Tarih:** {pheno['date_str']} ({pheno['season_tr']})\n"
                )
            else:
                summary_env_line = (
                    f"- **Bölge & Mahsül:** {pheno['region_name']} / {pheno['crop_name']}\n"
                    f"- **Tarih & Evre:** {pheno['date_str']} ({pheno['season_tr']})\n"
                )
            st.write(
                summary_env_line
                + f"- **Modül:** {MODULE_PROFILES[module_key]['short_label']}\n"
                f"- **Yol Kaybı Üssü (n):** `{n_exp:.2f}` (+{c_loss:.1f} dB clutter) | **σ:** `{shadowing_sigma_db:.0f} dB`\n"
                + (
                    f"- **Ort. Bina Boyu (Şehir Modu):** `{effective_building_height_m:.1f} m`\n"
                    if is_urban_mode
                    else f"- **Ürün Boyu:** `{crop_height_m:.2f} m`\n"
                )
                + f"- **Monte Carlo:** `{mc_trials:,}` deneme | **Hedef Marj:** `≥ {target_margin_db:.0f} dB`\n"
                f"- **Rakım Kaynağı:** `{network_result['elevation_source']}`\n"
                f"- **Tıklama Modu:** `{click_mode}`\n"
                f"- **Canlı Hava ({weather['source']}):** {weather['temp_c']:.1f} °C, %{weather['rh_pct']:.0f} nem, "
                f"{weather['pressure_hpa']:.0f} hPa, {weather['precip_mm']:.1f} mm, {weather['solar_wm2']:.0f} W/m²\n"
                f"- **N_s (ITU-R P.453):** `{n_s:.1f}` N-birimi | **Islak bitki ek kaybı:** `+{wet_loss_db:.1f} dB`"
                f"{'' if use_weather else ' (kapalı)'}"
            )
            gw_el = network_result.get("gw_elev_m")
            nd_el = network_result.get("node_elevs_m") or []
            if gw_el is not None and nd_el:
                st.write(
                    f"- **Rakım:** Ev `{gw_el:.0f} m` | Tarlalar `{min(nd_el):.0f}–{max(nd_el):.0f} m` "
                    f"(kot farkı `{max(nd_el) - min(nd_el):.0f} m`, Ev'e göre `{min(nd_el) - gw_el:+.0f}…{max(nd_el) - gw_el:+.0f} m`)"
                )
            wx_note = (
                f"Yüksek nem/yağış kaynaklı +{wet_loss_db:.1f} dB ıslak bitki kaybı "
                + ("eklendi" if use_weather else "tespit edildi (model dışı)")
                if wet_loss_db > 0
                else "Nem/yağış düşük; ek ıslak bitki kaybı yok"
            )
            wx_note += "; güneş ışınımı düşük olduğu için 12V akü şarjı zayıf." if weather["solar_wm2"] < 150 else "; güneş ışınımı 12V akü şarjı için yeterli."
            st.caption(wx_note)
            st.info(
                "**İpucu:** Mavi **Ana Ev** veya tarla ikonlarını harita üzerinde basılı tutup **sürükleyerek** taşıyabilirsiniz. "
                "Sağ üstteki katman ikonundan **Sentinel-2 Güncel Uydu** ve **Canlı NDVI** katmanlarını açabilirsiniz."
            )
            st.markdown("**Ana Ev Konum Ayarı**")
            st.caption("Mavi Ev ikonunu sürükleyin veya 50 m adımlarla kaydırın.")
            for col, (lbl, brg) in zip(st.columns(4), [("↑ K", 0.0), ("↓ G", 180.0), ("→ D", 90.0), ("← B", 270.0)]):
                if col.button(lbl, key=f"home_nudge_{lbl}"):
                    gw = st.session_state.gateway
                    gw["lat"], gw["lon"] = destination_point(gw["lat"], gw["lon"], 50.0, brg)
                    st.rerun()
            st.caption(f"Enlem: `{st.session_state.gateway['lat']:.5f}` | Boylam: `{st.session_state.gateway['lon']:.5f}`")

        st.subheader("Düğüm Mesafe, Azimut ve RF Özet Tablosu")
        if network_result["nodes"]:
            rf_summary_df = tables["tablo1_dugum_rf_ozet.csv"]
            if per_link_clutter_active:
                rf_summary_df = rf_summary_df.copy()
                corridor_vals = [
                    int(round(float(r.get("effective_clutter_pct", clutter_pct))))
                    for r in network_result["nodes"]
                ]
                ins_pos = 2 if "Anten Boyu (m)" in rf_summary_df.columns else 1
                rf_summary_df.insert(ins_pos, "Koridor %", corridor_vals)
            st.dataframe(rf_summary_df, use_container_width=True, hide_index=True)
        else:
            st.info("Şu an Serbest Saha (Boş) modundasınız. Haritaya tıklayarak ilk tarlanızı ekleyin veya üstten Rastgele/Referans senaryo seçin.")

    # SEKME 2: Gerçek Arazi Kesiti & 1. Fresnel Bölgesi
    with tab2:
        active_nodes = [r for r in network_result["nodes"] if not r["is_failed_relay"]]
        if not active_nodes:
            st.info("Arazi kesiti görüntülemek için en az 1 aktif tarla düğümü ekleyin.")
        else:
            sel_name = st.selectbox(
                "İncelenecek Bağlantı Hattı (Düğüm → Ev/Gateway)",
                [r["name"] for r in active_nodes],
            )
            sel_row = next(r for r in active_nodes if r["name"] == sel_name)
            sel_node_h = float(sel_row.get("h_node_m", h_node_m))
            sel_node_g = float(sel_row.get("g_node_dbi", g_node_dbi))
            fr = sel_row["direct_sim"]["fresnel"]
            d_arr = fr["distances_m"]

            fig_fres = go.Figure()
            fig_fres.add_trace(
                go.Scatter(
                    x=d_arr,
                    y=fr["ground_with_bulge"],
                    fill="tozeroy",
                    mode="lines",
                    line=dict(color="#A16207", width=1.8),
                    fillcolor="rgba(214, 184, 141, 0.55)",
                    name="Gerçek Arazi (+Dünya Eğriliği)",
                )
            )
            if effective_building_height_m > 0.05:
                fig_fres.add_trace(
                    go.Scatter(
                        x=d_arr,
                        y=fr["obstacle_elev"],
                        fill="tonexty",
                        mode="lines",
                        line=dict(color="#475569", width=1.4),
                        fillcolor="rgba(100, 116, 139, 0.45)",
                        name=f"Ortalama Bina Dokusu ({effective_building_height_m:.1f} m)",
                    )
                )
            elif crop_height_m > 0.05:
                fig_fres.add_trace(
                    go.Scatter(
                        x=d_arr,
                        y=fr["obstacle_elev"],
                        fill="tonexty",
                        mode="lines",
                        line=dict(color="#4D7C0F", width=1.2),
                        fillcolor="rgba(132, 204, 22, 0.45)",
                        name=f"Mevsimlik Ürün ({crop_height_m:.2f} m)",
                    )
                )
            fig_fres.add_trace(
                go.Scatter(
                    x=d_arr,
                    y=fr["fresnel_upper"],
                    mode="lines",
                    line=dict(color="#DC2626", width=1.2, dash="dash"),
                    name="1. Fresnel Üst Sınır",
                )
            )
            fig_fres.add_trace(
                go.Scatter(
                    x=d_arr,
                    y=fr["fresnel_lower"],
                    mode="lines",
                    line=dict(color="#DC2626", width=1.2, dash="dash"),
                    name="1. Fresnel Alt Sınır (%100)",
                )
            )
            fig_fres.add_trace(
                go.Scatter(
                    x=d_arr,
                    y=fr["fresnel60_lower"],
                    mode="lines",
                    line=dict(color="#EA580C", width=1.2, dash="dot"),
                    name="%60 Fresnel Sınırı",
                )
            )
            fig_fres.add_trace(
                go.Scatter(
                    x=d_arr,
                    y=fr["los_elev"],
                    mode="lines",
                    line=dict(color="#1D4ED8", width=2.4),
                    name="Doğrudan Görüş Hattı (LoS)",
                )
            )
            y_min = float(np.min(fr["ground_with_bulge"])) - 4.0
            y_max = float(np.max(fr["fresnel_upper"])) + 4.0
            fig_fres.update_layout(
                title=(
                    f"{sel_row['name']} (h={sel_node_h:.1f} m, {sel_node_g:.0f} dBi) ↔ "
                    f"Ana Ev/Gateway (h={h_gw_m:.1f} m, {g_gw_dbi:.0f} dBi) 1. Fresnel Profili"
                ),
                xaxis_title="Düğümden Uzaklık (m)",
                yaxis_title="Rakım (m)",
                yaxis_range=[y_min, y_max],
                template="plotly_white",
                height=440,
            )
            st.plotly_chart(fig_fres, use_container_width=True)

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Kot Farkı (Δh)", f"{sel_row['delta_h_m']:+.1f} m")
            mc2.metric("Min. 1. Fresnel Açıklığı", f"%{fr['min_fresnel_pct']:.1f}", "Hedef ≥ %60")
            mc3.metric("Görüş Hattı (LoS)", "Açık" if fr["los_open"] else "Engelli")
            mc4.metric("Kırınım Kaybı (ITU-R P.526)", f"{fr['diffraction_loss_db']:.2f} dB")

            dsim = sel_row["direct_sim"]
            link_cls = classify_lora_link_status(
                dsim["link_margin_db"],
                dsim["pdr_pct"],
                fr["min_fresnel_pct"],
                fr["diffraction_loss_db"],
                target_margin_db=target_margin_db,
            )
            metrics_line = (
                f"(`{sel_row['name']}` — Marj: **{dsim['link_margin_db']:.1f} dB**, "
                f"PDR: **%{dsim['pdr_pct']:.1f}**, Min. Fresnel: **%{fr['min_fresnel_pct']:.1f}**, "
                f"Kırınım Kaybı: **{fr['diffraction_loss_db']:.2f} dB**)"
            )
            if link_cls["tier"] == 1:
                st.success(f"✅ **{link_cls['label']}:** {link_cls['description']}\n\n{metrics_line}")
            elif link_cls["tier"] == 2:
                st.info(f"ℹ️ **{link_cls['label']}:** {link_cls['description']}\n\n{metrics_line}")
            else:
                fres_remedy = solve_fresnel_clearance_targets(
                    fr,
                    h_gw_m=h_gw_m,
                    h_node_m=sel_node_h,
                    crop_height_m=0.0 if is_urban_mode else crop_height_m,
                    max_h_node_m=MAX_ANTENNA_HEIGHT_M,
                    building_height_m=effective_building_height_m,
                    max_h_gw_m=MAX_ANTENNA_HEIGHT_M,
                )
                gw_hint = (
                    f"en az **{fres_remedy['req_h_gw_m']:.1f} m**'ye"
                    if fres_remedy["req_h_gw_m"] is not None
                    else f"{MAX_ANTENNA_HEIGHT_M:.0f} m sınırının üzerine (tek başına yetmiyor)"
                )
                node_hint = (
                    f"en az **{fres_remedy['req_h_node_m']:.1f} m**'ye"
                    if fres_remedy["req_h_node_m"] is not None
                    else f"{MAX_ANTENNA_HEIGHT_M:.0f} m sınırının üzerine (tek başına yetmiyor)"
                )
                msg_body = (
                    f"{metrics_line}\n\n"
                    f"**Çözüm İçin Sol Menü Yönlendirmesi (`1. LoRa Modül & Antenler`):**\n"
                    f"- **Ev / Gateway Anten Yüksekliği (m)** sürgüsünü şu anki `{h_gw_m:.1f} m` değerinden {gw_hint} çıkarın,\n"
                    f"- VEYA yalnızca **{sel_row['name']}** düğümünün `h_node` yüksekliğini `{sel_node_h:.1f} m` değerinden {node_hint} yükseltin,\n"
                    f"- VEYA **3. Sekmeden (Çoklu Atlama / Röle)** ara düğüm üzerinden röle rotasını test edin"
                    + (" (yazlık ürün boyu engeli varsa **Mevsimlik Ürün Boyu** etkisini kontrol edin)." if crop_height_m > 0.4 else ".")
                )
                if link_cls["tier"] == 4:
                    st.error(f"⛔ **{link_cls['label']}:** {link_cls['description']}\n\n{msg_body}")
                else:
                    st.warning(f"⚠️ **{link_cls['label']}:** {link_cls['description']}\n\n{msg_body}")

    # SEKME 3: Tek Atlama vs Çoklu Atlama Başarım Analizi
    with tab3:
        if not active_nodes:
            st.info("Analiz için en az 1 aktif tarla düğümü ekleyin.")
        else:
            raw_nodes = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "lat": r["lat"],
                    "lon": r["lon"],
                    "is_relay": r["is_relay_flag"],
                    "h_node_m": r.get("h_node_m", h_node_m),
                    "g_node_dbi": r.get("g_node_dbi", g_node_dbi),
                }
                for r in network_result["nodes"]
            ]
            res_spring = evaluate_network(
                st.session_state.gateway,
                raw_nodes,
                dict(params, crop_height_m=0.0, clutter_pct=min(clutter_pct, 20), use_per_link_clutter=False),
                elevation_cache=st.session_state.elevation_cache,
            )
            res_summer = evaluate_network(
                st.session_state.gateway,
                raw_nodes,
                dict(params, crop_height_m=2.0, clutter_pct=min(100, max(40, clutter_pct + 20)), use_per_link_clutter=False),
                elevation_cache=st.session_state.elevation_cache,
            )

            names = [r["name"] for r in active_nodes]
            th_margins = [
                r["route"]["theoretical_hop"]["bottleneck_margin_db"]
                if r["route"].get("theoretical_hop") is not None
                else None
                for r in active_nodes
            ]
            th_pdrs = [
                r["route"]["theoretical_hop"]["e2e_pdr_pct"]
                if r["route"].get("theoretical_hop") is not None
                else None
                for r in active_nodes
            ]
            fig_cmp = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Link Marjı (dB): Tek vs. Aktif vs. Teorik Röle", "Monte Carlo PDR (%): Tek vs. Aktif vs. Teorik Röle"),
            )
            fig_cmp.add_trace(
                go.Bar(name="Tek Atlama Marj", x=names, y=[r["direct_sim"]["link_margin_db"] for r in active_nodes], marker_color="#94A3B8"),
                row=1,
                col=1,
            )
            fig_cmp.add_trace(
                go.Bar(name="Aktif Rota Marj", x=names, y=[r["route"]["active_margin_db"] for r in active_nodes], marker_color="#1D4ED8"),
                row=1,
                col=1,
            )
            fig_cmp.add_trace(
                go.Bar(name="Teorik En İyi Röle Marj", x=names, y=th_margins, marker_color="#38BDF8"),
                row=1,
                col=1,
            )
            fig_cmp.add_trace(
                go.Bar(name="Tek Atlama PDR", x=names, y=[r["direct_sim"]["pdr_pct"] for r in active_nodes], marker_color="#CBD5E1"),
                row=1,
                col=2,
            )
            fig_cmp.add_trace(
                go.Bar(name="Aktif Rota PDR", x=names, y=[r["route"]["active_pdr_pct"] for r in active_nodes], marker_color="#0D9488"),
                row=1,
                col=2,
            )
            fig_cmp.add_trace(
                go.Bar(name="Teorik En İyi Röle PDR", x=names, y=th_pdrs, marker_color="#5EEAD4"),
                row=1,
                col=2,
            )
            fig_cmp.add_hline(y=target_margin_db, line_dash="dash", line_color="#16A34A", row=1, col=1)
            fig_cmp.add_hline(y=95.0, line_dash="dash", line_color="#16A34A", row=1, col=2)
            fig_cmp.update_layout(barmode="group", template="plotly_white", height=420)
            st.plotly_chart(fig_cmp, use_container_width=True)

            if alarm_attempts > 1:
                sample_gains = [
                    f"**{r['name']}**: `%{r['route'].get('raw_pdr_pct', r['route']['active_pdr_pct']):.1f}` → **`%{r['route']['effective_alarm_pdr_pct']:.2f}`** (+`{r['active_energy'].get('extra_retry_mah_rail', 0.0):.2f}` mAh/gün)"
                    for r in active_nodes
                ]
                st.info(
                    f"🔁 **Alarm Tekrar Gönderimi (k={alarm_attempts} deneme, Efektif PDR = 1 - (1 - PDR)^k):** "
                    + " | ".join(sample_gains)
                )

            # Canlı 60 Kutulu Monte Carlo RSSI Dağılım Histogramı
            st.subheader("Canlı Monte Carlo RSSI Dağılım Histogramı (60 Kutu)")
            hc1, hc2 = st.columns([2.0, 2.0])
            hist_node_name = hc1.selectbox(
                "Histogramı İncelenecek Düğüm",
                [r["name"] for r in active_nodes],
                key="w_hist_node_select",
            )
            hist_row = next(r for r in active_nodes if r["name"] == hist_node_name)
            leg_options: list[tuple[str, dict[str, Any]]] = [
                (f"Doğrudan Hat ({hist_row['name']} → Ev, {hist_row['dist_m']:.0f} m)", hist_row["direct_sim"])
            ]
            if hist_row["route"].get("hop1_sim") is not None and hist_row["route"].get("relay_name"):
                r_nm = hist_row["route"]["relay_name"]
                leg_options.append(
                    (f"1. Atlama ({hist_row['name']} → {r_nm}, {hist_row['route']['hop1_dist_m']:.0f} m)", hist_row["route"]["hop1_sim"])
                )
                leg_options.append(
                    (f"2. Atlama ({r_nm} → Ev)", hist_row["route"]["hop2_sim"])
                )
            picked_leg_lbl = hc2.selectbox(
                "Bağlantı Bacağı",
                [lbl for lbl, _ in leg_options],
                key="w_hist_leg_select",
            )
            hist_sim = dict(leg_options)[picked_leg_lbl]
            h_counts = np.asarray(hist_sim.get("hist_counts", []), dtype=float)
            h_edges = np.asarray(hist_sim.get("hist_edges", []), dtype=float)
            if len(h_counts) == 60 and len(h_edges) == 61:
                centers = 0.5 * (h_edges[:-1] + h_edges[1:])
                widths = (h_edges[1:] - h_edges[:-1]) * 0.92
                sens_thr = float(hist_sim.get("opt_sens_dbm", -132.0))
                opt_sf_h = int(hist_sim["optimal_sf"])
                bar_colors = ["#0D9488" if c >= sens_thr else "#EF4444" for c in centers]

                fig_hist = go.Figure()
                fig_hist.add_trace(
                    go.Bar(
                        x=centers,
                        y=h_counts,
                        width=widths,
                        marker_color=bar_colors,
                        name="Monte Carlo RSSI Frekansı",
                        hovertemplate="RSSI: %{x:.1f} dBm<br>Paket Sayısı: %{y:,.0f}<extra></extra>",
                    )
                )
                fig_hist.add_vline(
                    x=sens_thr,
                    line_color="#DC2626",
                    line_width=2.6,
                    line_dash="dash",
                    annotation_text=f"Hassasiyet Eşiği: {sens_thr:.1f} dBm (SF{opt_sf_h})",
                    annotation_position="top left",
                    annotation_font_color="#DC2626",
                )
                fig_hist.add_vline(
                    x=float(hist_sim["rssi_mean_dbm"]),
                    line_color="#1D4ED8",
                    line_width=1.8,
                    line_dash="dot",
                    annotation_text=f"Ort. RSSI: {hist_sim['rssi_mean_dbm']:.1f} dBm",
                    annotation_position="top right",
                    annotation_font_color="#1D4ED8",
                )
                fig_hist.update_layout(
                    title=(
                        f"{picked_leg_lbl} — N={hist_sim.get('mc_trials', mc_trials):,} Deneme | "
                        f"σ={hist_sim.get('shadowing_sigma_db', shadowing_sigma_db):.1f} dB | "
                        f"Seed={hist_sim.get('random_seed', 42)} | PDR=%{hist_sim['pdr_pct']:.2f}"
                    ),
                    xaxis_title="Alınan Sinyal Gücü, RSSI (dBm)",
                    yaxis_title="Deneme / Paket Sayısı",
                    template="plotly_white",
                    height=370,
                    showlegend=False,
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            st.subheader("Atlama Karar Özeti & Röle Önerisi")
            hop_decisions = build_hop_decision_summaries(network_result, summer_result=res_summer)
            for item in hop_decisions:
                st.markdown(
                    f'<div class="advice-box advice-{item["level"]}">{item["text"]}</div>',
                    unsafe_allow_html=True,
                )

            st.subheader("Tek Atlama vs. Çoklu Atlama Sayısal Kıyaslama Tablosu (Teorik Röle Dahil)")
            st.dataframe(tables["tablo2_tek_vs_coklu_atlama.csv"], use_container_width=True, hide_index=True)

            with st.expander("İlkbahar (Boş Tarla) vs. Yaz (2 m Mısır/Ayçiçeği) Mevsimsel Kıyaslama", expanded=False):
                seas_rows = []
                for rs, rsum in zip(res_spring["nodes"], res_summer["nodes"]):
                    seas_rows.append(
                        {
                            "Düğüm": rs["name"],
                            "Anten Boyu (m)": rs.get("h_node_m", h_node_m),
                            "İlkbahar Marj (dB)": rs["route"]["active_margin_db"],
                            "İlkbahar PDR (%)": rs["route"]["active_pdr_pct"],
                            "Yaz (2m Ürün) Rota": rsum["route"]["route_type"],
                            "Yaz (2m Ürün) Marj (dB)": rsum["route"]["active_margin_db"],
                            "Yaz (2m Ürün) PDR (%)": rsum["route"]["active_pdr_pct"],
                            "Mevsimsel Kayıp (dB)": round(
                                rs["route"]["active_margin_db"] - rsum["route"]["active_margin_db"], 2
                            ),
                        }
                    )
                st.dataframe(pd.DataFrame(seas_rows), use_container_width=True, hide_index=True)

    # SEKME 4: Time-on-Air & Enerji Analizi
    with tab4:
        sfs = list(range(7, 13))
        toas = [calculate_toa_ms(sf) for sf in sfs]
        fig_en = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Semtech SX1276 Time-on-Air (ms)", "Modül Bazlı Günlük Enerji (mAh/gün)"),
        )
        fig_en.add_trace(
            go.Bar(name="ToA (ms)", x=[f"SF{s}" for s in sfs], y=toas, marker_color="#2563EB"),
            row=1,
            col=1,
        )
        mcolors = {"E32_14DBM": "#16A34A", "E32_20DBM": "#D97706", "E32_30DBM": "#DC2626"}
        for mkey, mprof in MODULE_PROFILES.items():
            mahs = [
                calculate_daily_energy(
                    sf,
                    mkey,
                    is_relay=False,
                    packet_interval_min=packet_interval_min,
                    alarm_attempts=alarm_attempts,
                )["mah_per_day_rail"]
                for sf in sfs
            ]
            fig_en.add_trace(
                go.Bar(
                    name=mprof["short_label"],
                    x=[f"SF{s}" for s in sfs],
                    y=mahs,
                    marker_color=mcolors.get(mkey, mprof.get("color", "#0284C7")),
                ),
                row=1,
                col=2,
            )
        fig_en.update_layout(barmode="group", template="plotly_white", height=420)
        st.plotly_chart(fig_en, use_container_width=True)

        if active_nodes:
            en_rows = []
            for r in active_nodes:
                ae = r["active_energy"]
                en_rows.append(
                    {
                        "Düğüm": r["name"],
                        "Rol": "Aktif Röle" if r["is_acting_relay"] else "Tarla Düğümü",
                        "Aktif SF": f"SF{r['route']['active_sf']}",
                        "ToA (ms)": ae["toa_ms"],
                        "ETSI Görev Döngüsü (%)": r["duty_cycle"]["duty_cycle_pct"],
                        "Günlük Tüketim (mAh/gün)": ae["mah_per_day_rail"],
                        "Ek Tekrar Enerjisi (mAh/gün)": ae.get("extra_retry_mah_rail", 0.0),
                        "12V Çekiş (mAh/gün)": ae["mah_per_day_12v"],
                        "12V 7Ah Akü Etkisi (%/gün)": ae["battery_daily_pct"],
                        "7Ah Akü Otonomi (Gün)": ae["autonomy_days_7ah"],
                    }
                )
            st.subheader("Senaryo Düğümleri Enerji & 12V Akü Etki Analizi (24 Paket + 2 Alarm/Gün)")
            st.dataframe(pd.DataFrame(en_rows), use_container_width=True, hide_index=True)

        st.subheader("SF7–SF12 Referans ToA ve Enerji Tablosu")
        st.dataframe(tables["tablo3_toa_ve_enerji_sf7_sf12.csv"], use_container_width=True, hide_index=True)

    # SEKME 5: Otomatik Donanım Tavsiyesi & BOM Tablosu
    with tab5:
        st.subheader("Mühendislik Karar Desteği: Ne Almalıyım?")
        for item in advisor_result["advice"]:
            cls = f"advice-{item['seviye']}"
            st.markdown(
                f'<div class="advice-box {cls}"><b>{item["baslik"]}</b><br>{item["detay"]}</div>',
                unsafe_allow_html=True,
            )

        if advisor_result["options_comparison"]:
            st.markdown("#### Çok Seçenekli Çözüm Karşılaştırması (Alternatif Senaryolar)")
            opt_cols = st.columns(2)
            for idx_opt, opt in enumerate(advisor_result["options_comparison"]):
                cls_o = f"advice-{opt['seviye']}"
                ek_txt = f"+{opt['ek_maliyet_tl']:,.0f} TL" if opt["ek_maliyet_tl"] > 0 else "0 TL (Ek donanım yok)"
                opt_cols[idx_opt % 2].markdown(
                    f'<div class="advice-box {cls_o}">'
                    f'<b>{opt["secenek"]} — [{opt["durum"]}]</b><br>'
                    f'{opt["mudahale"]}<br>'
                    f'<small><b>Sonuç:</b> {opt["sonuc"]} | <b>Tahmini Ek Maliyet:</b> {ek_txt}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            opt_df = pd.DataFrame(
                [
                    {
                        "Seçenek": o["secenek"],
                        "Durum": o["durum"],
                        "Uygulanacak Müdahale": o["mudahale"],
                        "En Zayıf Düğüm Sonucu": o["sonuc"],
                        "Tahmini Ek Maliyet (TL)": o["ek_maliyet_tl"],
                    }
                    for o in advisor_result["options_comparison"]
                ]
            )
            st.dataframe(opt_df, use_container_width=True, hide_index=True)

        if advisor_result["etsi_note"]:
            st.warning(advisor_result["etsi_note"])

        st.subheader("Önerilen Malzeme Listesi ve Tahmini Maliyet (Düzenlenebilir BOM)")
        fx_c1, fx_c2, fx_c3 = st.columns([2.3, 1.5, 2.8])
        if fx_c1.button("🔄 Fiyatları Güncelle (Canlı Döviz Kuru + Piyasa)", type="primary", use_container_width=True):
            fx_res = fetch_usd_try_rate()
            st.session_state.fx_info = fx_res
            st.session_state.use_live_fx = True
            st.session_state.bom_price_overrides = {}
            st.session_state.bom_editor_ver += 1
            st.rerun()

        if fx_c2.button("↩️ Baz Piyasa Fiyatlarına Sıfırla", use_container_width=True):
            st.session_state.use_live_fx = False
            st.session_state.bom_price_overrides = {}
            st.session_state.bom_qty_overrides = {}
            st.session_state.bom_editor_ver += 1
            st.rerun()

        if st.session_state.use_live_fx:
            fx_i = st.session_state.fx_info
            fx_c3.info(f"**Kur:** 1 USD = `{fx_i['rate']:.2f} TL` | {fx_i['source']} ({fx_i['updated_at']})")
        else:
            fx_c3.caption("Aktif Mod: **Güncel Türkiye Baz Piyasa Fiyatları** (Tablo hücrelerinden birim fiyatları elle düzenleyebilirsiniz).")

        edited_bom_df = st.data_editor(
            bom_df_effective,
            key=f"bom_editor_{st.session_state.bom_editor_ver}",
            use_container_width=True,
            hide_index=True,
            disabled=["Kategori", "Bileşen / Model", "Kullanım Yeri", "Baz USD ($)", "Toplam Tutar (TL)"],
            column_config={
                "Adet": st.column_config.NumberColumn("Adet / Metre", min_value=0.0, step=0.5, format="%.1f"),
                "Baz USD ($)": st.column_config.NumberColumn("Baz USD ($)", format="$%.2f"),
                "Birim Fiyat (TL)": st.column_config.NumberColumn("Birim Fiyat (TL)", min_value=0.0, step=5.0, format="%.2f TL"),
                "Toplam Tutar (TL)": st.column_config.NumberColumn("Toplam Tutar (TL)", format="%.2f TL"),
            },
        )

        # Kullanıcının yaptığı birim fiyat veya adet değişikliklerini kalıcı kaydet ve toplamı güncelle
        for _idx, _row in edited_bom_df.iterrows():
            _cat = str(_row["Kategori"])
            _base_row = advisor_result["bom_df"].loc[advisor_result["bom_df"]["Kategori"] == _cat]
            if not _base_row.empty:
                _orig_p = float(_base_row["Birim Fiyat (TL)"].iloc[0])
                _orig_q = float(_base_row["Adet"].iloc[0])
                _new_p = float(_row["Birim Fiyat (TL)"])
                _new_q = float(_row["Adet"])
                if abs(_new_p - _orig_p) > 0.01:
                    st.session_state.bom_price_overrides[_cat] = _new_p
                elif _cat in st.session_state.bom_price_overrides:
                    st.session_state.bom_price_overrides.pop(_cat, None)
                if abs(_new_q - _orig_q) > 0.01:
                    st.session_state.bom_qty_overrides[_cat] = _new_q
                elif _cat in st.session_state.bom_qty_overrides:
                    st.session_state.bom_qty_overrides.pop(_cat, None)

        edited_bom_df["Toplam Tutar (TL)"] = (edited_bom_df["Adet"] * edited_bom_df["Birim Fiyat (TL)"]).round(2)
        total_bom_try = float(edited_bom_df["Toplam Tutar (TL)"].sum())
        mast_bom_try = float(
            edited_bom_df.loc[
                edited_bom_df["Kategori"].isin(["Gateway Direk & Kablo", "Tarla Direk Yükseltme"]),
                "Toplam Tutar (TL)",
            ].sum()
        )
        elec_bom_try = total_bom_try - mast_bom_try

        nd_hs = [float(r.get("h_node_m", h_node_m)) for r in network_result["nodes"]]
        if not nd_hs or len({round(v, 1) for v in nd_hs}) == 1:
            tarla_h_sub = f"{(nd_hs[0] if nd_hs else h_node_m):.1f}m"
        else:
            tarla_h_sub = f"{min(nd_hs):.1f}–{max(nd_hs):.1f}m"
        active_usd_rate = (
            float(st.session_state.fx_info["rate"])
            if (st.session_state.use_live_fx and st.session_state.fx_info.get("rate"))
            else 50.0
        )
        total_bom_usd = total_bom_try / active_usd_rate
        elec_bom_usd = elec_bom_try / active_usd_rate
        mast_bom_usd = mast_bom_try / active_usd_rate
        bm1, bm2, bm3 = st.columns(3)
        bm1.metric("Elektronik & Sensör & Kutu Toplamı", f"{elec_bom_try:,.0f} TL", f"≈ ${elec_bom_usd:,.2f} USD")
        bm2.metric("Dinamik Direk & Kablo Yükseltme Payı", f"{mast_bom_try:,.0f} TL", f"≈ ${mast_bom_usd:,.2f} USD | Ev: {h_gw_m:.1f}m | Tarla: {tarla_h_sub}")
        bm3.metric("Tahmini Toplam Sistem Maliyeti", f"{total_bom_try:,.0f} TL", f"≈ ${total_bom_usd:,.2f} USD (1$={active_usd_rate:.2f} TL)")
        st.caption(
            "Baz USD ($) birim fiyatları güncel piyasa değerlerine göre hesaplanmıştır: "
            "E32-900T20D ($13.00), E22-900T22D SX1262 ($15.80), RFM95W ($7.80), "
            "6/9/12 dBi Yönlü Yagi Antenler ($12.40 / $19.00 / $27.00)."
        )

        csv_bytes = edited_bom_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "Düzenlenen BOM Malzeme Listesini CSV İndir",
            data=csv_bytes,
            file_name="lora_cit_bom_listesi.csv",
            mime="text/csv",
            type="primary",
        )

    # SEKME 6: Saha Doğrulama (Validation)
    with tab6:
        st.subheader("Gerçek Saha Ölçümü vs. RF Simülasyon Doğrulama (Validation)")
        st.caption(
            "Sahada ölçülen gerçek RSSI (ve opsiyonel SNR / PDR) CSV verilerini yükleyerek aktif simülasyon modeliyle "
            "otomatik kıyaslayın ve RMSE / MAE doğruluk metriklerini hesaplayın."
        )

        vc1, vc2 = st.columns([1.35, 2.65], vertical_alignment="top")
        sample_val_csv = build_sample_validation_csv(network_result)
        vc1.download_button(
            "📥 Örnek Saha Ölçüm CSV Şablonu İndir",
            data=sample_val_csv.encode("utf-8-sig"),
            file_name="ornek_saha_olcum_sablonu.csv",
            mime="text/csv",
            use_container_width=True,
        )
        preview_sample = vc1.checkbox(
            "Örnek şablon verisiyle canlı önizle",
            value=False,
            key="w_val_preview_sample",
        )
        uploaded_val_csv = vc2.file_uploader(
            "Saha Ölçümü CSV Dosyası Yükle (dugum_adi / mesafe_m, olculen_rssi_dbm, opsiyonel olculen_snr_db, olculen_pdr_pct)",
            type=["csv", "txt"],
            key="w_val_csv_uploader",
        )

        val_source_bytes: bytes | str | None = None
        if uploaded_val_csv is not None:
            val_source_bytes = uploaded_val_csv.getvalue()
        elif preview_sample:
            val_source_bytes = sample_val_csv

        if val_source_bytes is not None:
            val_res = evaluate_field_validation_csv(val_source_bytes, network_result)
            if not val_res.get("ok"):
                st.error(val_res.get("error", "CSV doğrulama hatası."))
            else:
                vm1, vm2, vm3, vm4 = st.columns(4)
                vm1.metric("Eşleşen Ölçüm Noktası", f"{val_res['count']} adet")
                vm2.metric("RSSI RMSE (Kök Ort. Kare Hata)", f"{val_res['rmse_rssi_db']:.2f} dB")
                vm3.metric("RSSI MAE (Ort. Mutlak Hata)", f"{val_res['mae_rssi_db']:.2f} dB")
                vm4.metric("Ortalama Sapma (Bias)", f"{val_res['bias_rssi_db']:+.2f} dB")

                extra_m_parts = []
                if val_res.get("rmse_snr_db") is not None:
                    extra_m_parts.append(
                        f"**SNR Doğrulama:** RMSE = `{val_res['rmse_snr_db']:.2f} dB`, MAE = `{val_res['mae_snr_db']:.2f} dB`"
                    )
                if val_res.get("rmse_pdr_pct") is not None:
                    extra_m_parts.append(
                        f"**PDR Doğrulama:** RMSE = `%{val_res['rmse_pdr_pct']:.2f}`, MAE = `%{val_res['mae_pdr_pct']:.2f}`"
                    )
                if extra_m_parts:
                    st.info(" | ".join(extra_m_parts))

                vdf = val_res["comparison_df"].sort_values("Mesafe (m)").reset_index(drop=True)
                fig_val = make_subplots(
                    rows=1,
                    cols=2,
                    subplot_titles=(
                        "Mesafeye Göre Simülasyon vs. Saha Ölçümü RSSI (dBm)",
                        "1:1 Doğrulama Grafiği (Tahmin vs. Ölçülen RSSI)",
                    ),
                )
                d_vals = vdf["Mesafe (m)"].to_numpy(dtype=float)
                p_vals = vdf["Simülasyon RSSI (dBm)"].to_numpy(dtype=float)
                m_vals = vdf["Ölçülen RSSI (dBm)"].to_numpy(dtype=float)
                n_lbls = vdf["Nokta / Düğüm"].tolist()

                fig_val.add_trace(
                    go.Scatter(
                        x=np.concatenate([d_vals, d_vals[::-1]]),
                        y=np.concatenate([p_vals + shadowing_sigma_db, (p_vals - shadowing_sigma_db)[::-1]]),
                        fill="toself",
                        fillcolor="rgba(37, 99, 235, 0.14)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name=f"±1σ Gölgeleme Bandı (±{shadowing_sigma_db:.0f} dB)",
                    ),
                    row=1,
                    col=1,
                )
                fig_val.add_trace(
                    go.Scatter(
                        x=d_vals,
                        y=p_vals,
                        mode="lines+markers",
                        line=dict(color="#1D4ED8", width=2.3),
                        marker=dict(size=8),
                        text=n_lbls,
                        name="Simülasyon Tahmini (dBm)",
                    ),
                    row=1,
                    col=1,
                )
                fig_val.add_trace(
                    go.Scatter(
                        x=d_vals,
                        y=m_vals,
                        mode="markers+lines",
                        line=dict(color="#DC2626", width=1.6, dash="dot"),
                        marker=dict(size=10, symbol="diamond", color="#DC2626"),
                        text=n_lbls,
                        name="Gerçek Saha Ölçümü (dBm)",
                    ),
                    row=1,
                    col=1,
                )

                lo_xy = float(min(np.min(p_vals), np.min(m_vals)) - 5.0)
                hi_xy = float(max(np.max(p_vals), np.max(m_vals)) + 5.0)
                fig_val.add_trace(
                    go.Scatter(
                        x=[lo_xy, hi_xy],
                        y=[lo_xy, hi_xy],
                        mode="lines",
                        line=dict(color="#16A34A", width=1.8, dash="dash"),
                        name="İdeal Eşleşme (y = x)",
                    ),
                    row=1,
                    col=2,
                )
                fig_val.add_trace(
                    go.Scatter(
                        x=p_vals,
                        y=m_vals,
                        mode="markers+text",
                        text=n_lbls,
                        textposition="top center",
                        marker=dict(size=10, color="#0F172A"),
                        name="Düğüm / Ölçüm Noktaları",
                    ),
                    row=1,
                    col=2,
                )
                fig_val.update_xaxes(title_text="Mesafe (m)", row=1, col=1)
                fig_val.update_yaxes(title_text="RSSI (dBm)", row=1, col=1)
                fig_val.update_xaxes(title_text="Simülasyon RSSI (dBm)", range=[lo_xy, hi_xy], row=1, col=2)
                fig_val.update_yaxes(title_text="Ölçülen RSSI (dBm)", range=[lo_xy, hi_xy], row=1, col=2)
                fig_val.update_layout(template="plotly_white", height=420)
                st.plotly_chart(fig_val, use_container_width=True)

                st.dataframe(val_res["comparison_df"], use_container_width=True, hide_index=True)
                st.download_button(
                    "Kıyaslama Sonuç Tablosunu CSV İndir",
                    data=val_res["comparison_df"].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                    file_name="saha_dogrulama_sonuclari.csv",
                    mime="text/csv",
                )
        else:
            st.info(
                "Henüz saha ölçüm CSV dosyası yüklenmedi. Sol üstten **Örnek Saha Ölçüm CSV Şablonu İndir** butonunu "
                "kullanarak şablonu indirebilir veya **Örnek şablon verisiyle canlı önizle** kutusunu işaretleyebilirsiniz."
            )

        st.divider()
        st.caption(
            "**Faz 2 (BAP Donanım Aşaması):**\n"
            "Gerçek donanım temin edildiğinde canlı USB Seri Port / MQTT telemetri akışı bu sekmeye bağlanacaktır."
        )


if __name__ == "__main__":
    main()
