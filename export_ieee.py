"""
export_ieee.py
IEEE tek sütunlu (8,2 cm) akademik makale baskısına uygun, başlıksız, beyaz arka planlı,
Türkçe etiketli 300 DPI PNG grafikleri (fig0, fig1, fig2a, fig2b, fig3a, fig3b, fig4a,
fig4b, fig5) ve özet CSV tablolarını dışa aktarır.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
import requests
from PIL import Image

from coverage_map import build_coverage_png, compute_radial_coverage
from geo_services import DEFAULT_HEADERS, latlon_to_local_m
from rf_engine import (
    CABLE_MISC_LOSS_DB,
    LAMBDA_M,
    MODULE_PROFILES,
    SF_TABLE,
    SHADOWING_SIGMA_DB,
    calculate_daily_energy,
    calculate_toa_ms,
    clutter_to_rf_params,
    compute_crop_weissberger_loss_db,
    evaluate_network,
)


def _setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "DejaVu Sans"],
            "mathtext.fontset": "stix",
            "font.size": 9.8,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.edgecolor": "#1E293B",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 9.5,
        }
    )


def _save_ieee_fig(fig: plt.Figure, target_path: Path) -> Path:
    fig.savefig(target_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return target_path


def build_summary_tables(
    network_result: dict[str, Any],
    bom_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Ekran ve CSV dışa aktarımı için standart özet tablolarını oluşturur."""
    rows_rf = []
    rows_hop = []
    default_h_nd = float(network_result.get("params", {}).get("h_node_m", 2.5))
    for r in network_result["nodes"]:
        ds = r["direct_sim"]
        rt = r["route"]
        en = r["active_energy"]
        h_nd = round(float(r.get("h_node_m", default_h_nd)), 1)
        th = rt.get("theoretical_hop")
        if th is not None:
            th_route_str = (
                f"{th['relay_name']} (SF{th['hop1_sim']['optimal_sf']}→SF{th['hop2_sim']['optimal_sf']})"
            )
            th_margin_val: float | None = th["bottleneck_margin_db"]
            th_pdr_val: float | None = th["e2e_pdr_pct"]
        else:
            th_route_str = "— (Eve en yakın / Ara düğüm yok)"
            th_margin_val = None
            th_pdr_val = None

        rows_rf.append(
            {
                "Düğüm": r["name"],
                "Anten Boyu (m)": h_nd,
                "Mesafe (m)": r["dist_m"],
                "Azimut (°)": r["azimuth_deg"],
                "Yön": r["compass_tr"],
                "Kot Farkı Δh (m)": r["delta_h_m"],
                "Fresnel Açıklığı (%)": ds["fresnel"]["min_fresnel_pct"],
                "Tek Atlama SF": f"SF{ds['optimal_sf']}",
                "Tek Atlama RSSI (dBm)": ds["rssi_mean_dbm"],
                "Tek Atlama SNR (dB)": ds["snr_mean_db"],
                "Tek Atlama Marj (dB)": ds["link_margin_db"],
                "Tek Atlama PDR (%)": ds["pdr_pct"],
                "Aktif Rota": rt["route_type"],
                "Aktif SF": f"SF{rt['active_sf']}",
                "Aktif Marj (dB)": rt["active_margin_db"],
                "Aktif PDR (%)": rt["active_pdr_pct"],
                "Günlük Enerji (mAh/gün)": en["mah_per_day_rail"],
                "12V Akü Etkisi (%/gün)": en["battery_daily_pct"],
                "Durum": rt["status"],
            }
        )
        rows_hop.append(
            {
                "Düğüm": r["name"],
                "Anten Boyu (m)": h_nd,
                "Mesafe (m)": r["dist_m"],
                "Tek Atlama SF": f"SF{ds['optimal_sf']}",
                "Tek Atlama Marj (dB)": ds["link_margin_db"],
                "Tek Atlama PDR (%)": ds["pdr_pct"],
                "Tek Atlama ToA (ms)": ds["toa_ms"],
                "Çoklu/Aktif Rota": rt["route_type"],
                "Aktif Marj (dB)": rt["active_margin_db"],
                "Aktif PDR (%)": rt["active_pdr_pct"],
                "Aktif ToA (ms)": rt["active_toa_ms"],
                "Teorik En İyi Röle Rotası": th_route_str,
                "Teorik Röle Marjı (dB)": th_margin_val,
                "Teorik Röle PDR (%)": th_pdr_val,
                "Marj Kazancı (dB)": round(rt["active_margin_db"] - ds["link_margin_db"], 2),
                "PDR Kazancı (%)": round(rt["active_pdr_pct"] - ds["pdr_pct"], 2),
            }
        )

    sf_energy_rows = []
    for sf in range(7, 13):
        toa = calculate_toa_ms(sf)
        row = {"Yayılma Faktörü": f"SF{sf}", "Hassasiyet (dBm)": SF_TABLE[sf]["sens_dbm"], "Time-on-Air (ms)": round(toa, 2)}
        for mkey, mprof in MODULE_PROFILES.items():
            en = calculate_daily_energy(sf, mkey, is_relay=False)
            row[f"{mprof['short_label']} (mAh/gün)"] = en["mah_per_day_rail"]
            row[f"{mprof['short_label']} 12V Akü (%/gün)"] = en["battery_daily_pct"]
        sf_energy_rows.append(row)

    return {
        "tablo1_dugum_rf_ozet.csv": pd.DataFrame(rows_rf),
        "tablo2_tek_vs_coklu_atlama.csv": pd.DataFrame(rows_hop),
        "tablo3_toa_ve_enerji_sf7_sf12.csv": pd.DataFrame(sf_energy_rows),
        "tablo4_onerilen_bom_maliyet.csv": bom_df.copy(),
    }


def _latlon_to_tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def _tile_xy_to_latlon(x: float, y: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    return math.degrees(lat_rad), lon


def _fetch_esri_satellite_backdrop(
    south: float, west: float, north: float, east: float
) -> tuple[np.ndarray | None, tuple[float, float, float, float]]:
    """Esri World Imagery karolarını indirip birleştirir; başarısızsa (None, extent) döner."""
    chosen_z = 14
    for z in (15, 14, 13, 12):
        x0, y0 = _latlon_to_tile_xy(north, west, z)
        x1, y1 = _latlon_to_tile_xy(south, east, z)
        tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
        ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= 36:
            chosen_z = z
            break

    x0, y0 = _latlon_to_tile_xy(north, west, chosen_z)
    x1, y1 = _latlon_to_tile_xy(south, east, chosen_z)
    tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
    ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))

    cols = tx1 - tx0 + 1
    rows = ty1 - ty0 + 1
    canvas = Image.new("RGB", (cols * 256, rows * 256))
    ok_tiles = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{chosen_z}/{ty}/{tx}"
            try:
                resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=6.0)
                if resp.status_code == 200:
                    tile_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    canvas.paste(tile_img, ((tx - tx0) * 256, (ty - ty0) * 256))
                    ok_tiles += 1
            except Exception:
                continue

    if ok_tiles == 0:
        return None, (west, east, south, north)

    lat_top, lon_left = _tile_xy_to_latlon(tx0, ty0, chosen_z)
    lat_bot, lon_right = _tile_xy_to_latlon(tx1 + 1, ty1 + 1, chosen_z)
    return np.asarray(canvas), (lon_left, lon_right, lat_bot, lat_top)


def export_satellite_topology_png(
    network_result: dict[str, Any],
    out_path: Path,
    elevation_cache: dict | None = None,
) -> Path:
    """300 DPI tek sütunlu çalışma alanı uydu görüntüsü + RSSI kapsaması + topoloji haritası (fig0_uydu_topoloji.png)."""
    _setup_ieee_style()
    gw = network_result["gateway"]
    nodes = network_result["nodes"]
    params = network_result["params"]
    mod = MODULE_PROFILES[params.get("module_key", "E32_14DBM")]

    lats = [gw["lat"]] + [r["lat"] for r in nodes]
    lons = [gw["lon"]] + [r["lon"] for r in nodes]
    mid_lat = 0.5 * (max(lats) + min(lats))
    cos_lat = max(0.2, math.cos(math.radians(mid_lat)))
    raw_dlat = max(0.010, max(lats) - min(lats))
    raw_dlon = max(0.014, max(lons) - min(lons))

    target_ratio = 1.44
    dlat_need = raw_dlat * 1.92
    dlon_need = raw_dlon * 1.66
    final_dlat = max(dlat_need, (dlon_need * cos_lat) / target_ratio)
    final_dlon = (final_dlat * target_ratio) / cos_lat

    c_lat = 0.5 * (max(lats) + min(lats)) + 0.08 * raw_dlat
    c_lon = 0.5 * (max(lons) + min(lons))
    south, north = c_lat - 0.5 * final_dlat, c_lat + 0.5 * final_dlat
    west, east = c_lon - 0.5 * final_dlon, c_lon + 0.5 * final_dlon

    sat_img, img_ext = (None, (west, east, south, north))
    if not params.get("offline_mode"):
        sat_img, img_ext = _fetch_esri_satellite_backdrop(south, west, north, east)

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    if sat_img is not None:
        ax.imshow(sat_img, extent=img_ext, zorder=1)
    else:
        ax.set_facecolor("#EEF2F6")
        ax.grid(True, color="#CBD5E1", linestyle="--", linewidth=0.55, zorder=1)

    # Gerçek arazi RSSI kapsama katmanı (yarı şeffaf)
    max_dist = min(4500.0, max([1900.0] + [r["dist_m"] * 1.25 for r in nodes]))
    cov = compute_radial_coverage(
        gw["lat"],
        gw["lon"],
        float(params.get("h_gw_m", 6.5)),
        float(params.get("h_node_m", 2.0)),
        mod["tx_power_dbm"] + float(params.get("g_gw_dbi", 3.0)),
        float(params.get("g_node_dbi", 2.0)),
        params,
        max_dist,
        elevation_cache,
    )
    rgba, bounds = build_coverage_png(cov, "home", px=240)
    ax.imshow(
        rgba,
        extent=(bounds[0][1], bounds[1][1], bounds[0][0], bounds[1][0]),
        alpha=0.45,
        zorder=2,
    )

    node_map = {r["id"]: r for r in nodes}
    labeled_mh = False
    labeled_sh = False
    for r in nodes:
        if r["is_failed_relay"]:
            continue
        rt = r["route"]
        rid = rt["relay_id"]
        if rid is not None and rid in node_map:
            rel = node_map[rid]
            ax.plot(
                [r["lon"], rel["lon"]],
                [r["lat"], rel["lat"]],
                color="#38BDF8",
                linewidth=2.2,
                linestyle="-",
                zorder=4,
                label="Çoklu Atlama" if not labeled_mh else None,
            )
            ax.plot(
                [rel["lon"], gw["lon"]],
                [rel["lat"], gw["lat"]],
                color="#38BDF8",
                linewidth=2.2,
                linestyle="-",
                zorder=4,
            )
            labeled_mh = True
        else:
            col = "#22C55E" if rt["active_pdr_pct"] >= 95.0 else "#EF4444"
            ax.plot(
                [gw["lon"], r["lon"]],
                [gw["lat"], r["lat"]],
                color=col,
                linewidth=1.9,
                linestyle="--",
                zorder=4,
                label="Tek Atlama" if not labeled_sh else None,
            )
            labeled_sh = True

    # Ev / Ağ Geçidi
    ax.scatter(
        gw["lon"],
        gw["lat"],
        marker="^",
        s=135,
        color="#2563EB",
        edgecolors="#FFFFFF",
        linewidth=1.4,
        zorder=6,
        label="Ev / GW",
    )
    ax.annotate(
        "Ev / GW",
        (gw["lon"], gw["lat"]),
        xytext=(-8, 9),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", alpha=0.92, edgecolor="#2563EB", linewidth=0.8),
        zorder=7,
    )

    for r in nodes:
        rt = r["route"]
        is_rel = bool(r["is_acting_relay"])
        col_pt = "#0284C7" if is_rel else ("#16A34A" if rt["active_pdr_pct"] >= 95.0 else "#DC2626")
        ax.scatter(
            r["lon"],
            r["lat"],
            marker="D" if is_rel else "o",
            s=78,
            color=col_pt,
            edgecolors="#FFFFFF",
            linewidth=1.1,
            zorder=6,
        )
        x_frac = (r["lon"] - west) / max(1e-9, east - west)
        if is_rel:
            dx_off, dy_off, ha_align, va_align = 9, 7, "left", "bottom"
        elif x_frac > 0.68:
            dx_off, dy_off, ha_align, va_align = -9, -4, "right", "top"
        elif x_frac < 0.28:
            dx_off, dy_off, ha_align, va_align = 0, -10, "center", "top"
        else:
            dx_off, dy_off, ha_align, va_align = 8, -8, "left", "top"

        short_nm = r["name"].replace(" (Röle)", " (R)")
        ax.annotate(
            f"{short_nm}\n{r['dist_m']:.0f} m | SF{rt['active_sf']}",
            (r["lon"], r["lat"]),
            xytext=(dx_off, dy_off),
            textcoords="offset points",
            ha=ha_align,
            va=va_align,
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", alpha=0.92, edgecolor=col_pt, linewidth=0.8),
            zorder=7,
        )

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1.0 / cos_lat)

    # 500 m ölçek çubuğu (sol alt)
    dlon_500m = 500.0 / (111_320.0 * cos_lat)
    sx0 = west + (east - west) * 0.05
    sy0 = south + (north - south) * 0.065
    ax.plot([sx0, sx0 + dlon_500m], [sy0, sy0], color="#FFFFFF", linewidth=4.0, zorder=8)
    ax.plot([sx0, sx0 + dlon_500m], [sy0, sy0], color="#0F172A", linewidth=2.0, zorder=9)
    ax.text(
        sx0 + dlon_500m * 0.5,
        sy0 + (north - south) * 0.022,
        "500 m",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", alpha=0.88, edgecolor="none"),
        zorder=9,
    )
    # Kuzey oku (sağ alt)
    nx = east - (east - west) * 0.065
    ny = south + (north - south) * 0.075
    ax.annotate(
        "K",
        xy=(nx, ny + (north - south) * 0.10),
        xytext=(nx, ny),
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", alpha=0.90, edgecolor="#334155"),
        zorder=9,
    )

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("Boylam (°D)")
    ax.set_ylabel("Enlem (°K)")
    ax.legend(
        loc="upper right",
        fontsize=9.5,
        framealpha=0.94,
        borderpad=0.32,
        labelspacing=0.25,
        handlelength=1.5,
    )
    fig.tight_layout()
    p0 = out_path / "fig0_uydu_topoloji.png"
    return _save_ieee_fig(fig, p0)


def export_paper_summary_report(
    network_result: dict[str, Any],
    out_dir: str | Path,
    elevation_cache: dict | None = None,
) -> dict[str, Any]:
    """
    LoRa_Elektrikli_Cit_Makale_v4 içindeki tüm yer tutucuları doğrudan doldurmak üzere
    yapılandırılmış makale_ozet_verileri.txt ve makale_ozet_verileri.json üretir.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gw = network_result["gateway"]
    params = dict(network_result["params"])
    raw_nodes = [
        {
            "id": r["id"],
            "name": r["name"],
            "lat": r["lat"],
            "lon": r["lon"],
            "is_relay": r["is_relay_flag"],
            "h_node_m": r.get("h_node_m", params.get("h_node_m", 2.5)),
            "g_node_dbi": r.get("g_node_dbi", params.get("g_node_dbi", 2.0)),
        }
        for r in network_result["nodes"]
    ]
    # İlkbahar / boş tarla karşılaştırması (aynı rakım profiliyle)
    spring_params = dict(params, crop_height_m=0.0, clutter_pct=min(float(params.get("clutter_pct", 40.0)), 20.0))
    spring_res = evaluate_network(gw, raw_nodes, spring_params, elevation_cache=elevation_cache)
    spring_by_id = {r["id"]: r for r in spring_res["nodes"]}

    nodes = network_result["nodes"]
    farthest = max(nodes, key=lambda r: r["dist_m"]) if nodes else None
    relay_nodes = [r for r in nodes if r["is_acting_relay"]]
    end_nodes = [r for r in nodes if not r["is_acting_relay"]]

    far_gain_db = 0.0
    far_pdr_before = 0.0
    far_pdr_after = 0.0
    far_pdr_gain = 0.0
    if farthest is not None:
        far_gain_db = round(farthest["route"]["active_margin_db"] - farthest["direct_sim"]["link_margin_db"], 2)
        far_pdr_before = round(farthest["direct_sim"]["pdr_pct"], 1)
        far_pdr_after = round(farthest["route"]["active_pdr_pct"], 1)
        far_pdr_gain = round(far_pdr_after - far_pdr_before, 1)

    end_mahs = [r["active_energy"]["mah_per_day_rail"] for r in end_nodes] or [0.0]
    rel_mahs = [r["active_energy"]["mah_per_day_rail"] for r in relay_nodes] or [0.0]

    def _tr_num(val: float, dec: int = 2, signed: bool = False) -> str:
        fmt = f"{val:+.{dec}f}" if signed else f"{val:.{dec}f}"
        return fmt.replace(".", ",")

    node_entries = []
    for r in nodes:
        ds = r["direct_sim"]
        rt = r["route"]
        en = r["active_energy"]
        sp = spring_by_id.get(r["id"])
        sp_rssi = sp["direct_sim"]["rssi_mean_dbm"] if sp else ds["rssi_mean_dbm"]
        sp_margin = sp["direct_sim"]["link_margin_db"] if sp else ds["link_margin_db"]
        sp_fres = sp["direct_sim"]["fresnel"]["min_fresnel_pct"] if sp else ds["fresnel"]["min_fresnel_pct"]
        node_entries.append(
            {
                "name": r["name"],
                "dist_m": r["dist_m"],
                "azimuth_deg": r["azimuth_deg"],
                "compass_tr": r["compass_tr"],
                "delta_h_m": r["delta_h_m"],
                "fresnel_summer_pct": ds["fresnel"]["min_fresnel_pct"],
                "fresnel_spring_pct": sp_fres,
                "rssi_spring_dbm": sp_rssi,
                "margin_spring_db": sp_margin,
                "rssi_summer_dbm": ds["rssi_mean_dbm"],
                "direct_sf": f"SF{ds['optimal_sf']}",
                "direct_margin_db": ds["link_margin_db"],
                "direct_pdr_pct": ds["pdr_pct"],
                "active_route": rt["route_type"],
                "active_sf": f"SF{rt['active_sf']}",
                "active_margin_db": rt["active_margin_db"],
                "active_pdr_pct": rt["active_pdr_pct"],
                "margin_gain_db": round(rt["active_margin_db"] - ds["link_margin_db"], 2),
                "pdr_gain_pts": round(rt["active_pdr_pct"] - ds["pdr_pct"], 1),
                "daily_energy_mah": en["mah_per_day_rail"],
                "battery_daily_pct": en["battery_daily_pct"],
                "is_acting_relay": bool(r["is_acting_relay"]),
            }
        )

    payload = {
        "scenario": {
            "gateway": gw,
            "module_key": params.get("module_key"),
            "module_label": MODULE_PROFILES[params.get("module_key", "E32_14DBM")]["label"],
            "h_gw_m": params.get("h_gw_m"),
            "g_gw_dbi": params.get("g_gw_dbi"),
            "h_node_m": params.get("h_node_m"),
            "g_node_dbi": params.get("g_node_dbi"),
            "clutter_pct_summer": params.get("clutter_pct"),
            "clutter_pct_spring": spring_params.get("clutter_pct"),
            "crop_height_m_summer": params.get("crop_height_m"),
            "elevation_source": network_result.get("elevation_source"),
            "gw_elev_m": network_result.get("gw_elev_m"),
        },
        "ozet": {
            "farthest_node": farthest["name"] if farthest else None,
            "farthest_dist_m": farthest["dist_m"] if farthest else 0.0,
            "margin_gain_db": far_gain_db,
            "pdr_before_pct": far_pdr_before,
            "pdr_after_pct": far_pdr_after,
            "pdr_gain_pts": far_pdr_gain,
            "end_node_energy_min_mah": round(min(end_mahs), 2),
            "end_node_energy_max_mah": round(max(end_mahs), 2),
            "relay_energy_mah": round(max(rel_mahs), 2),
        },
        "nodes": node_entries,
    }

    lines = [
        "================================================================================",
        "LoRa_Elektrikli_Cit_Makale_v4 — FİNAL 4 TARLA YAZ SENARYOSU ÖZET VERİ RAPORU",
        "================================================================================",
        f"Modül: {payload['scenario']['module_label']}",
        f"Antenler: Ev h_GW={params.get('h_gw_m')} m ({params.get('g_gw_dbi')} dBi) | "
        f"Tarla h_node={params.get('h_node_m')} m ({params.get('g_node_dbi')} dBi)",
        f"Yaz Koşulu: Ürün boyu={params.get('crop_height_m')} m, Clutter=%{int(params.get('clutter_pct', 0))} | "
        f"İlkbahar Karşılaştırma: Ürün boyu=0,0 m, Clutter=%{int(spring_params['clutter_pct'])}",
        f"Rakım Kaynağı: {network_result.get('elevation_source')} (Ev Rakımı: {network_result.get('gw_elev_m')} m)",
        "",
        "--------------------------------------------------------------------------------",
        "1) ÖZET (ABSTRACT) YER TUTUCU DEĞERLERİ",
        "--------------------------------------------------------------------------------",
        f"- En Uzak Tarla ({farthest['name'] if farthest else '-'}, {farthest['dist_m'] if farthest else 0:.1f} m):",
        f"  * Link Marjı Kazancı : {_tr_num(far_gain_db, 2, signed=True)} dB "
        f"({_tr_num(farthest['direct_sim']['link_margin_db'], 2)} dB -> {_tr_num(farthest['route']['active_margin_db'], 2)} dB)" if farthest else "",
        f"  * Monte Carlo PDR    : %{_tr_num(far_pdr_before, 1)} -> %{_tr_num(far_pdr_after, 1)} "
        f"({_tr_num(far_pdr_gain, 1, signed=True)} puan)",
        f"- Günlük Enerji Tüketimi:",
        f"  * Uç Tarla Düğümleri : {_tr_num(min(end_mahs), 2)}–{_tr_num(max(end_mahs), 2)} mAh/gün",
        f"  * Ara Röle Düğümü    : {_tr_num(max(rel_mahs), 2)} mAh/gün",
        "",
        "--------------------------------------------------------------------------------",
        "2) BÖLÜM 4.1 — 4 TARLA KESİN MESAFE, AZİMUT VE KOT FARKI (Δh)",
        "--------------------------------------------------------------------------------",
    ]
    for ne in node_entries:
        lines.append(
            f"- {ne['name']}: Mesafe = {_tr_num(ne['dist_m'], 1)} m | "
            f"Azimut = {_tr_num(ne['azimuth_deg'], 1)}° ({ne['compass_tr']}) | "
            f"Kot Farkı Δh = {_tr_num(ne['delta_h_m'], 1, signed=True)} m"
        )

    lines += [
        "",
        "--------------------------------------------------------------------------------",
        "3) TABLO 3 — DÜĞÜM KONUM VE 1. FRESNEL AÇIKLIĞI",
        "--------------------------------------------------------------------------------",
        "Düğüm | Mesafe (m) | Kot Farkı Δh (m) | 1. Fresnel Açıklığı (%)",
        "------|------------|------------------|------------------------",
    ]
    for ne in node_entries:
        lines.append(
            f"{ne['name']} | {_tr_num(ne['dist_m'], 1)} | {_tr_num(ne['delta_h_m'], 1, signed=True)} | "
            f"%{_tr_num(ne['fresnel_summer_pct'], 1)}"
        )

    lines += [
        "",
        "--------------------------------------------------------------------------------",
        "4) TABLO 4 — YAZ DÖNEMİ (+14 dBm ETSI) TEK vs. ÇOKLU ATLAMA BAŞARIMI",
        "--------------------------------------------------------------------------------",
        "Düğüm | Tek Atlama SF / Marj (dB) / PDR (%) | Çoklu Atlama SF / Marj (dB) / PDR (%) | Günlük Enerji (mAh/gün)",
        "------|-------------------------------------|---------------------------------------|-------------------------",
    ]
    for ne in node_entries:
        mh_col = (
            f"{ne['active_sf']} / {_tr_num(ne['active_margin_db'], 2)} dB / %{_tr_num(ne['active_pdr_pct'], 1)} ({ne['active_route']})"
            if ne["margin_gain_db"] > 0.01
            else f"— ({ne['active_route']})"
        )
        lines.append(
            f"{ne['name']} | {ne['direct_sf']} / {_tr_num(ne['direct_margin_db'], 2)} dB / %{_tr_num(ne['direct_pdr_pct'], 1)} | "
            f"{mh_col} | {_tr_num(ne['daily_energy_mah'], 2)}"
        )

    lines += [
        "",
        "--------------------------------------------------------------------------------",
        "5) BÖLÜM 5.1 & 5.2 — İLKBAHAR vs. YAZ RSSI, FRESNEL, MARJ VE ÇOKLU ATLAMA KAZANCI",
        "--------------------------------------------------------------------------------",
    ]
    for ne in node_entries:
        rssi_drop = round(ne["rssi_spring_dbm"] - ne["rssi_summer_dbm"], 2)
        lines.append(
            f"- {ne['name']} ({_tr_num(ne['dist_m'], 1)} m): "
            f"İlkbahar RSSI={_tr_num(ne['rssi_spring_dbm'], 2)} dBm (Marj={_tr_num(ne['margin_spring_db'], 2)} dB, Fresnel=%{_tr_num(ne['fresnel_spring_pct'], 1)}) | "
            f"Yaz RSSI={_tr_num(ne['rssi_summer_dbm'], 2)} dBm (ΔRSSI=-{_tr_num(rssi_drop, 2)} dB, Tek Atlama Marj={_tr_num(ne['direct_margin_db'], 2)} dB, "
            f"Fresnel=%{_tr_num(ne['fresnel_summer_pct'], 1)}) | "
            f"Aktif Rota: {ne['active_route']} ({ne['active_sf']}, Marj={_tr_num(ne['active_margin_db'], 2)} dB, PDR=%{_tr_num(ne['active_pdr_pct'], 1)})"
        )
    if farthest is not None:
        lines.append(
            f"\n-> En Uzak Tarla ({farthest['name']}, {_tr_num(farthest['dist_m'], 1)} m) Çoklu Atlama Özeti: "
            f"SF{farthest['direct_sim']['optimal_sf']} -> SF{farthest['route']['active_sf']}, "
            f"Marj {_tr_num(farthest['direct_sim']['link_margin_db'], 2)} dB -> {_tr_num(farthest['route']['active_margin_db'], 2)} dB "
            f"({_tr_num(far_gain_db, 2, signed=True)} dB kazanç), "
            f"PDR %{_tr_num(far_pdr_before, 1)} -> %{_tr_num(far_pdr_after, 1)} "
            f"({_tr_num(far_pdr_gain, 1, signed=True)} puan artış)."
        )

    txt_path = out_path / "makale_ozet_verileri.txt"
    json_path = out_path / "makale_ozet_verileri.json"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"txt_path": str(txt_path), "json_path": str(json_path), "payload": payload}


def export_all_ieee_outputs(
    network_result: dict[str, Any],
    bom_df: pd.DataFrame,
    out_dir: str | Path = "cikti_makale",
    elevation_cache: dict | None = None,
    include_csv: bool = True,
) -> dict[str, Any]:
    """Tek sütunlu (8,2 cm) başlıksız 300 DPI IEEE grafiklerini ve (isteğe bağlı) CSV tablolarını kaydeder."""
    _setup_ieee_style()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Eski birleşik PNG dosyaları varsa temizle
    for obsolete_name in (
        "fig2_tek_vs_coklu_atlama.png",
        "fig3_toa_ve_enerji.png",
        "fig4_arazi_fresnel_profili.png",
    ):
        obs_file = out_path / obsolete_name
        if obs_file.exists():
            obs_file.unlink()

    params = network_result["params"]
    mod = MODULE_PROFILES[params.get("module_key", "E32_14DBM")]
    g_tx = float(params.get("g_node_dbi", 2.0))
    g_rx = float(params.get("g_gw_dbi", 3.0))
    h_tx = float(params.get("h_node_m", 2.0))
    h_rx = float(params.get("h_gw_m", 6.0))
    clutter_pct = float(params.get("clutter_pct", 20.0))
    crop_h = float(params.get("crop_height_m", 0.0))
    n_exp, clutter_db = clutter_to_rf_params(clutter_pct)

    generated_files: list[str] = []

    # ------------------------------------------------------------------
    # ŞEKİL 0: Çalışma Alanı Uydu Haritası & Topoloji (5.0 x 3.6, Başlıksız)
    # ------------------------------------------------------------------
    p0 = export_satellite_topology_png(network_result, out_path, elevation_cache=elevation_cache)
    generated_files.append(str(p0))

    # ------------------------------------------------------------------
    # ŞEKİL 1: Mesafe - RSSI Eğrisi (5.0 x 3.6, Başlıksız)
    # ------------------------------------------------------------------
    d_grid = np.linspace(50.0, 2500.0, 200)
    fspl_1m = 20.0 * math.log10((4.0 * math.pi) / LAMBDA_M)
    eirp_total = mod["tx_power_dbm"] + g_tx + g_rx

    rssi_spring = eirp_total - (fspl_1m + 10.0 * n_exp * np.log10(d_grid) + clutter_db + CABLE_MISC_LOSS_DB)
    n_sum, clutter_sum_db = clutter_to_rf_params(min(100.0, clutter_pct + 20.0))
    crop_losses_sum = np.array([compute_crop_weissberger_loss_db(d, 2.0, h_tx, h_rx) for d in d_grid])
    rssi_summer = eirp_total - (
        fspl_1m + 10.0 * n_sum * np.log10(d_grid) + clutter_sum_db + crop_losses_sum + CABLE_MISC_LOSS_DB
    )

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot(d_grid, rssi_spring, color="#1D4ED8", linewidth=2.0, label=f"İlkbahar / Boş Tarla (n={n_exp:.2f})")
    ax.fill_between(
        d_grid,
        rssi_spring - SHADOWING_SIGMA_DB,
        rssi_spring + SHADOWING_SIGMA_DB,
        color="#1D4ED8",
        alpha=0.14,
        label="±4 dB Log-Normal Gölgeleme",
    )
    ax.plot(d_grid, rssi_summer, color="#D97706", linewidth=2.0, linestyle="-.", label="Yaz (2 m Mısır / Yoğun Bitki)")

    # SF eşik çizgileri ve eğrilerle çakışmayan sol-alt temiz etiketler
    sf_specs = [
        (7, "#16A34A", 0.9, "bottom"),
        (9, "#0284C7", 0.9, "bottom"),
        (10, "#7C3AED", -0.9, "top"),
        (12, "#DC2626", -0.9, "top"),
    ]
    for sf, col, dy_db, va_mode in sf_specs:
        sens = SF_TABLE[sf]["sens_dbm"]
        ax.axhline(sens, color=col, linestyle=":", linewidth=1.15, alpha=0.92)
        ax.text(
            80.0,
            sens + dy_db,
            f"SF{sf} ({sens:.0f} dBm)",
            color=col,
            fontsize=9.0,
            ha="left",
            va=va_mode,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", alpha=0.84, edgecolor="none"),
            zorder=4,
        )

    active_nodes = [r for r in network_result["nodes"] if not r["is_failed_relay"]]
    sorted_for_fig1 = sorted(active_nodes, key=lambda item: (item["dist_m"], item["direct_sim"]["rssi_mean_dbm"]))
    sf_lines_dbm = [SF_TABLE[sf]["sens_dbm"] for sf, _, _, _ in sf_specs]
    placed_boxes_fig1: list[tuple[float, float, float, float, float, float]] = []

    for r in sorted_for_fig1:
        d_val = float(r["dist_m"])
        rssi_val = float(r["direct_sim"]["rssi_mean_dbm"])
        ax.scatter(
            d_val,
            rssi_val,
            color="#0F172A",
            s=52,
            zorder=6,
            edgecolors="#FFFFFF",
            linewidth=0.9,
        )
        lbl_txt = r["name"].replace(" (Röle)", " (R)")
        hw_m = 0.5 * (len(lbl_txt) * 44.0 + 75.0)
        hh_db = 2.25

        # Aday veri-koordinatı merkezleri (dx_m, dy_db)
        cand_centers = [
            (-hw_m - 75.0, 1.5),
            (hw_m + 75.0, 1.5),
            (-hw_m - 60.0, -1.5),
            (hw_m + 65.0, -1.5),
            (-90.0, 26.5),
            (130.0, 20.5),
            (0.0, 24.0),
            (180.0, 16.0),
            (-150.0, 23.0),
            (0.0, -11.0),
        ]
        # Ayrıca SF7 (-123) ile SF9 (-129) orta koridoru (-126.0 dBm) yakın adayları
        for dx_c in (-hw_m - 65.0, hw_m + 65.0, -hw_m - 130.0, hw_m + 130.0):
            cand_centers.append((dx_c, -126.0 - rssi_val))
        # Ve mavi gölge bandının üstündeki açık alan adayları
        for dx_c, extra_up in ((-155.0, 9.0), (-85.0, 10.5), (0.0, 10.5), (145.0, 9.5), (235.0, 9.5)):
            tx_try = np.clip(d_val + dx_c, 95.0 + hw_m, 2490.0 - hw_m)
            sp_at_tx = float(np.interp(tx_try, d_grid, rssi_spring))
            cand_centers.append((tx_try - d_val, (sp_at_tx + SHADOWING_SIGMA_DB + extra_up) - rssi_val))

        best_tx, best_ty = d_val + 110.0, rssi_val + 8.0
        best_pen = 1e12
        for dx_m, dy_db_c in cand_centers:
            tx = float(np.clip(d_val + dx_m, 90.0 + hw_m, 2495.0 - hw_m))
            ty = float(np.clip(rssi_val + dy_db_c, -143.0 + hh_db, -63.0 - hh_db))
            x0_b, x1_b = tx - hw_m, tx + hw_m
            y0_b, y1_b = ty - hh_db, ty + hh_db

            pen = 0.0
            # Sağ üst lejant bölgesi ve sol alt SF etiket bölgesi cezası
            if x1_b > 1180.0 and y1_b > -86.0:
                pen += 5000.0
            if x0_b < 640.0 and y0_b < -118.0:
                pen += 5000.0

            # Mavi eğri + ±4 dB gölge bandı ve turuncu yaz eğrisi çakışma kontrolü
            xs_chk = np.linspace(x0_b, x1_b, 9)
            sp_vals = np.interp(xs_chk, d_grid, rssi_spring)
            su_vals = np.interp(xs_chk, d_grid, rssi_summer)
            if np.any((y1_b > sp_vals - SHADOWING_SIGMA_DB - 0.8) & (y0_b < sp_vals + SHADOWING_SIGMA_DB + 0.8)):
                pen += 1200.0
            if np.any((y1_b > su_vals - 1.3) & (y0_b < su_vals + 1.3)):
                pen += 1200.0

            # Yatay SF noktalı çizgileriyle çakışma kontrolü
            for s_line in sf_lines_dbm:
                if (y0_b - 0.45) <= s_line <= (y1_b + 0.45):
                    pen += 800.0

            # Önceki düğüm etiket kutuları ve oklarıyla çakışma kontrolü
            for px0, px1, py0, py1, pdx, pdy in placed_boxes_fig1:
                if not (x1_b + 45.0 < px0 or x0_b - 45.0 > px1 or y1_b + 1.4 < py0 or y0_b - 1.4 > py1):
                    pen += 3000.0
                # Ok kesişimi cezası (sol noktanın etiketi sağda, sağ noktanın etiketi solda kalmasın)
                ptx = 0.5 * (px0 + px1)
                if (tx - ptx) * (d_val - pdx) <= 0:
                    pen += 4500.0

            # Noktaya yakınlık tercihi
            dist_norm = math.hypot((tx - d_val) / 220.0, (ty - rssi_val) / 7.5)
            pen += dist_norm
            if pen < best_pen:
                best_pen = pen
                best_tx, best_ty = tx, ty

        placed_boxes_fig1.append(
            (best_tx - hw_m, best_tx + hw_m, best_ty - hh_db, best_ty + hh_db, d_val, rssi_val)
        )
        ax.annotate(
            lbl_txt,
            (d_val, rssi_val),
            xytext=(best_tx, best_ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", alpha=0.92, edgecolor="#94A3B8", linewidth=0.65),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9, shrinkA=2, shrinkB=4),
            zorder=7,
        )

    ax.set_xlabel("Mesafe (m)")
    ax.set_ylabel("Alınan Sinyal Gücü, RSSI (dBm)")
    ax.set_xlim(50, 2550)
    ax.set_ylim(-146, -60)
    ax.grid(True)
    ax.legend(
        loc="upper right",
        fontsize=9.5,
        framealpha=0.94,
        borderpad=0.35,
        labelspacing=0.28,
        handlelength=1.6,
    )
    fig.tight_layout()
    p1 = out_path / "fig1_rssi_mesafe.png"
    _save_ieee_fig(fig, p1)
    generated_files.append(str(p1))

    # ------------------------------------------------------------------
    # ŞEKİL 2a & 2b: Link Marjı ve Monte Carlo PDR (Ayrı Tek-Panel 4.8 x 3.3)
    # ------------------------------------------------------------------
    names = [r["name"].replace(" (Röle)", "\n(Röle)") for r in active_nodes]
    x = np.arange(len(names))
    w = 0.36
    d_margins = [r["direct_sim"]["link_margin_db"] for r in active_nodes]
    a_margins = [r["route"]["active_margin_db"] for r in active_nodes]
    d_pdrs = [r["direct_sim"]["pdr_pct"] for r in active_nodes]
    a_pdrs = [r["route"]["active_pdr_pct"] for r in active_nodes]

    # Fig 2a: Link Marjı
    fig2a, ax2a = plt.subplots(figsize=(4.8, 3.3))
    if active_nodes:
        b_d = ax2a.bar(x - w / 2, d_margins, width=w, color="#94A3B8", edgecolor="#334155", label="Tek Atlama")
        b_a = ax2a.bar(x + w / 2, a_margins, width=w, color="#1D4ED8", edgecolor="#0F172A", label="Çoklu Atlama / Aktif")
        ax2a.axhline(10.0, color="#16A34A", linestyle="--", linewidth=1.3, label="Güvenli Sınır (10 dB)")
        for b, val in zip(b_d, d_margins):
            ax2a.text(
                b.get_x() + b.get_width() / 2,
                max(0.0, val) + 0.35,
                f"{val:.1f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=9.0,
                color="#334155",
            )
        for b, val in zip(b_a, a_margins):
            ax2a.text(
                b.get_x() + b.get_width() / 2,
                max(0.0, val) + 0.35,
                f"{val:.1f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#0F172A",
            )
        ax2a.set_xticks(x)
        ax2a.set_xticklabels(names)
        ax2a.set_ylabel("Link Marjı (dB)")
        y_top = max(max(d_margins), max(a_margins), 12.0)
        y_bot = min(0.0, min(d_margins), min(a_margins))
        ax2a.set_ylim(y_bot - (2.0 if y_bot < 0 else 0.0), y_top * 1.62)
        ax2a.grid(True, axis="y")
        ax2a.legend(
            loc="upper right",
            fontsize=9.5,
            framealpha=0.95,
            borderpad=0.32,
            labelspacing=0.25,
        )
    else:
        ax2a.text(0.5, 0.5, "Aktif düğüm yok", ha="center", va="center")
    fig2a.tight_layout()
    p2a = out_path / "fig2a_link_marji.png"
    _save_ieee_fig(fig2a, p2a)
    generated_files.append(str(p2a))

    # Fig 2b: Monte Carlo PDR
    fig2b, ax2b = plt.subplots(figsize=(4.8, 3.3))
    if active_nodes:
        bp_d = ax2b.bar(x - w / 2, d_pdrs, width=w, color="#CBD5E1", edgecolor="#334155", label="Tek Atlama")
        bp_a = ax2b.bar(x + w / 2, a_pdrs, width=w, color="#0D9488", edgecolor="#0F172A", label="Çoklu Atlama / Aktif")
        ax2b.axhline(95.0, color="#16A34A", linestyle="--", linewidth=1.3, label="Hedef PDR (%95)")
        for b, val in zip(bp_d, d_pdrs):
            ax2b.text(
                b.get_x() + b.get_width() / 2,
                val + 1.4,
                f"{val:.1f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=9.0,
                color="#334155",
            )
        for b, val in zip(bp_a, a_pdrs):
            ax2b.text(
                b.get_x() + b.get_width() / 2,
                val + 1.4,
                f"{val:.1f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#0F172A",
            )
        ax2b.set_xticks(x)
        ax2b.set_xticklabels(names)
        ax2b.set_ylabel("Paket İletim Oranı, PDR (%)")
        ax2b.set_yticks([0, 20, 40, 60, 80, 100])
        ax2b.set_ylim(0, 156)
        ax2b.grid(True, axis="y")
        ax2b.legend(
            loc="upper right",
            fontsize=9.5,
            framealpha=0.95,
            borderpad=0.32,
            labelspacing=0.25,
        )
    else:
        ax2b.text(0.5, 0.5, "Aktif düğüm yok", ha="center", va="center")
    fig2b.tight_layout()
    p2b = out_path / "fig2b_monte_carlo_pdr.png"
    _save_ieee_fig(fig2b, p2b)
    generated_files.append(str(p2b))

    # ------------------------------------------------------------------
    # ŞEKİL 3a & 3b: Time-on-Air ve Günlük Enerji (Ayrı Tek-Panel 4.8 x 3.3)
    # ------------------------------------------------------------------
    sfs = list(range(7, 13))
    toas = [calculate_toa_ms(sf) for sf in sfs]

    # Fig 3a: Time-on-Air
    fig3a, ax3a = plt.subplots(figsize=(4.8, 3.3))
    bars = ax3a.bar([f"SF{s}" for s in sfs], toas, color="#2563EB", edgecolor="#0F172A", width=0.55)
    for b, val in zip(bars, toas):
        ax3a.text(
            b.get_x() + b.get_width() / 2,
            val + 26,
            f"{val:.1f}".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
        )
    ax3a.set_xlabel("Yayılma Faktörü (SF)")
    ax3a.set_ylabel("Hava Süresi, ToA (ms)")
    ax3a.set_ylim(0, max(toas) * 1.22)
    ax3a.grid(True, axis="y")
    fig3a.tight_layout()
    p3a = out_path / "fig3a_toa.png"
    _save_ieee_fig(fig3a, p3a)
    generated_files.append(str(p3a))

    # Fig 3b: Günlük Enerji Tüketimi (Makale 3 ana E32 modu + seçili modül farklıysa ek sütun)
    fig3b, ax3b = plt.subplots(figsize=(4.8, 3.3))
    x_sf = np.arange(len(sfs))
    active_mk = str(params.get("module_key", "E32_14DBM"))
    fig3b_keys = ["E32_14DBM", "E32_20DBM", "E32_30DBM"]
    if active_mk in MODULE_PROFILES and active_mk not in fig3b_keys:
        fig3b_keys.append(active_mk)
    n_mods = len(fig3b_keys)
    w3 = 0.25 if n_mods <= 3 else round(0.80 / n_mods, 3)
    colors3 = {
        "E32_14DBM": "#16A34A",
        "E32_20DBM": "#D97706",
        "E32_30DBM": "#DC2626",
    }
    max_mah = 1.0
    for idx_m, mkey in enumerate(fig3b_keys):
        mprof = MODULE_PROFILES[mkey]
        mahs = [calculate_daily_energy(sf, mkey, is_relay=False)["mah_per_day_rail"] for sf in sfs]
        max_mah = max(max_mah, max(mahs))
        offset_x = (idx_m - (n_mods - 1) / 2.0) * w3
        ax3b.bar(
            x_sf + offset_x,
            mahs,
            width=w3,
            color=colors3.get(mkey, mprof.get("color", "#0284C7")),
            edgecolor="#0F172A",
            linewidth=0.6,
            label=mprof["short_label"],
        )
    ax3b.set_xticks(x_sf)
    ax3b.set_xticklabels([f"SF{s}" for s in sfs])
    ax3b.set_xlabel("Yayılma Faktörü (SF)")
    ax3b.set_ylabel("Günlük Tüketim (mAh/gün)")
    ax3b.set_ylim(0, max_mah * 1.20)
    ax3b.grid(True, axis="y")
    ax3b.legend(
        loc="upper left",
        fontsize=9.5,
        framealpha=0.95,
        borderpad=0.32,
        labelspacing=0.25,
    )
    fig3b.tight_layout()
    p3b = out_path / "fig3b_gunluk_enerji.png"
    _save_ieee_fig(fig3b, p3b)
    generated_files.append(str(p3b))

    # ------------------------------------------------------------------
    # ŞEKİL 4a & 4b: Arazi Kesiti & 1. Fresnel Bölgesi (2'şerli 2x1 Dikey, 4.8 x 5.2)
    # ------------------------------------------------------------------
    plot_nodes = active_nodes[:6] if active_nodes else []
    pair_specs: list[tuple[str, list[dict[str, Any]]]] = [
        ("fig4a_fresnel_t1_t2.png", plot_nodes[0:2]),
    ]
    if len(plot_nodes) > 2:
        pair_specs.append(("fig4b_fresnel_t3_t4.png", plot_nodes[2:4]))
    if len(plot_nodes) > 4:
        pair_specs.append(("fig4c_fresnel_t5_t6.png", plot_nodes[4:6]))

    for fname_f4, pair_nodes in pair_specs:
        nrows_f4 = max(1, len(pair_nodes))
        fsize_f4 = (4.8, 5.2) if nrows_f4 == 2 else (4.8, 2.8)
        fig4, axes4 = plt.subplots(nrows_f4, 1, figsize=fsize_f4, squeeze=False)
        flat_axes4 = axes4.flatten()

        if not pair_nodes:
            flat_axes4[0].text(0.5, 0.5, "Aktif düğüm yok", ha="center", va="center")
        for idx_local, r in enumerate(pair_nodes):
            ax4 = flat_axes4[idx_local]
            fr = r["direct_sim"]["fresnel"]
            d_m = fr["distances_m"]
            ground = fr["ground_with_bulge"]
            obst = fr["obstacle_elev"]
            los = fr["los_elev"]
            f_low = fr["fresnel_lower"]
            f60_low = fr["fresnel60_lower"]

            y_base = float(min(np.min(ground) - 3.0, np.min(f_low) - 1.8))
            ax4.fill_between(d_m, y_base, ground, color="#D6B88D", alpha=0.78, label="Gerçek Arazi")
            if crop_h > 0.05:
                crop_lbl = f"Ürün ({crop_h:.1f} m)".replace(".", ",")
                ax4.fill_between(d_m, ground, obst, color="#65A30D", alpha=0.58, label=crop_lbl)
            ax4.plot(d_m, los, color="#1D4ED8", linewidth=1.8, label="Görüş Hattı (LoS)")
            ax4.plot(d_m, f_low, color="#DC2626", linestyle="--", linewidth=1.2, label="1. Fresnel (%100)")
            ax4.plot(d_m, f60_low, color="#EA580C", linestyle=":", linewidth=1.25, label="%60 Fresnel")

            dh_val = float(r["delta_h_m"])
            dh_str = (
                f"{int(round(dh_val)):+d} m"
                if abs(dh_val - round(dh_val)) < 0.05
                else f"{dh_val:+.1f}".replace(".", ",") + " m"
            )
            fres_val = float(fr["min_fresnel_pct"])
            fres_str = (
                f"-{abs(fres_val):.1f}".replace(".", ",").replace("-", "-%")
                if fres_val < 0
                else f"%{fres_val:.1f}".replace(".", ",")
            )
            short_nm = r["name"].replace(" (Röle)", " (R)")
            ax4.set_title(
                f"{short_nm} ({r['dist_m']:.0f} m, Δh={dh_str}, Fresnel={fres_str})",
                fontsize=10.0,
                fontweight="bold",
                pad=5,
            )
            ax4.set_xlabel("Mesafe (m)")
            ax4.set_ylabel("Rakım (m)")
            y_top_data = float(max(np.max(los), np.max(obst)))
            y_span = max(10.0, y_top_data - y_base)
            headroom = 0.68 if idx_local == 0 else 0.15
            ax4.set_ylim(y_base, y_top_data + y_span * headroom)
            ax4.grid(True)
            if idx_local == 0:
                ax4.legend(
                    loc="upper left",
                    ncol=2,
                    fontsize=9.5,
                    framealpha=0.94,
                    borderpad=0.28,
                    labelspacing=0.22,
                    columnspacing=0.8,
                    handlelength=1.4,
                )

        fig4.tight_layout(h_pad=1.15)
        p4_part = out_path / fname_f4
        _save_ieee_fig(fig4, p4_part)
        generated_files.append(str(p4_part))

    # ------------------------------------------------------------------
    # ŞEKİL 5: 2B Mekansal Kapsama Isı Haritası & Topoloji (5.0 x 4.2, Başlıksız)
    # ------------------------------------------------------------------
    gw = network_result["gateway"]
    node_xy = []
    for r in network_result["nodes"]:
        xm, ym = latlon_to_local_m(r["lat"], r["lon"], gw["lat"], gw["lon"])
        node_xy.append((r, xm, ym))

    max_extent = max([1900.0] + [max(abs(xm), abs(ym)) * 1.25 for _, xm, ym in node_xy])
    gx = np.linspace(-max_extent, max_extent, 160)
    gy = np.linspace(-max_extent, max_extent, 160)
    XX, YY = np.meshgrid(gx, gy)
    dist_grid = np.maximum(np.sqrt(XX ** 2 + YY ** 2), 5.0)
    rssi_grid = eirp_total - (fspl_1m + 10.0 * n_exp * np.log10(dist_grid) + clutter_db + CABLE_MISC_LOSS_DB)

    for r, xm, ym in node_xy:
        if r["is_acting_relay"] and not r["is_failed_relay"]:
            d_rel = np.maximum(np.sqrt((XX - xm) ** 2 + (YY - ym) ** 2), 5.0)
            rssi_rel = (mod["tx_power_dbm"] + g_tx + g_tx) - (
                fspl_1m + 10.0 * n_exp * np.log10(d_rel) + clutter_db + CABLE_MISC_LOSS_DB
            )
            rssi_grid = np.maximum(rssi_grid, rssi_rel)

    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    cf = ax.contourf(
        XX,
        YY,
        np.clip(rssi_grid, -145.0, -70.0),
        levels=np.linspace(-145.0, -70.0, 16),
        cmap="RdYlGn",
        alpha=0.82,
    )
    cbar = fig.colorbar(cf, ax=ax, shrink=0.88, pad=0.03)
    cbar.set_label("Tahmini RSSI (dBm)", fontsize=11.0, fontweight="bold")
    cbar.ax.tick_params(labelsize=9.8)

    ax.contour(
        XX,
        YY,
        rssi_grid,
        levels=[-137.0, -132.0, -123.0],
        colors=["#991B1B", "#B45309", "#166534"],
        linewidths=1.0,
        linestyles="--",
    )

    # Gateway
    ax.scatter(
        0,
        0,
        marker="^",
        s=130,
        color="#1D4ED8",
        edgecolors="#FFFFFF",
        linewidth=1.3,
        zorder=6,
        label="Ev / Ağ Geçidi",
    )
    mean_ym = float(np.mean([ym for _, _, ym in node_xy])) if node_xy else -1.0
    gw_dy = 11 if mean_ym <= 0 else -12
    gw_va = "bottom" if mean_ym <= 0 else "top"
    ax.annotate(
        "Ev (GW)",
        (0, 0),
        xytext=(0, gw_dy),
        textcoords="offset points",
        ha="center",
        va=gw_va,
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", alpha=0.90, edgecolor="#1D4ED8", linewidth=0.8),
        zorder=7,
    )

    pos_map = {r["id"]: (xm, ym) for r, xm, ym in node_xy}
    # Her düğüme bağlı hat yönlerini topla ki etiket kutuları çizgilerin üstüne binmesin
    ray_dirs: dict[int, list[tuple[float, float]]] = {r["id"]: [] for r, _, _ in node_xy}
    for r, xm, ym in node_xy:
        if r["is_failed_relay"]:
            continue
        rid = r["route"]["relay_id"]
        if rid is not None and rid in pos_map:
            rxm, rym = pos_map[rid]
            dx1, dy1 = rxm - xm, rym - ym
            n1 = math.hypot(dx1, dy1) or 1.0
            ray_dirs[r["id"]].append((dx1 / n1, dy1 / n1))
            ray_dirs[rid].append((-dx1 / n1, -dy1 / n1))
            n2 = math.hypot(rxm, rym) or 1.0
            ray_dirs[rid].append((-rxm / n2, -rym / n2))
        else:
            n0 = math.hypot(xm, ym) or 1.0
            ray_dirs[r["id"]].append((-xm / n0, -ym / n0))

    cand_dirs = [
        (0.0, -1.0, (0, -11), "center", "top"),
        (-1.0, 0.0, (-10, 0), "right", "center"),
        (0.707, 0.707, (10, 9), "left", "bottom"),
        (-0.707, -0.707, (-9, -9), "right", "top"),
        (0.0, 1.0, (0, 11), "center", "bottom"),
        (1.0, 0.0, (10, 0), "left", "center"),
        (-0.707, 0.707, (-9, 9), "right", "bottom"),
        (0.707, -0.707, (9, -9), "left", "top"),
    ]

    for r, xm, ym in node_xy:
        rid = r["route"]["relay_id"]
        if r["is_failed_relay"]:
            col_box = "#DC2626"
            ax.scatter(xm, ym, marker="X", s=105, color="#DC2626", edgecolors="#FFFFFF", zorder=6)
        elif rid is not None and rid in pos_map:
            col_box = "#0284C7"
            rxm, rym = pos_map[rid]
            ax.plot([xm, rxm], [ym, rym], color="#0284C7", linewidth=2.0, linestyle="-", zorder=4)
            ax.plot([rxm, 0], [rym, 0], color="#0284C7", linewidth=2.0, linestyle="-", zorder=4)
            ax.scatter(xm, ym, marker="o", s=82, color="#0284C7", edgecolors="#FFFFFF", linewidth=1.1, zorder=6)
        else:
            is_rel_node = bool(r["is_acting_relay"])
            col_box = "#0284C7" if is_rel_node else (
                "#16A34A" if r["route"]["active_pdr_pct"] >= 95.0 else "#DC2626"
            )
            col_line = "#16A34A" if r["route"]["active_pdr_pct"] >= 95.0 else "#DC2626"
            ax.plot([xm, 0], [ym, 0], color=col_line, linewidth=1.6, linestyle="--", alpha=0.90, zorder=4)
            ax.scatter(
                xm,
                ym,
                marker="D" if is_rel_node else "o",
                s=84,
                color=col_box,
                edgecolors="#FFFFFF",
                linewidth=1.1,
                zorder=6,
            )

        best_choice = cand_dirs[0]
        best_score = -1e9
        rays = ray_dirs.get(r["id"], [])
        for ux, uy, off_pt, ha_c, va_c in cand_dirs:
            # Bağlı hatlardan açısal uzaklık (1 - max cos_sim)
            if rays:
                max_dot = max(ux * rx + uy * ry for rx, ry in rays)
            else:
                max_dot = -1.0
            angle_clearance = 1.0 - max_dot
            # Kenar taşma cezası
            proj_x = xm + ux * (max_extent * 0.34)
            proj_y = ym + uy * (max_extent * 0.24)
            edge_pen = 0.0
            if abs(proj_x) > max_extent * 0.88:
                edge_pen += 2.5
            if abs(proj_y) > max_extent * 0.88:
                edge_pen += 2.5
            score = angle_clearance - edge_pen
            if score > best_score:
                best_score = score
                best_choice = (ux, uy, off_pt, ha_c, va_c)

        _, _, off_xy, ha_f5, va_f5 = best_choice
        ax.annotate(
            f"{r['name'].replace(' (Röle)', ' (R)')}\n({r['dist_m']:.0f} m)",
            (xm, ym),
            xytext=off_xy,
            textcoords="offset points",
            ha=ha_f5,
            va=va_f5,
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", alpha=0.90, edgecolor=col_box, linewidth=0.75),
            zorder=7,
        )

    ax.set_xlim(-max_extent, max_extent)
    ax.set_ylim(-max_extent, max_extent)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Doğu–Batı Mesafesi (m)")
    ax.set_ylabel("Kuzey–Güney Mesafesi (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.94, borderpad=0.32)
    fig.tight_layout()
    p5 = out_path / "fig5_kapsama_haritasi.png"
    _save_ieee_fig(fig, p5)
    generated_files.append(str(p5))

    # CSV Tabloları
    tables = build_summary_tables(network_result, bom_df)
    if include_csv:
        for fname, df in tables.items():
            csv_path = out_path / fname
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            generated_files.append(str(csv_path))

    return {
        "out_dir": str(out_path.resolve()),
        "files": generated_files,
        "tables": tables,
    }
