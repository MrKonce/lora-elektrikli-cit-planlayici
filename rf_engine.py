"""
rf_engine.py
868 MHz (EU868) LoRa yayılım, 1. Fresnel Bölgesi ve ITU-R P.526 kırınım analizi,
ITU-R P.833 / Weissberger bitki zayıflaması, 1000 tekrarlı Monte Carlo (seed=42),
Çoklu Atlama (Multi-Hop) ve Röle Arıza (Failover) optimizasyonu,
Semtech SX1276 Time-on-Air / ESP32 enerji modeli ve Otomatik Donanım & BOM Öneri Motoru.
"""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pandas as pd

try:
    import streamlit as st

    _cache_data = st.cache_data
except Exception:  # pragma: no cover
    def _cache_data(*_a: Any, **_kw: Any):  # type: ignore[misc]
        return lambda fn: fn

from geo_services import (
    azimuth_to_compass_tr,
    calculate_azimuth_deg,
    get_link_elevation_profile,
    haversine_distance_m,
)

FREQ_MHZ = 868.0
FREQ_GHZ = 0.868
SPEED_OF_LIGHT = 299_792_458.0
LAMBDA_M = SPEED_OF_LIGHT / (FREQ_MHZ * 1e6)
EFFECTIVE_EARTH_RADIUS_M = (4.0 / 3.0) * 6_371_000.0

BW_HZ = 125_000.0
CR_IDX = 1  # Coding Rate 4/5 -> CR=1 in SX1276 formula
PAYLOAD_BYTES = 16
PREAMBLE_LEN = 8
NOISE_FIGURE_DB = 6.0
NOISE_FLOOR_DBM = -174.0 + 10.0 * math.log10(BW_HZ) + NOISE_FIGURE_DB  # -117.03 dBm

RANDOM_SEED = 42
MONTE_CARLO_TRIALS = 1000
SHADOWING_SIGMA_DB = 4.0
CABLE_MISC_LOSS_DB = 1.5
BATTERY_12V_MAH = 7000.0  # 12V 7Ah elektrikli çit aküsü
BASE_USD_TRY = 50.0
MAX_ANTENNA_HEIGHT_M = 50.0
ETSI_MAX_ERP_DBM = 14.0
ETSI_MAX_EIRP_DBM = 16.15  # 14.0 dBm ERP + 2.15 dB (dipol -> izotropik)

MONTE_CARLO_OPTIONS: dict[int, str] = {
    1000: "1.000 (Makale)",
    10000: "10.000",
    100000: "100.000",
    1000000: "1.000.000",
}

SHADOWING_SIGMA_OPTIONS: dict[float, str] = {
    4.0: "4 dB (Kırsal / Makale)",
    6.0: "6 dB (Yarı Kentsel)",
    8.0: "8 dB (Yoğun Şehir)",
}

TARGET_MARGIN_OPTIONS: dict[float, str] = {
    10.0: "10 dB (Standart / Makale)",
    15.0: "15 dB (Yüksek Güvenilirlik)",
}

GW_ANTENNA_OPTIONS: dict[int, str] = {
    3: "3 dBi Omni Anten",
    5: "5 dBi Omni Anten",
    8: "8 dBi Yüksek Kazançlı Omni",
    6: "6 dBi Yönlü Yagi Anten",
    9: "9 dBi Yönlü Yagi Anten",
    12: "12 dBi Yönlü Yagi Anten",
}

NODE_ANTENNA_OPTIONS: dict[int, str] = {
    2: "2 dBi Omni Anten",
    3: "3 dBi Omni Anten",
    5: "5 dBi Omni Anten",
    6: "6 dBi Yönlü Yagi Anten",
    9: "9 dBi Yönlü Yagi Anten",
    12: "12 dBi Yönlü Yagi Anten",
}

MARKET_PRICES_TRY: dict[str, float] = {
    "ESP32": 435.0,
    "E32_T20D": 650.0,
    "E32_T30D": 1150.0,
    "E22_T22D": 790.0,
    "RFM95W": 390.0,
    "ANT_2DBI": 210.0,
    "ANT_3_5DBI": 290.0,
    "ANT_8DBI": 780.0,
    "ANT_YAGI_6DBI": 620.0,
    "ANT_YAGI_9DBI": 950.0,
    "ANT_YAGI_12DBI": 1350.0,
    "MP1584": 55.0,
    "SENSOR_KIT": 140.0,
    "IP65_BOX": 260.0,
    "GW_MAST_PER_M": 120.0,
    "NODE_MAST_PER_M": 65.0,
    "RELAY_SOLAR_5W": 550.0,
}

SF_TABLE: dict[int, dict[str, float]] = {
    7: {"sens_dbm": -123.0, "snr_req_db": -7.5},
    8: {"sens_dbm": -126.0, "snr_req_db": -10.0},
    9: {"sens_dbm": -129.0, "snr_req_db": -12.5},
    10: {"sens_dbm": -132.0, "snr_req_db": -15.0},
    11: {"sens_dbm": -134.5, "snr_req_db": -17.5},
    12: {"sens_dbm": -137.0, "snr_req_db": -20.0},
}

MODULE_PROFILES: dict[str, dict[str, Any]] = {
    "E32_14DBM": {
        "key": "E32_14DBM",
        "label": "E32-900T20D (SX1276 ETSI Yasal Mod: +14 dBm)",
        "short_label": "E32-900T20D (+14 dBm)",
        "part_name": "Ebyte E32-900T20D (SX1276, +14 dBm ETSI Modu)",
        "chipset": "SX1276",
        "tx_power_dbm": 14.0,
        "tx_ma": 85.0,
        "rx_ma": 14.0,
        "sens_offset_db": 0.0,
        "v_rail": 3.3,
        "cost_try": MARKET_PRICES_TRY["E32_T20D"],
        "etsi_legal": True,
        "color": "#16A34A",
    },
    "E32_20DBM": {
        "key": "E32_20DBM",
        "label": "E32-900T20D (SX1276 Yüksek Güç: +20 dBm / 100 mW)",
        "short_label": "E32-900T20D (+20 dBm)",
        "part_name": "Ebyte E32-900T20D (SX1276, +20 dBm / 100 mW)",
        "chipset": "SX1276",
        "tx_power_dbm": 20.0,
        "tx_ma": 120.0,
        "rx_ma": 14.0,
        "sens_offset_db": 0.0,
        "v_rail": 5.0,
        "cost_try": MARKET_PRICES_TRY["E32_T20D"],
        "etsi_legal": False,
        "color": "#D97706",
    },
    "E32_30DBM": {
        "key": "E32_30DBM",
        "label": "E32-900T30D (SX1276 Uzun Menzil: +30 dBm / 1 W)",
        "short_label": "E32-900T30D (+30 dBm)",
        "part_name": "Ebyte E32-900T30D (SX1276, +30 dBm / 1 W PA)",
        "chipset": "SX1276",
        "tx_power_dbm": 30.0,
        "tx_ma": 620.0,
        "rx_ma": 15.0,
        "sens_offset_db": 0.0,
        "v_rail": 5.0,
        "cost_try": MARKET_PRICES_TRY["E32_T30D"],
        "etsi_legal": False,
        "color": "#DC2626",
    },
    "E22_14DBM": {
        "key": "E22_14DBM",
        "label": "EBYTE E22-900T22D (SX1262 ETSI Yasal: +14 dBm)",
        "short_label": "E22-900T22D (+14 dBm)",
        "part_name": "Ebyte E22-900T22D (Semtech SX1262, +14 dBm ETSI Modu)",
        "chipset": "SX1262",
        "tx_power_dbm": 14.0,
        "tx_ma": 55.0,
        "rx_ma": 7.0,
        "sens_offset_db": -1.5,
        "v_rail": 3.3,
        "cost_try": MARKET_PRICES_TRY["E22_T22D"],
        "etsi_legal": True,
        "color": "#0284C7",
    },
    "E22_22DBM": {
        "key": "E22_22DBM",
        "label": "EBYTE E22-900T22D (SX1262 Test Modu: +22 dBm / 160 mW)",
        "short_label": "E22-900T22D (+22 dBm)",
        "part_name": "Ebyte E22-900T22D (Semtech SX1262, +22 dBm / 160 mW)",
        "chipset": "SX1262",
        "tx_power_dbm": 22.0,
        "tx_ma": 120.0,
        "rx_ma": 7.0,
        "sens_offset_db": -1.5,
        "v_rail": 5.0,
        "cost_try": MARKET_PRICES_TRY["E22_T22D"],
        "etsi_legal": False,
        "color": "#7C3AED",
    },
    "RFM95W_14DBM": {
        "key": "RFM95W_14DBM",
        "label": "HopeRF RFM95W (SX1276 ETSI Yasal: +14 dBm)",
        "short_label": "RFM95W (+14 dBm)",
        "part_name": "HopeRF RFM95W (Semtech SX1276 SPI, +14 dBm ETSI Modu)",
        "chipset": "SX1276",
        "tx_power_dbm": 14.0,
        "tx_ma": 42.0,
        "rx_ma": 10.8,
        "sens_offset_db": 0.0,
        "v_rail": 3.3,
        "cost_try": MARKET_PRICES_TRY["RFM95W"],
        "etsi_legal": True,
        "color": "#0D9488",
    },
    "RFM95W_20DBM": {
        "key": "RFM95W_20DBM",
        "label": "HopeRF RFM95W (SX1276 Test Modu: +20 dBm / 100 mW)",
        "short_label": "RFM95W (+20 dBm)",
        "part_name": "HopeRF RFM95W (Semtech SX1276 SPI, +20 dBm PA_BOOST)",
        "chipset": "SX1276",
        "tx_power_dbm": 20.0,
        "tx_ma": 120.0,
        "rx_ma": 10.8,
        "sens_offset_db": 0.0,
        "v_rail": 3.3,
        "cost_try": MARKET_PRICES_TRY["RFM95W"],
        "etsi_legal": False,
        "color": "#DB2777",
    },
}


def check_etsi_compliance(
    module_key: str,
    g_gw_dbi: float,
    node_gains_dbi: list[float] | None = None,
    default_g_node_dbi: float = 2.0,
) -> dict[str, Any]:
    """
    ETSI EN 300 220 (868 MHz ISM) yasal sınır kontrolü:
    P_tx > 14.0 dBm veya P_tx + G_tx > 16.15 dBm EIRP (14.0 dBm ERP) durumunda uyarı döndürür.
    """
    mod = MODULE_PROFILES.get(module_key, MODULE_PROFILES["E32_14DBM"])
    p_tx = float(mod["tx_power_dbm"])
    max_node_g = max([float(g) for g in node_gains_dbi], default=float(default_g_node_dbi))
    max_g_tx = max(float(g_gw_dbi), max_node_g)
    eirp_gw = round(p_tx + float(g_gw_dbi), 2)
    eirp_node = round(p_tx + max_node_g, 2)
    max_eirp = round(p_tx + max_g_tx, 2)
    max_erp = round(max_eirp - 2.15, 2)

    over_ptx = p_tx > ETSI_MAX_ERP_DBM + 1e-6
    over_eirp = max_eirp > ETSI_MAX_EIRP_DBM + 1e-6
    is_compliant = not (over_ptx or over_eirp)

    if over_ptx:
        severity = "red"
        message = (
            f"ETSI EN 300 220 yasal sınırının üzerinde — yalnızca teorik kıyaslama "
            f"(P_tx = +{p_tx:.0f} dBm > +14 dBm, Maks. EIRP = {max_eirp:.2f} dBm / ERP = {max_erp:.2f} dBm)."
        )
    elif over_eirp:
        severity = "yellow"
        message = (
            f"ETSI EN 300 220 yasal sınırının üzerinde — yalnızca teorik kıyaslama "
            f"(P_tx + G_tx = {max_eirp:.2f} dBm > 16.15 dBm EIRP / {max_erp:.2f} dBm > 14 dBm ERP; "
            f"yüksek kazançlı antende yasal kurulum için TX güç düşümü gerekir)."
        )
    else:
        severity = "green"
        message = (
            f"ETSI EN 300 220 yasal sınır içinde "
            f"(Maks. EIRP = {max_eirp:.2f} dBm ≤ 16.15 dBm / ERP = {max_erp:.2f} dBm ≤ 14 dBm)."
        )

    return {
        "is_compliant": is_compliant,
        "severity": severity,
        "tx_power_dbm": p_tx,
        "max_g_tx_dbi": max_g_tx,
        "eirp_gw_dbm": eirp_gw,
        "eirp_node_max_dbm": eirp_node,
        "max_eirp_dbm": max_eirp,
        "max_erp_dbm": max_erp,
        "message": message,
    }


def compute_urban_building_loss_db(
    dist_m: float,
    building_height_m: float,
    h_tx_m: float,
    h_rx_m: float,
) -> float:
    """
    Şehir / Yapılaşmış Alan modunda anten(ler) ortalama bina çatı kotunun altında kaldığında
    sokak kanyonu / yerel yapı engeli ek kaybını (dB) hesaplar. Kırsal modda (0 m) tam 0.0 dB döner.
    """
    if building_height_m <= 0.1 or dist_m <= 1.0:
        return 0.0
    h_min = min(float(h_tx_m), float(h_rx_m))
    if h_min >= building_height_m:
        return 0.0
    immersion = (building_height_m - h_min) / max(building_height_m, 3.0)
    dist_factor = float(np.clip(math.log10(max(dist_m, 20.0) / 20.0) / 1.8, 0.25, 1.0))
    return float(round(min(10.5, 7.5 * immersion * dist_factor), 3))


def compute_effective_pdr_pct(single_pdr_pct: float, alarm_attempts: int = 1) -> float:
    """Alarm tekrar gönderimi (k = 1..3 deneme) için efektif PDR = 1 - (1 - PDR)^k (%) döndürür."""
    k = max(1, min(3, int(alarm_attempts)))
    p = float(np.clip(float(single_pdr_pct) / 100.0, 0.0, 1.0))
    if k == 1:
        return round(float(single_pdr_pct), 2)
    return round((1.0 - ((1.0 - p) ** k)) * 100.0, 2)


def calculate_duty_cycle_info(
    sf: int,
    packet_interval_min: float = 60.0,
    alarm_attempts: int = 1,
    is_relay: bool = False,
    relay_children_count: int = 0,
) -> dict[str, Any]:
    """Seçilen SF ve paket gönderim aralığına göre ETSI EN 300 220 %1 Görev Döngüsü (Duty Cycle) kontrolü."""
    toa_ms = calculate_toa_ms(sf)
    interval_min = max(0.1, float(packet_interval_min))
    interval_ms = interval_min * 60_000.0
    tx_units = 1 + (max(0, int(relay_children_count)) if is_relay else 0)
    periodic_tx_ms = toa_ms * tx_units
    duty_cycle_pct = (periodic_tx_ms / interval_ms) * 100.0

    k = max(1, min(3, int(alarm_attempts)))
    hourly_tx_ms = (60.0 / interval_min) * periodic_tx_ms + (k * tx_units * toa_ms)
    hourly_with_alarm_pct = (hourly_tx_ms / 3_600_000.0) * 100.0
    min_legal_interval_s = round(periodic_tx_ms / 10.0, 1)  # %1 -> T >= 100 * ToA

    return {
        "sf": int(sf),
        "toa_ms": round(toa_ms, 2),
        "packet_interval_min": round(interval_min, 2),
        "tx_units_per_cycle": tx_units,
        "duty_cycle_pct": round(duty_cycle_pct, 4),
        "hourly_with_alarm_dc_pct": round(hourly_with_alarm_pct, 4),
        "exceeds_etsi_1pct": bool(duty_cycle_pct > 1.0),
        "burst_exceeds_1pct": bool(hourly_with_alarm_pct > 1.0),
        "min_legal_interval_s": min_legal_interval_s,
    }


def clutter_to_rf_params(clutter_pct: float) -> tuple[float, float]:
    """
    Bitki/Ağaç/Bina yoğunluğunu (%0–%100) yol kaybı üssüne (n) ve
    ITU-R P.833 / Weissberger ek zayıflamaya (dB) dönüştürür.
    %0 -> n=2.50, +0.0 dB
    %20 -> n=2.68, +3.6 dB
    >%20 -> n=2.50 + 0.9*c, sabit ek kayıp 3.6 dB ile sınırlı (şehir/liman çifte cezası önlenir)
    """
    c = float(np.clip(clutter_pct, 0.0, 100.0)) / 100.0
    n_exp = 2.5 + 0.9 * c
    clutter_loss_db = 18.0 * c if clutter_pct <= 20.0 else min(18.0 * c, 3.6)
    return round(n_exp, 4), round(clutter_loss_db, 4)


def compute_crop_weissberger_loss_db(
    dist_m: float, crop_height_m: float, h_tx_m: float, h_rx_m: float
) -> float:
    """
    Mevsimlik tarla ürünü (mısır/ayçiçeği vb.) boyuna göre sıyırma/içinden geçme
    Weissberger bitki zayıflamasını (dB) hesaplar.
    """
    if crop_height_m <= 0.1 or dist_m <= 1.0:
        return 0.0
    h_min = min(h_tx_m, h_rx_m)
    grazing_factor = float(np.clip(1.0 - (h_min - crop_height_m) / 1.5, 0.0, 1.0))
    if grazing_factor <= 0.0:
        return 0.0
    d_f = min(45.0, 0.045 * dist_m) * (crop_height_m / 2.5) * grazing_factor
    if d_f <= 0.0:
        return 0.0
    if d_f <= 14.0:
        return float(0.45 * (FREQ_GHZ ** 0.284) * d_f)
    return float(1.33 * (FREQ_GHZ ** 0.284) * (d_f ** 0.588))


def calculate_toa_ms(
    sf: int,
    bw_hz: float = BW_HZ,
    payload_bytes: int = PAYLOAD_BYTES,
    preamble_len: int = PREAMBLE_LEN,
    cr: int = CR_IDX,
    crc_on: int = 1,
    ih: int = 0,
) -> float:
    """Semtech SX1276/SX1278 datasheet formülüne göre LoRa Time-on-Air (ms) hesaplar."""
    t_sym = ((2.0 ** sf) / bw_hz) * 1000.0  # ms
    t_preamble = (preamble_len + 4.25) * t_sym
    de = 1 if (sf >= 11 and bw_hz <= 125_000.0) else 0
    num = 8 * payload_bytes - 4 * sf + 28 + 16 * crc_on - 20 * ih
    den = 4 * (sf - 2 * de)
    n_payload = 8 + max(math.ceil(num / den) * (cr + 4), 0)
    t_payload = n_payload * t_sym
    return float(t_preamble + t_payload)


def _calc_daily_energy_core(
    sf: int,
    module_key: str,
    is_relay: bool,
    relay_children_count: int,
    packet_interval_min: float,
    alarm_attempts: int,
) -> tuple[float, float, float, float, float, float]:
    mod = MODULE_PROFILES[module_key]
    toa_s = calculate_toa_ms(sf) / 1000.0
    interval_min = max(0.25, float(packet_interval_min))
    k = max(1, min(3, int(alarm_attempts)))
    periodic_packets = 1440.0 / interval_min
    # Makale referans modeli: k=1 ve interval=60 dk iken 24 saatlik paket + 2 alarm olayı (4 paket) = 28 paket
    alarm_packets = 4.0 + 2.0 * (k - 1)
    tx_packets_per_day = periodic_packets + alarm_packets

    tx_time_h = (tx_packets_per_day * toa_s) / 3600.0
    rx_ack_h = (tx_packets_per_day * 0.12) / 3600.0  # 120 ms RX1/RX2 ACK penceresi
    esp_wake_events = periodic_packets + 2.0 * k
    esp_wake_h = (esp_wake_events * 0.35) / 3600.0  # 350 ms @ 45 mA
    sleep_h = max(0.0, 24.0 - tx_time_h - rx_ack_h - esp_wake_h)

    mah_tx = tx_time_h * mod["tx_ma"]
    mah_rx = rx_ack_h * mod["rx_ma"]
    mah_esp_active = esp_wake_h * 45.0
    mah_sleep = sleep_h * 0.12  # ESP32 deep sleep + düşük sükunet akımlı buck + bölücü

    mah_relay_extra = 0.0
    if is_relay:
        cad_mah = 4.2
        fwd_packets = max(1, relay_children_count) * tx_packets_per_day
        fwd_rx_mah = ((fwd_packets * (toa_s + 0.08)) / 3600.0) * mod["rx_ma"]
        fwd_tx_mah = ((fwd_packets * toa_s) / 3600.0) * mod["tx_ma"]
        mah_relay_extra = cad_mah + fwd_rx_mah + fwd_tx_mah

    mah_rail = mah_tx + mah_rx + mah_esp_active + mah_sleep + mah_relay_extra

    v_lora = mod["v_rail"]
    wh_per_day = (
        ((mah_tx + mah_rx + (mah_relay_extra if is_relay else 0.0)) / 1000.0) * v_lora
        + ((mah_esp_active + mah_sleep) / 1000.0) * 3.3
    )

    buck_efficiency = 0.88
    mah_12v_per_day = (wh_per_day / (12.0 * buck_efficiency)) * 1000.0
    battery_daily_pct = (mah_12v_per_day / BATTERY_12V_MAH) * 100.0
    autonomy_days = BATTERY_12V_MAH / max(mah_12v_per_day, 1e-6)
    return toa_s * 1000.0, mah_rail, mah_12v_per_day, wh_per_day, battery_daily_pct, autonomy_days


def calculate_daily_energy(
    sf: int,
    module_key: str,
    is_relay: bool = False,
    relay_children_count: int = 0,
    packet_interval_min: float = 60.0,
    alarm_attempts: int = 1,
) -> dict[str, float]:
    """
    ESP32 Deep Sleep + periyodik telemetri (varsayılan 60 dk = 24/gün) + günlük 2 acil alarm olayı
    ve ACK/tekrar gönderim (1–3 deneme) modeline göre günlük akım (mAh/gün), ek tekrar enerjisi
    ve 12V 7Ah akü üzerindeki etkiyi hesaplar.
    """
    k = max(1, min(3, int(alarm_attempts)))
    toa_ms, mah_rail, mah_12v, wh_day, bat_pct, auto_days = _calc_daily_energy_core(
        sf, module_key, is_relay, relay_children_count, packet_interval_min, k
    )
    if k > 1:
        _, base_mah_rail, _, _, _, _ = _calc_daily_energy_core(
            sf, module_key, is_relay, relay_children_count, packet_interval_min, 1
        )
        extra_retry_mah = max(0.0, mah_rail - base_mah_rail)
    else:
        extra_retry_mah = 0.0

    return {
        "toa_ms": round(toa_ms, 2),
        "mah_per_day_rail": round(mah_rail, 2),
        "extra_retry_mah_rail": round(extra_retry_mah, 3),
        "mah_per_day_12v": round(mah_12v, 2),
        "wh_per_day": round(wh_day, 4),
        "battery_daily_pct": round(bat_pct, 3),
        "autonomy_days_7ah": round(auto_days, 1),
    }


def analyze_fresnel_profile(
    distances_m: np.ndarray,
    elevations_m: np.ndarray,
    h_tx_m: float,
    h_rx_m: float,
    crop_height_m: float = 0.0,
    building_height_m: float = 0.0,
) -> dict[str, Any]:
    """
    30 noktalı gerçek arazi kesiti üzerinden k=4/3 Dünya eğriliği, mevsimlik ürün / bina boyu,
    görüş hattı (LoS), 868 MHz 1. Fresnel Bölgesi açıklığı (%) ve ITU-R P.526 kırınım kaybını hesaplar.
    """
    n_pts = len(distances_m)
    total_d = float(distances_m[-1]) if n_pts > 0 else 0.0
    if n_pts < 3 or total_d <= 1.0:
        return {
            "distances_m": distances_m,
            "elevations_m": elevations_m,
            "ground_with_bulge": elevations_m,
            "obstacle_elev": elevations_m,
            "los_elev": elevations_m,
            "fresnel_upper": elevations_m,
            "fresnel_lower": elevations_m,
            "fresnel60_upper": elevations_m,
            "fresnel60_lower": elevations_m,
            "r_f1": np.zeros_like(distances_m),
            "delta_h_m": 0.0,
            "min_fresnel_pct": 100.0,
            "los_open": True,
            "diffraction_loss_db": 0.0,
            "worst_dist_m": 0.0,
            "building_height_m": round(max(0.0, float(building_height_m)), 2),
        }

    elev_arr = np.asarray(elevations_m, dtype=float)
    if n_pts >= 5 and float(np.max(elev_arr) - np.min(elev_arr)) < 8.0:
        smoothed = elev_arr.copy()
        for idx in range(1, n_pts - 1):
            smoothed[idx] = float(np.median(elev_arr[idx - 1 : idx + 2]))
        elevations_m = smoothed
    else:
        elevations_m = elev_arr

    d1 = distances_m
    d2 = total_d - distances_m
    earth_bulge = (d1 * d2) / (2.0 * EFFECTIVE_EARTH_RADIUS_M)
    ground_with_bulge = elevations_m + earth_bulge

    eff_obs_h = max(0.0, float(crop_height_m), float(building_height_m))
    obstacle_elev = ground_with_bulge.copy()
    obstacle_elev[1:-1] = obstacle_elev[1:-1] + eff_obs_h

    z_tx = float(ground_with_bulge[0] + h_tx_m)
    z_rx = float(ground_with_bulge[-1] + h_rx_m)
    los_elev = np.linspace(z_tx, z_rx, n_pts)

    r_f1 = np.zeros(n_pts, dtype=float)
    r_f1[1:-1] = np.sqrt((LAMBDA_M * d1[1:-1] * d2[1:-1]) / total_d)

    clearance_m = los_elev[1:-1] - obstacle_elev[1:-1]
    clearance_pct = (clearance_m / np.maximum(r_f1[1:-1], 1e-6)) * 100.0
    worst_local_idx = int(np.argmin(clearance_pct))
    min_fresnel_pct = float(clearance_pct[worst_local_idx])
    worst_dist_m = float(distances_m[worst_local_idx + 1])
    los_open = bool(np.all(clearance_m > 0.0))

    # ITU-R P.526 tek bıçak sırtı kırınım kaybı (en kritik engel noktasında)
    v_arr = -math.sqrt(2.0) * (clearance_m / np.maximum(r_f1[1:-1], 1e-6))
    v_max = float(np.max(v_arr))
    if v_max <= -0.78:
        diffraction_loss_db = 0.0
    else:
        term = math.sqrt((v_max - 0.1) ** 2 + 1.0) + v_max - 0.1
        diffraction_loss_db = max(0.0, 6.9 + 20.0 * math.log10(max(term, 1e-9)))

    return {
        "distances_m": distances_m,
        "elevations_m": elevations_m,
        "ground_with_bulge": ground_with_bulge,
        "obstacle_elev": obstacle_elev,
        "los_elev": los_elev,
        "fresnel_upper": los_elev + r_f1,
        "fresnel_lower": los_elev - r_f1,
        "fresnel60_upper": los_elev + 0.6 * r_f1,
        "fresnel60_lower": los_elev - 0.6 * r_f1,
        "r_f1": r_f1,
        "delta_h_m": float(elevations_m[-1] - elevations_m[0]),
        "min_fresnel_pct": round(min_fresnel_pct, 1),
        "los_open": los_open,
        "diffraction_loss_db": round(float(diffraction_loss_db), 2),
        "worst_dist_m": round(worst_dist_m, 1),
        "building_height_m": round(max(0.0, float(building_height_m)), 2),
    }


def calculate_ns_itu_p453(temp_c: float, rh_pct: float, pressure_hpa: float) -> float:
    """ITU-R P.453 yüzey kırıcılığı N_s = 77.6/T * (P + 4810*e/T); e: su buharı basıncı (hPa)."""
    t_k = temp_c + 273.15
    e_sat = 6.1121 * math.exp(17.502 * temp_c / (240.97 + temp_c))
    e_hpa = max(0.0, min(rh_pct, 100.0)) / 100.0 * e_sat
    return 77.6 / t_k * (pressure_hpa + 4810.0 * e_hpa / t_k)


def compute_wet_foliage_loss_db(
    rh_pct: float, precip_mm: float, ndvi: float | None = None
) -> float:
    """Nem >%75 veya yağış >0 ise ıslak bitki örtüsü için +1.0..+4.0 dB ek zayıflama, aksi halde 0 (NDVI < 0.25 ise 0)."""
    if ndvi is not None and float(ndvi) < 0.25:
        return 0.0
    if rh_pct <= 75.0 and precip_mm <= 0.0:
        return 0.0
    frac = max(min(precip_mm / 2.0, 1.0), min(max((rh_pct - 75.0) / 25.0, 0.0), 1.0))
    return round(1.0 + 3.0 * frac, 2)


def get_node_h_m(node: dict[str, Any], default_h_m: float = 2.5) -> float:
    """Düğüm sözlüğünden bireysel anten yüksekliğini (0.5–50.0 m) geriye dönük uyumlu okur."""
    raw = node.get("h_node_m", node.get("h_node", default_h_m))
    try:
        val = float(raw) if raw is not None else float(default_h_m)
    except (TypeError, ValueError):
        val = float(default_h_m)
    return float(np.clip(val, 0.5, MAX_ANTENNA_HEIGHT_M))


def get_node_g_dbi(node: dict[str, Any], default_g_dbi: float = 2.0) -> float:
    """Düğüm sözlüğünden bireysel anten kazancını (dBi) geriye dönük uyumlu okur."""
    raw = node.get("g_node_dbi", node.get("g_node", default_g_dbi))
    try:
        return float(raw) if raw is not None else float(default_g_dbi)
    except (TypeError, ValueError):
        return float(default_g_dbi)


@_cache_data(ttl=3600, show_spinner=False)
def _cached_simulate_link_core(
    dist_m: float,
    diffraction_loss_db: float,
    module_key: str,
    g_tx_dbi: float,
    g_rx_dbi: float,
    h_tx_m: float,
    h_rx_m: float,
    clutter_pct: float,
    crop_height_m: float,
    random_seed: int = RANDOM_SEED,
    trials: int = MONTE_CARLO_TRIALS,
    extra_loss_db: float = 0.0,
    shadowing_sigma_db: float = SHADOWING_SIGMA_DB,
    building_height_m: float = 0.0,
    target_margin_db: float = 10.0,
    cable_loss_db: float = CABLE_MISC_LOSS_DB,
    enable_two_ray: bool = False,
) -> dict[str, Any]:
    """1.000–1.000.000 tekrarlı Monte Carlo PDR, 60 kutulu RSSI histogramı ve deterministik link bütçesi çekirdeği."""
    mod = MODULE_PROFILES[module_key]
    sens_offset_db = float(mod.get("sens_offset_db", 0.0))
    eff_noise_floor_dbm = NOISE_FLOOR_DBM + sens_offset_db
    n_exp, clutter_loss_db = clutter_to_rf_params(clutter_pct)
    crop_loss_db = compute_crop_weissberger_loss_db(dist_m, crop_height_m, h_tx_m, h_rx_m)
    bldg_loss_db = compute_urban_building_loss_db(dist_m, building_height_m, h_tx_m, h_rx_m)

    fspl_1m = 20.0 * math.log10((4.0 * math.pi) / LAMBDA_M)
    d_eff = max(float(dist_m), 1.0)
    h_tx_eff = max(float(h_tx_m), 0.5)
    h_rx_eff = max(float(h_rx_m), 0.5)
    d_c = (4.0 * h_tx_eff * h_rx_eff) / LAMBDA_M
    two_ray_active = bool(
        enable_two_ray
        and float(clutter_pct) <= 25.0
        and float(diffraction_loss_db) == 0.0
        and d_eff > d_c
    )
    if two_ray_active:
        base_path_loss_db = 40.0 * math.log10(d_eff) - 20.0 * math.log10(h_tx_eff * h_rx_eff)
    else:
        base_path_loss_db = fspl_1m + 10.0 * n_exp * math.log10(d_eff)

    path_loss_db = (
        base_path_loss_db
        + clutter_loss_db
        + crop_loss_db
        + bldg_loss_db
        + float(extra_loss_db)
        + diffraction_loss_db
        + float(cable_loss_db)
    )

    eirp_dbm = mod["tx_power_dbm"] + g_tx_dbi
    rssi_det_dbm = eirp_dbm + g_rx_dbi - path_loss_db

    n_trials = max(100, int(trials))
    sigma_val = max(0.1, float(shadowing_sigma_db))
    rng = np.random.default_rng(int(random_seed))
    if n_trials >= 100_000:
        # 100k / 1M denemede hız ve bellek için np.float32 vektör aritmetiği (~4 MB RAM)
        rssi_samples = rng.standard_normal(size=n_trials, dtype=np.float32)
        rssi_samples *= np.float32(sigma_val)
        rssi_samples += np.float32(rssi_det_dbm)
    else:
        shadowing = rng.normal(0.0, sigma_val, size=n_trials)
        rssi_samples = rssi_det_dbm + shadowing

    rssi_mean_val = float(np.mean(rssi_samples))
    rssi_p10_val = float(np.percentile(rssi_samples, 10))
    snr_mean_val = rssi_mean_val - eff_noise_floor_dbm
    hist_counts, hist_edges = np.histogram(rssi_samples, bins=60)

    sf_metrics: dict[int, dict[str, float]] = {}
    for sf, spec in SF_TABLE.items():
        sens = float(spec["sens_dbm"]) + sens_offset_db
        snr_req = float(spec["snr_req_db"])
        eff_thresh = max(sens, eff_noise_floor_dbm + snr_req)
        ok_count = int(np.count_nonzero(rssi_samples >= eff_thresh))
        pdr_pct = (ok_count / float(n_trials)) * 100.0
        margin_db = float(rssi_det_dbm - sens)
        sf_metrics[sf] = {
            "sf": sf,
            "sens_dbm": round(sens, 2),
            "snr_req_db": snr_req,
            "pdr_pct": round(pdr_pct, 2),
            "link_margin_db": round(margin_db, 2),
            "toa_ms": round(calculate_toa_ms(sf), 2),
        }

    # Optimal SF seçimi: En düşük ToA için en küçük SF (PDR >= %95 ve Marj >= target_margin_db öncelikli)
    req_margin = float(target_margin_db)
    optimal_sf = 12
    for sf in range(7, 13):
        m = sf_metrics[sf]
        if m["pdr_pct"] >= 95.0 and m["link_margin_db"] >= req_margin:
            optimal_sf = sf
            break
    else:
        for sf in range(7, 13):
            m = sf_metrics[sf]
            if m["pdr_pct"] >= 90.0 and m["link_margin_db"] >= 5.0:
                optimal_sf = sf
                break

    opt = sf_metrics[optimal_sf]
    return {
        "dist_m": round(float(dist_m), 1),
        "n_exp": round(n_exp, 2),
        "clutter_loss_db": round(clutter_loss_db, 2),
        "crop_loss_db": round(crop_loss_db, 2),
        "building_loss_db": round(bldg_loss_db, 2),
        "diffraction_loss_db": round(diffraction_loss_db, 2),
        "two_ray_active": two_ray_active,
        "path_loss_db": round(path_loss_db, 2),
        "rssi_mean_dbm": round(rssi_mean_val, 2),
        "rssi_det_dbm": round(float(rssi_det_dbm), 2),
        "rssi_p10_dbm": round(rssi_p10_val, 2),
        "snr_mean_db": round(snr_mean_val, 2),
        "optimal_sf": optimal_sf,
        "opt_sens_dbm": opt["sens_dbm"],
        "link_margin_db": opt["link_margin_db"],
        "pdr_pct": opt["pdr_pct"],
        "toa_ms": opt["toa_ms"],
        "mc_trials": n_trials,
        "shadowing_sigma_db": round(sigma_val, 2),
        "random_seed": int(random_seed),
        "hist_counts": [int(c) for c in hist_counts],
        "hist_edges": [round(float(e), 3) for e in hist_edges],
        "sf_metrics": sf_metrics,
    }


def simulate_link(
    dist_m: float,
    fresnel_info: dict[str, Any],
    module_key: str,
    g_tx_dbi: float,
    g_rx_dbi: float,
    h_tx_m: float,
    h_rx_m: float,
    clutter_pct: float,
    crop_height_m: float,
    random_seed: int = RANDOM_SEED,
    trials: int = MONTE_CARLO_TRIALS,
    extra_loss_db: float = 0.0,
    shadowing_sigma_db: float = SHADOWING_SIGMA_DB,
    building_height_m: float = 0.0,
    target_margin_db: float = 10.0,
    cable_loss_db: float = CABLE_MISC_LOSS_DB,
    enable_two_ray: bool = False,
) -> dict[str, Any]:
    """
    Tek bir RF bağlantısı için Deterministik Link Bütçesi + 1.000–1.000.000 tekrarlı Monte Carlo
    simülasyonu çalıştırır ve SF7–SF12 sonuçları ile en uygun SF'yi seçer.
    """
    diffraction_loss_db = float(fresnel_info.get("diffraction_loss_db", 0.0))
    core = _cached_simulate_link_core(
        dist_m=float(dist_m),
        diffraction_loss_db=diffraction_loss_db,
        module_key=str(module_key),
        g_tx_dbi=float(g_tx_dbi),
        g_rx_dbi=float(g_rx_dbi),
        h_tx_m=float(h_tx_m),
        h_rx_m=float(h_rx_m),
        clutter_pct=float(clutter_pct),
        crop_height_m=float(crop_height_m),
        random_seed=int(random_seed),
        trials=int(trials),
        extra_loss_db=float(extra_loss_db),
        shadowing_sigma_db=float(shadowing_sigma_db),
        building_height_m=float(building_height_m),
        target_margin_db=float(target_margin_db),
        cable_loss_db=float(cable_loss_db),
        enable_two_ray=bool(enable_two_ray),
    )
    out = dict(core)
    out["fresnel"] = fresnel_info
    return out


def classify_lora_link_status(
    margin_db: float,
    pdr_pct: float,
    fresnel_pct: float,
    diffraction_loss_db: float = 0.0,
    target_margin_db: float = 10.0,
) -> dict[str, Any]:
    """868 MHz LoRa saha çalışabilirliğine göre 4 net durum seviyesi döndürür."""
    req_margin = float(target_margin_db)
    ideal_margin = max(15.0, req_margin + 3.0) if req_margin > 10.0 else 15.0
    if margin_db < 3.0 or pdr_pct < 80.0:
        return {
            "tier": 4,
            "color": "red",
            "label": "Sinyal Alınamaz / Kritik Engel",
            "advice_seviye": "uyari",
            "is_safe": False,
            "description": (
                "Bu yüksekliklerle güvenilir bağlantı kurulamaz; 3. sekmeden çoklu atlama (röle) "
                "veya anten yükseltmesi şart."
            ),
        }
    if margin_db < req_margin or pdr_pct < 95.0:
        return {
            "tier": 3,
            "color": "orange",
            "label": "Sınırda / Riskli",
            "advice_seviye": "turuncu",
            "is_safe": False,
            "description": (
                f"Hedef güvenlik marjı ({req_margin:.0f} dB) veya %95 PDR sınırının altında; "
                "yaz mahsulü, bina gölgelemesi veya yağışta paket kaybı yaşanabilir; "
                "direği yükseltin veya 3. sekmeden röle kullanın."
            ),
        }
    if margin_db >= ideal_margin and pdr_pct >= 98.0 and (fresnel_pct >= 60.0 or diffraction_loss_db <= 1.0):
        return {
            "tier": 1,
            "color": "green",
            "label": "Çok Sağlıklı (İdeal)",
            "advice_seviye": "basari",
            "is_safe": True,
            "description": (
                "Sinyal fazlasıyla güçlü; direk yükseltmeye veya ek donanıma gerek yok, "
                "kesintisiz çalışır."
            ),
        }
    if fresnel_pct < 60.0:
        desc = (
            f"İdeal %60 Fresnel sınırının altında (kırınım kaybı {diffraction_loss_db:.2f} dB), "
            "ancak 868 MHz LoRa için sinyal güvenli; 10 dakikalık periyodik telemetri için "
            "mevcut direklerle sorunsuz iş görür. (İsteğe bağlı iyileştirme: Tarla direği +1 m artırılabilir)."
        )
    else:
        desc = (
            f"868 MHz LoRa için sinyal güvenli (Marj {margin_db:.1f} dB, PDR %{pdr_pct:.1f}, "
            f"kırınım kaybı {diffraction_loss_db:.2f} dB); 10 dakikalık periyodik telemetri için "
            "mevcut direklerle sorunsuz iş görür. (İsteğe bağlı iyileştirme: Tarla direği +1 m artırılabilir)."
        )
    return {
        "tier": 2,
        "color": "blue",
        "label": "İş Görür / Güvenli (Periyodik Veri İçin Yeterli)",
        "advice_seviye": "oneri",
        "is_safe": True,
        "description": desc,
    }


def _node_status_label(
    margin_db: float,
    pdr_pct: float,
    fresnel_pct: float,
    diffraction_loss_db: float = 0.0,
    target_margin_db: float = 10.0,
) -> str:
    return classify_lora_link_status(
        margin_db, pdr_pct, fresnel_pct, diffraction_loss_db, target_margin_db=target_margin_db
    )["label"]


class _UncachedFallbackError(Exception):
    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("transient_offline_fallback")
        self.result = result


def _evaluate_network_impl(
    gateway: dict[str, Any],
    nodes: list[dict[str, Any]],
    params: dict[str, Any],
    elevation_cache: dict[tuple[float, float], float] | None = None,
) -> dict[str, Any]:
    """evaluate_network iç hesaplama motoru (düğüm bazlı h_node & g_node_dbi + teorik röle kıyası)."""
    module_key = params.get("module_key", "E32_14DBM")
    h_gw_m = float(params.get("h_gw_m", 6.0))
    g_gw_dbi = float(params.get("g_gw_dbi", 3.0))
    default_h_node_m = float(params.get("h_node_m", 2.5))
    default_g_node_dbi = float(params.get("g_node_dbi", 2.0))
    clutter_pct = float(params.get("clutter_pct", 20.0))
    use_per_link_clutter = bool(params.get("use_per_link_clutter", False))
    raw_clutter_map = params.get("node_clutter_map") or {}
    if isinstance(raw_clutter_map, dict):
        node_clutter_map: dict[Any, Any] = raw_clutter_map
    elif isinstance(raw_clutter_map, (list, tuple)):
        try:
            node_clutter_map = dict(raw_clutter_map)
        except Exception:
            node_clutter_map = {idx: val for idx, val in enumerate(raw_clutter_map)}
    else:
        node_clutter_map = {}
    crop_height_m = float(params.get("crop_height_m", 0.0))
    building_height_m = float(params.get("building_height_m", 0.0))
    offline_mode = bool(params.get("offline_mode", False))
    manual_delta_h = float(params.get("manual_delta_h", 0.0))
    failover_mode = bool(params.get("failover_mode", False))
    weather_loss_db = float(params.get("weather_extra_loss_db", 0.0))
    mc_trials = int(params.get("mc_trials", MONTE_CARLO_TRIALS))
    shadowing_sigma_db = float(params.get("shadowing_sigma_db", SHADOWING_SIGMA_DB))
    target_margin_db = float(params.get("target_margin_db", 10.0))
    cable_loss_db = float(params.get("cable_loss_db", CABLE_MISC_LOSS_DB))
    enable_two_ray = bool(params.get("enable_two_ray", False))
    packet_interval_min = float(params.get("packet_interval_min", 60.0))
    alarm_attempts = max(1, min(3, int(params.get("alarm_attempts", 1))))
    gw_elev_m: float | None = None
    node_elevs_m: list[float] = []
    synthetic_dem_fallback = False

    etsi_compliance = check_etsi_compliance(
        module_key,
        g_gw_dbi,
        [get_node_g_dbi(n, default_g_node_dbi) for n in nodes],
        default_g_node_dbi=default_g_node_dbi,
    )

    if not nodes:
        return {
            "gateway": gateway,
            "params": params,
            "nodes": [],
            "links": [],
            "api_online": not offline_mode,
            "synthetic_dem_fallback": False,
            "elevation_source": "Düğüm bekleniyor",
            "etsi_compliance": etsi_compliance,
            "duty_cycle_violations": [],
            "failover_report": None,
            "summary": {
                "node_count": 0,
                "max_dist_m": 0.0,
                "max_dist_az_deg": 0.0,
                "min_margin_db": 0.0,
                "min_pdr_pct": 0.0,
                "avg_pdr_pct": 0.0,
                "max_mah_day": 0.0,
                "max_battery_pct": 0.0,
            },
        }

    # 1. Tek Atlama (Direct: Düğüm -> Gateway) değerlendirmesi (her düğümün kendi h_node_m / g_node_dbi değeriyle)
    direct_results: dict[int, dict[str, Any]] = {}
    api_any_ok = False
    elev_sources: set[str] = set()
    all_node_ids = {int(n["id"]) for n in nodes}
    zero_indexed_clutter_map = (0 in node_clutter_map or "0" in node_clutter_map) and (0 not in all_node_ids)

    for idx, node in enumerate(nodes):
        nid = int(node["id"])
        node_clutter_pct = clutter_pct
        if use_per_link_clutter and node_clutter_map:
            if zero_indexed_clutter_map:
                raw_cval = node_clutter_map.get(idx, node_clutter_map.get(str(idx)))
            else:
                raw_cval = node_clutter_map.get(
                    nid,
                    node_clutter_map.get(str(nid), node_clutter_map.get(node.get("name"))),
                )
            if raw_cval is not None and not isinstance(raw_cval, bool):
                try:
                    f_cval = float(raw_cval)
                    if math.isfinite(f_cval):
                        node_clutter_pct = float(np.clip(f_cval, 0.0, 100.0))
                except (TypeError, ValueError):
                    pass
        node_h_m = get_node_h_m(node, default_h_node_m)
        node_g_dbi = get_node_g_dbi(node, default_g_node_dbi)
        dist_m = haversine_distance_m(gateway["lat"], gateway["lon"], node["lat"], node["lon"])
        az_deg = calculate_azimuth_deg(gateway["lat"], gateway["lon"], node["lat"], node["lon"])
        elev_prof = get_link_elevation_profile(
            node["lat"],
            node["lon"],
            gateway["lat"],
            gateway["lon"],
            num_points=30,
            offline_mode=offline_mode,
            manual_delta_h=-manual_delta_h,  # Düğümden GW'ye Δh = - (GW->Düğüm)
            cache=elevation_cache,
        )
        if elev_prof["api_ok"]:
            api_any_ok = True
        if elev_prof.get("synthetic_fallback"):
            synthetic_dem_fallback = True
        elev_sources.add(elev_prof["source"])

        # Düğüm -> Gateway profilinde Tx=Düğüm (node_h_m), Rx=Gateway (h_gw_m)
        fresnel = analyze_fresnel_profile(
            elev_prof["distances_m"],
            elev_prof["elevations_m"],
            h_tx_m=node_h_m,
            h_rx_m=h_gw_m,
            crop_height_m=crop_height_m,
            building_height_m=building_height_m,
        )
        gw_elev_m = float(elev_prof["elevations_m"][-1])
        node_elevs_m.append(float(elev_prof["elevations_m"][0]))
        fresnel["delta_h_gw_to_node_m"] = round(float(elev_prof["elevations_m"][0] - elev_prof["elevations_m"][-1]), 1)

        sim = simulate_link(
            dist_m=dist_m,
            fresnel_info=fresnel,
            module_key=module_key,
            g_tx_dbi=node_g_dbi,
            g_rx_dbi=g_gw_dbi,
            h_tx_m=node_h_m,
            h_rx_m=h_gw_m,
            clutter_pct=node_clutter_pct,
            crop_height_m=crop_height_m,
            extra_loss_db=weather_loss_db,
            random_seed=RANDOM_SEED + nid,
            trials=mc_trials,
            shadowing_sigma_db=shadowing_sigma_db,
            building_height_m=building_height_m,
            target_margin_db=target_margin_db,
            cable_loss_db=cable_loss_db,
            enable_two_ray=enable_two_ray,
        )
        direct_results[nid] = {
            "node": node,
            "h_node_m": node_h_m,
            "g_node_dbi": node_g_dbi,
            "effective_clutter_pct": round(node_clutter_pct, 2),
            "dist_m": round(dist_m, 1),
            "azimuth_deg": round(az_deg, 1),
            "compass_tr": azimuth_to_compass_tr(az_deg),
            "elev_prof": elev_prof,
            "sim": sim,
        }

    # Ana röle kimliği (Failover testi için)
    primary_relay_ids = [int(n["id"]) for n in nodes if n.get("is_relay")]
    failed_relay_id: int | None = primary_relay_ids[0] if (failover_mode and primary_relay_ids) else None

    # 2. Çoklu Atlama (Multi-Hop) rota arama + tüm düğümler için Teorik En İyi Ara Röle kıyası
    final_rows: list[dict[str, Any]] = []
    relay_children_map: dict[int, int] = {int(n["id"]): 0 for n in nodes}

    candidate_relays = [
        int(n["id"])
        for n in nodes
        if int(n["id"]) != failed_relay_id
    ]

    best_routes: dict[int, dict[str, Any]] = {}
    for node in nodes:
        nid = int(node["id"])
        d_info = direct_results[nid]
        d_sim = d_info["sim"]
        node_h_m = d_info["h_node_m"]
        node_g_dbi = d_info["g_node_dbi"]

        if nid == failed_relay_id:
            best_routes[nid] = {
                "route_type": "ARIZALI (Failover)",
                "relay_id": None,
                "relay_name": None,
                "hop1_sim": None,
                "hop2_sim": None,
                "theoretical_hop": None,
                "active_sf": d_sim["optimal_sf"],
                "active_rssi_dbm": -999.0,
                "active_snr_db": -99.0,
                "active_margin_db": -99.0,
                "active_pdr_pct": 0.0,
                "active_toa_ms": 0.0,
                "active_fresnel_pct": d_sim["fresnel"]["min_fresnel_pct"],
                "active_diffraction_loss_db": d_sim["fresnel"]["diffraction_loss_db"],
                "status": "Röle Devre Dışı (Failover)",
            }
            continue

        needs_relay = (
            d_sim["optimal_sf"] >= 11
            or d_sim["link_margin_db"] < target_margin_db
            or d_sim["pdr_pct"] < 95.0
        )

        theoretical_candidates: list[dict[str, Any]] = []
        hop_candidates: list[dict[str, Any]] = []

        for rid in candidate_relays:
            if rid == nid:
                continue
            r_info = direct_results[rid]
            r_node = r_info["node"]
            r_sim = r_info["sim"]
            relay_h_m = r_info["h_node_m"]
            relay_g_dbi = r_info["g_node_dbi"]

            # Ara röle adayının Gateway'e mevcut düğümden daha yakın olması beklenir
            if r_info["dist_m"] >= d_info["dist_m"]:
                continue

            hop_dist_m = haversine_distance_m(node["lat"], node["lon"], r_node["lat"], r_node["lon"])
            hop_prof = get_link_elevation_profile(
                node["lat"],
                node["lon"],
                r_node["lat"],
                r_node["lon"],
                num_points=30,
                offline_mode=offline_mode,
                manual_delta_h=0.0,
                cache=elevation_cache,
            )
            hop_fresnel = analyze_fresnel_profile(
                hop_prof["distances_m"],
                hop_prof["elevations_m"],
                h_tx_m=node_h_m,
                h_rx_m=relay_h_m,
                crop_height_m=crop_height_m,
                building_height_m=building_height_m,
            )
            hop_clutter_pct = (
                round(0.5 * (float(d_info["effective_clutter_pct"]) + float(r_info["effective_clutter_pct"])), 2)
                if use_per_link_clutter
                else clutter_pct
            )
            hop_sim = simulate_link(
                dist_m=hop_dist_m,
                fresnel_info=hop_fresnel,
                module_key=module_key,
                g_tx_dbi=node_g_dbi,
                g_rx_dbi=relay_g_dbi,
                h_tx_m=node_h_m,
                h_rx_m=relay_h_m,
                clutter_pct=hop_clutter_pct,
                crop_height_m=crop_height_m,
                extra_loss_db=weather_loss_db,
                random_seed=RANDOM_SEED + nid * 100 + rid,
                trials=mc_trials,
                shadowing_sigma_db=shadowing_sigma_db,
                building_height_m=building_height_m,
                target_margin_db=target_margin_db,
                cable_loss_db=cable_loss_db,
                enable_two_ray=enable_two_ray,
            )

            e2e_pdr = (hop_sim["pdr_pct"] / 100.0) * (r_sim["pdr_pct"] / 100.0) * 100.0
            bottleneck_margin = min(hop_sim["link_margin_db"], r_sim["link_margin_db"])
            bottleneck_fresnel = min(
                hop_fresnel["min_fresnel_pct"], r_sim["fresnel"]["min_fresnel_pct"]
            )
            total_toa = hop_sim["toa_ms"] + r_sim["toa_ms"]
            cand_entry = {
                "relay_id": rid,
                "relay_name": r_node["name"],
                "is_designated_relay": bool(r_node.get("is_relay")),
                "hop1_sim": hop_sim,
                "hop2_sim": r_sim,
                "e2e_pdr_pct": round(e2e_pdr, 2),
                "bottleneck_margin_db": round(bottleneck_margin, 2),
                "bottleneck_fresnel_pct": round(bottleneck_fresnel, 1),
                "total_toa_ms": round(total_toa, 2),
                "hop1_dist_m": round(hop_dist_m, 1),
                "hop2_dist_m": r_info["dist_m"],
            }
            theoretical_candidates.append(cand_entry)

            if needs_relay and r_sim["pdr_pct"] >= 85.0 and r_sim["link_margin_db"] >= 3.0:
                improves_direct = (
                    (e2e_pdr > d_sim["pdr_pct"] + 0.5)
                    or (bottleneck_margin > d_sim["link_margin_db"] + 1.5)
                )
                if improves_direct:
                    hop_candidates.append(cand_entry)

        best_theoretical_hop: dict[str, Any] | None = None
        if theoretical_candidates:
            theoretical_candidates.sort(
                key=lambda c: (
                    -(1 if c["e2e_pdr_pct"] >= 95.0 else 0),
                    -(1 if c["bottleneck_margin_db"] >= target_margin_db else 0),
                    -c["bottleneck_margin_db"],
                    c["total_toa_ms"],
                )
            )
            best_theoretical_hop = theoretical_candidates[0]

        chosen_hop: dict[str, Any] | None = None
        if hop_candidates:
            # Öncelik: Yüksek E2E PDR, ardından yüksek darboğaz marjı, düşük toplam ToA (enerji)
            hop_candidates.sort(
                key=lambda c: (
                    -(1 if c["e2e_pdr_pct"] >= 95.0 else 0),
                    -(1 if c["bottleneck_margin_db"] >= target_margin_db else 0),
                    c["total_toa_ms"],
                    -c["bottleneck_margin_db"],
                )
            )
            chosen_hop = hop_candidates[0]

        if chosen_hop is not None:
            rid = chosen_hop["relay_id"]
            relay_children_map[rid] = relay_children_map.get(rid, 0) + 1
            raw_pdr = float(chosen_hop["e2e_pdr_pct"])
            eff_pdr = compute_effective_pdr_pct(raw_pdr, alarm_attempts)
            max_diff = max(
                chosen_hop["hop1_sim"]["fresnel"]["diffraction_loss_db"],
                chosen_hop["hop2_sim"]["fresnel"]["diffraction_loss_db"],
            )
            best_routes[nid] = {
                "route_type": f"Çoklu Atlama ({chosen_hop['relay_name']})",
                "relay_id": rid,
                "relay_name": chosen_hop["relay_name"],
                "hop1_sim": chosen_hop["hop1_sim"],
                "hop2_sim": chosen_hop["hop2_sim"],
                "hop1_dist_m": chosen_hop["hop1_dist_m"],
                "theoretical_hop": best_theoretical_hop,
                "active_sf": chosen_hop["hop1_sim"]["optimal_sf"],
                "active_rssi_dbm": min(
                    chosen_hop["hop1_sim"]["rssi_mean_dbm"],
                    chosen_hop["hop2_sim"]["rssi_mean_dbm"],
                ),
                "active_snr_db": min(
                    chosen_hop["hop1_sim"]["snr_mean_db"],
                    chosen_hop["hop2_sim"]["snr_mean_db"],
                ),
                "active_margin_db": chosen_hop["bottleneck_margin_db"],
                "raw_pdr_pct": raw_pdr,
                "effective_alarm_pdr_pct": eff_pdr,
                "active_pdr_pct": eff_pdr,
                "active_toa_ms": chosen_hop["total_toa_ms"],
                "active_fresnel_pct": chosen_hop["bottleneck_fresnel_pct"],
                "active_diffraction_loss_db": max_diff,
                "status": _node_status_label(
                    chosen_hop["bottleneck_margin_db"],
                    eff_pdr,
                    chosen_hop["bottleneck_fresnel_pct"],
                    max_diff,
                    target_margin_db=target_margin_db,
                ),
            }
        else:
            raw_pdr = float(d_sim["pdr_pct"])
            eff_pdr = compute_effective_pdr_pct(raw_pdr, alarm_attempts)
            best_routes[nid] = {
                "route_type": "Tek Atlama (Doğrudan)",
                "relay_id": None,
                "relay_name": None,
                "hop1_sim": None,
                "hop2_sim": None,
                "hop1_dist_m": None,
                "theoretical_hop": best_theoretical_hop,
                "active_sf": d_sim["optimal_sf"],
                "active_rssi_dbm": d_sim["rssi_mean_dbm"],
                "active_snr_db": d_sim["snr_mean_db"],
                "active_margin_db": d_sim["link_margin_db"],
                "raw_pdr_pct": raw_pdr,
                "effective_alarm_pdr_pct": eff_pdr,
                "active_pdr_pct": eff_pdr,
                "active_toa_ms": d_sim["toa_ms"],
                "active_fresnel_pct": d_sim["fresnel"]["min_fresnel_pct"],
                "active_diffraction_loss_db": d_sim["fresnel"]["diffraction_loss_db"],
                "status": _node_status_label(
                    d_sim["link_margin_db"],
                    eff_pdr,
                    d_sim["fresnel"]["min_fresnel_pct"],
                    d_sim["fresnel"]["diffraction_loss_db"],
                    target_margin_db=target_margin_db,
                ),
            }

    # 3. Enerji & ETSI %1 Duty Cycle hesaplamaları ve düğüm özet satırları
    duty_cycle_violations: list[dict[str, Any]] = []
    for node in nodes:
        nid = int(node["id"])
        d_info = direct_results[nid]
        d_sim = d_info["sim"]
        route = best_routes[nid]

        is_acting_relay = (nid != failed_relay_id) and (
            bool(node.get("is_relay")) or relay_children_map.get(nid, 0) > 0
        )
        direct_energy = calculate_daily_energy(
            sf=d_sim["optimal_sf"],
            module_key=module_key,
            is_relay=bool(node.get("is_relay")) and (nid != failed_relay_id),
            relay_children_count=relay_children_map.get(nid, 0),
            packet_interval_min=packet_interval_min,
            alarm_attempts=alarm_attempts,
        )
        active_energy = calculate_daily_energy(
            sf=route["active_sf"],
            module_key=module_key,
            is_relay=is_acting_relay,
            relay_children_count=relay_children_map.get(nid, 0),
            packet_interval_min=packet_interval_min,
            alarm_attempts=alarm_attempts,
        )
        dc_info = calculate_duty_cycle_info(
            sf=route["active_sf"],
            packet_interval_min=packet_interval_min,
            alarm_attempts=alarm_attempts,
            is_relay=is_acting_relay,
            relay_children_count=relay_children_map.get(nid, 0),
        )
        if nid != failed_relay_id and (dc_info["exceeds_etsi_1pct"] or dc_info["burst_exceeds_1pct"]):
            duty_cycle_violations.append(
                {
                    "id": nid,
                    "name": node["name"],
                    **dc_info,
                }
            )

        final_rows.append(
            {
                "id": nid,
                "name": node["name"],
                "lat": node["lat"],
                "lon": node["lon"],
                "h_node_m": d_info["h_node_m"],
                "g_node_dbi": d_info["g_node_dbi"],
                "effective_clutter_pct": d_info["effective_clutter_pct"],
                "is_relay_flag": bool(node.get("is_relay")),
                "is_acting_relay": is_acting_relay,
                "relay_children": relay_children_map.get(nid, 0),
                "is_failed_relay": nid == failed_relay_id,
                "dist_m": d_info["dist_m"],
                "azimuth_deg": d_info["azimuth_deg"],
                "compass_tr": d_info["compass_tr"],
                "delta_h_m": d_sim["fresnel"]["delta_h_gw_to_node_m"],
                "direct_sim": d_sim,
                "route": route,
                "direct_energy": direct_energy,
                "active_energy": active_energy,
                "duty_cycle": dc_info,
            }
        )

    active_rows = [r for r in final_rows if not r["is_failed_relay"]]
    max_row = max(final_rows, key=lambda r: r["dist_m"])

    failover_report = None
    if failover_mode:
        if failed_relay_id is None:
            failover_report = {
                "triggered": False,
                "message": "Failover testi etkin ancak senaryoda işaretli bir ana röle düğümü yok.",
            }
        else:
            failed_name = next(r["name"] for r in final_rows if r["id"] == failed_relay_id)
            far_nodes = [r for r in active_rows if r["dist_m"] > 1000.0]
            survived = []
            lost = []
            for r in far_nodes:
                if r["route"]["active_pdr_pct"] >= 85.0:
                    survived.append(
                        f"{r['name']} ({r['route']['route_type']}, SF{r['route']['active_sf']}, PDR %{r['route']['active_pdr_pct']:.1f})"
                    )
                else:
                    lost.append(
                        f"{r['name']} ({r['route']['route_type']}, SF{r['route']['active_sf']}, PDR %{r['route']['active_pdr_pct']:.1f})"
                    )
            failover_report = {
                "triggered": True,
                "failed_relay_name": failed_name,
                "survived": survived,
                "lost": lost,
                "message": (
                    f"Ana röle '{failed_name}' devre dışı bırakıldı. "
                    + (
                        f"Yedek/yüksek SF ile haberleşmeye devam eden uzak düğümler: {', '.join(survived)}. "
                        if survived
                        else ""
                    )
                    + (
                        f"Bağlantısı kritik seviyeye düşen düğümler: {', '.join(lost)}."
                        if lost
                        else "Tüm aktif tarla düğümleri yedek rota veya yüksek SF ile bağlantıyı korudu."
                    )
                ),
            }

    summary = {
        "node_count": len(final_rows),
        "max_dist_m": max_row["dist_m"],
        "max_dist_az_deg": max_row["azimuth_deg"],
        "min_margin_db": min(r["route"]["active_margin_db"] for r in active_rows) if active_rows else 0.0,
        "min_pdr_pct": min(r["route"]["active_pdr_pct"] for r in active_rows) if active_rows else 0.0,
        "avg_pdr_pct": round(
            float(np.mean([r["route"]["active_pdr_pct"] for r in active_rows])) if active_rows else 0.0, 2
        ),
        "max_mah_day": max(r["active_energy"]["mah_per_day_rail"] for r in active_rows) if active_rows else 0.0,
        "max_battery_pct": max(r["active_energy"]["battery_daily_pct"] for r in active_rows) if active_rows else 0.0,
    }

    return {
        "gateway": gateway,
        "params": params,
        "nodes": final_rows,
        "api_online": api_any_ok and not offline_mode,
        "synthetic_dem_fallback": synthetic_dem_fallback,
        "elevation_source": ", ".join(sorted(elev_sources)),
        "gw_elev_m": gw_elev_m,
        "node_elevs_m": node_elevs_m,
        "etsi_compliance": etsi_compliance,
        "duty_cycle_violations": duty_cycle_violations,
        "failover_report": failover_report,
        "summary": summary,
    }


@_cache_data(ttl=3600, show_spinner=False)
def _cached_evaluate_network_keyed(
    gw_key: tuple[str, float, float],
    nodes_key: tuple[tuple[int, str, float, float, bool, float, float], ...],
    params_key: tuple[tuple[str, Any], ...],
) -> dict[str, Any]:
    gw = {"name": gw_key[0], "lat": gw_key[1], "lon": gw_key[2]}
    p_dict = dict(params_key)
    nds = [
        {
            "id": nid,
            "name": nname,
            "lat": nlat,
            "lon": nlon,
            "is_relay": is_rel,
            "h_node_m": nh,
            "g_node_dbi": ng,
        }
        for (nid, nname, nlat, nlon, is_rel, nh, ng) in nodes_key
    ]
    res = _evaluate_network_impl(gw, nds, p_dict, elevation_cache=None)
    if nds and not p_dict.get("offline_mode", False) and not res.get("api_online", False):
        raise _UncachedFallbackError(res)
    return res


def evaluate_network(
    gateway: dict[str, Any],
    nodes: list[dict[str, Any]],
    params: dict[str, Any],
    elevation_cache: dict[tuple[float, float], float] | None = None,
) -> dict[str, Any]:
    """
    Tüm ağ düğümleri için RF, 1. Fresnel, ITU-R P.526 kırınım, 1000x Monte Carlo PDR,
    Çoklu Atlama (Multi-Hop), Failover ve enerji analizini önbellekli olarak hesaplar.
    """
    default_h = float(params.get("h_node_m", 2.5))
    default_g = float(params.get("g_node_dbi", 2.0))
    gw_key = (
        str(gateway.get("name", "Ana Ev / Ağ Geçidi")),
        round(float(gateway["lat"]), 6),
        round(float(gateway["lon"]), 6),
    )
    nodes_key = tuple(
        (
            int(n["id"]),
            str(n.get("name", f"Tarla {idx}")),
            round(float(n["lat"]), 6),
            round(float(n["lon"]), 6),
            bool(n.get("is_relay", False)),
            round(get_node_h_m(n, default_h), 2),
            round(get_node_g_dbi(n, default_g), 2),
        )
        for idx, n in enumerate(nodes, start=1)
    )
    use_plc = bool(params.get("use_per_link_clutter", False))
    raw_ncm = params.get("node_clutter_map") or {}
    ncm_items: list[tuple[str, float]] = []
    if use_plc and isinstance(raw_ncm, dict):
        for k, v in raw_ncm.items():
            if v is not None and not isinstance(v, bool):
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        ncm_items.append((str(k), round(fv, 2)))
                except (TypeError, ValueError):
                    pass
    params_key = (
        ("module_key", str(params.get("module_key", "E32_14DBM"))),
        ("h_gw_m", round(float(params.get("h_gw_m", 6.0)), 2)),
        ("g_gw_dbi", round(float(params.get("g_gw_dbi", 3.0)), 2)),
        ("h_node_m", round(default_h, 2)),
        ("g_node_dbi", round(default_g, 2)),
        ("clutter_pct", round(float(params.get("clutter_pct", 20.0)), 2)),
        ("use_per_link_clutter", use_plc),
        ("node_clutter_map", tuple(sorted(ncm_items))),
        ("crop_height_m", round(float(params.get("crop_height_m", 0.0)), 3)),
        ("building_height_m", round(float(params.get("building_height_m", 0.0)), 2)),
        ("offline_mode", bool(params.get("offline_mode", False))),
        ("manual_delta_h", round(float(params.get("manual_delta_h", 0.0)), 2)),
        ("failover_mode", bool(params.get("failover_mode", False))),
        ("weather_extra_loss_db", round(float(params.get("weather_extra_loss_db", 0.0)), 3)),
        ("mc_trials", int(params.get("mc_trials", MONTE_CARLO_TRIALS))),
        ("shadowing_sigma_db", round(float(params.get("shadowing_sigma_db", SHADOWING_SIGMA_DB)), 2)),
        ("target_margin_db", round(float(params.get("target_margin_db", 10.0)), 2)),
        ("cable_loss_db", round(float(params.get("cable_loss_db", CABLE_MISC_LOSS_DB)), 2)),
        ("enable_two_ray", bool(params.get("enable_two_ray", False))),
        ("packet_interval_min", round(float(params.get("packet_interval_min", 60.0)), 2)),
        ("alarm_attempts", int(params.get("alarm_attempts", 1))),
    )
    try:
        res = _cached_evaluate_network_keyed(gw_key, nodes_key, params_key)
        if res["params"] is not params:
            out = dict(res)
            out["gateway"] = gateway
            out["params"] = params
            return out
        return res
    except _UncachedFallbackError as fb:
        if elevation_cache:
            return _evaluate_network_impl(gateway, nodes, params, elevation_cache=elevation_cache)
        out = dict(fb.result)
        out["gateway"] = gateway
        out["params"] = params
        return out


def _tr_dec(val: float, digits: int = 1, signed: bool = False) -> str:
    fmt = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return fmt.replace(".", ",")


def build_hop_decision_summaries(
    network_result: dict[str, Any],
    summer_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    'Tek Atlama vs. Çoklu Atlama' sekmesi için her düğümün neden doğrudan gittiğini
    veya neden röle kullandığını (ve gerekirse Yaz 2 m senaryosundaki röle önerisini)
    tek satırda açıklayan karar özetlerini üretir.
    """
    params = network_result.get("params", {})
    cur_crop_h = float(params.get("crop_height_m", 0.0))
    summer_by_id = {r["id"]: r for r in (summer_result["nodes"] if summer_result else [])}
    children_of: dict[int, list[str]] = {}
    for r in network_result.get("nodes", []):
        rid = r["route"].get("relay_id")
        if rid is not None:
            children_of.setdefault(int(rid), []).append(str(r["name"]))

    summaries: list[dict[str, Any]] = []
    for r in network_result.get("nodes", []):
        nid = int(r["id"])
        name = str(r["name"])
        ds = r["direct_sim"]
        rt = r["route"]
        th = rt.get("theoretical_hop")
        d_m = float(ds["link_margin_db"])
        d_pdr = float(ds["pdr_pct"])
        d_sf = int(ds["optimal_sf"])
        a_m = float(rt["active_margin_db"])
        a_pdr = float(rt["active_pdr_pct"])
        h_nd = float(r.get("h_node_m", params.get("h_node_m", 2.5)))

        if r.get("is_failed_relay"):
            summaries.append(
                {
                    "id": nid,
                    "name": name,
                    "level": "uyari",
                    "text": f"⛔ **{name}** (`h={_tr_dec(h_nd, 1)} m`): Röle arıza testi (Failover) kapsamında devre dışı bırakıldı.",
                }
            )
            continue

        # Mevcut mevsim yaz tepe boyda değilse Yaz (2 m) kıyas kuyruğu hazırla
        summer_tail = ""
        r_sum = summer_by_id.get(nid)
        if r_sum is not None and cur_crop_h < 1.8 and not r_sum.get("is_failed_relay"):
            sum_ds = r_sum["direct_sim"]
            sum_rt = r_sum["route"]
            sum_dm = float(sum_ds["link_margin_db"])
            sum_dpdr = float(sum_ds["pdr_pct"])
            if sum_rt.get("relay_id") is not None:
                summer_tail = (
                    f" — ancak Yaz (2 m) senaryosunda doğrudan marj {_tr_dec(sum_dm, 1)} dB'ye "
                    f"(PDR %{_tr_dec(sum_dpdr, 1)}) düştüğü için **{sum_rt['relay_name']}** üzerinden "
                    f"çoklu atlama önerilir ({_tr_dec(sum_rt['active_margin_db'], 1)} dB, PDR %{_tr_dec(sum_rt['active_pdr_pct'], 1)})"
                )
            elif sum_dm < 10.0 or sum_dpdr < 95.0:
                sum_th = sum_rt.get("theoretical_hop")
                if sum_th and sum_th["bottleneck_margin_db"] > sum_dm:
                    summer_tail = (
                        f" — ancak Yaz (2 m) senaryosunda {_tr_dec(sum_dm, 1)} dB'ye düştüğü için "
                        f"**{sum_th['relay_name']}** üzerinden röle ({_tr_dec(sum_th['bottleneck_margin_db'], 1)} dB) veya direk yükseltme önerilir"
                    )
                else:
                    summer_tail = (
                        f" — ancak Yaz (2 m) senaryosunda {_tr_dec(sum_dm, 1)} dB'ye düştüğü için "
                        "anten direği yükseltmesi veya ek ara röle önerilir"
                    )
            else:
                summer_tail = (
                    f" — Yaz (2 m) tepe ürün boyunda da doğrudan bağlantı güvenli kalır "
                    f"({_tr_dec(sum_dm, 1)} dB ≥ 10 dB, PDR %{_tr_dec(sum_dpdr, 1)})"
                )

        if rt.get("relay_id") is not None:
            reasons: list[str] = []
            if d_m < 10.0:
                reasons.append(f"doğrudan marj {_tr_dec(d_m, 1)} dB < 10 dB")
            if d_pdr < 95.0:
                reasons.append(f"doğrudan PDR %{_tr_dec(d_pdr, 1)} < %95")
            if d_sf >= 11:
                reasons.append(f"SF{d_sf}")
            reason_str = ", ".join(reasons) if reasons else f"SF{d_sf}"
            gain_db = a_m - d_m
            summaries.append(
                {
                    "id": nid,
                    "name": name,
                    "level": "oneri",
                    "text": (
                        f"🔀 **{name}** (`h={_tr_dec(h_nd, 1)} m`): Doğrudan hat zayıf/sınırda kaldığı için "
                        f"({reason_str}) **{rt['relay_name']}** üzerinden çoklu atlama seçildi → "
                        f"Marj **{_tr_dec(d_m, 1)} dB → {_tr_dec(a_m, 1)} dB** ({_tr_dec(gain_db, 1, signed=True)} dB), "
                        f"PDR **%{_tr_dec(d_pdr, 1)} → %{_tr_dec(a_pdr, 1)}**."
                    ),
                }
            )
        elif r.get("is_acting_relay"):
            kids = children_of.get(nid, [])
            role_note = (
                f"**{', '.join(kids)}** için aktif ara röle görevi yapıyor"
                if kids
                else "hazır röle düğümü konumunda (mevcut koşullarda alt düğümler doğrudan erişebiliyor)"
            )
            summaries.append(
                {
                    "id": nid,
                    "name": name,
                    "level": "basari" if (d_m >= 10.0 and d_pdr >= 95.0) else "turuncu",
                    "text": (
                        f"📡 **{name}** (`h={_tr_dec(h_nd, 1)} m`): Ev ile doğrudan bağlantı "
                        f"{'güvenli' if d_m >= 10.0 else 'sınırda'} ({_tr_dec(d_m, 1)} dB, PDR %{_tr_dec(d_pdr, 1)}, SF{d_sf}); "
                        f"{role_note}{summer_tail}."
                    ),
                }
            )
        elif d_m >= 10.0 and d_pdr >= 95.0:
            th_note = ""
            if th is not None:
                th_note = (
                    f" [en iyi ara rota {th['relay_name']}: {_tr_dec(th['bottleneck_margin_db'], 1)} dB / "
                    f"PDR %{_tr_dec(th['e2e_pdr_pct'], 1)}]"
                )
            summaries.append(
                {
                    "id": nid,
                    "name": name,
                    "level": "basari",
                    "text": (
                        f"✅ **{name}** (`h={_tr_dec(h_nd, 1)} m`): Mevcut mevsimde doğrudan bağlantı güvenli "
                        f"({_tr_dec(d_m, 1)} dB ≥ 10 dB, PDR %{_tr_dec(d_pdr, 1)}, SF{d_sf}), röleye gerek yok"
                        f"{th_note}{summer_tail}."
                    ),
                }
            )
        else:
            th_note = (
                f" (en yakın ara düğüm {th['relay_name']} üzerinden teorik marj {_tr_dec(th['bottleneck_margin_db'], 1)} dB)"
                if th is not None
                else " (Ev'e daha yakın uygun ara röle adayı yok)"
            )
            summaries.append(
                {
                    "id": nid,
                    "name": name,
                    "level": "turuncu" if d_m >= 3.0 else "uyari",
                    "text": (
                        f"⚠️ **{name}** (`h={_tr_dec(h_nd, 1)} m`): Doğrudan bağlantı sınırda/zayıf "
                        f"({_tr_dec(d_m, 1)} dB < 10 dB, PDR %{_tr_dec(d_pdr, 1)}, SF{d_sf}), mevcut topolojide "
                        f"yeterli kazanç sağlayan röle rotası oluşmadı{th_note} — düğüm anten yüksekliğini artırmanız "
                        "veya ara konuma röle eklemeniz önerilir."
                    ),
                }
            )
    return summaries


def _all_active_safe(eval_res: dict[str, Any]) -> bool:
    active = [r for r in eval_res["nodes"] if not r["is_failed_relay"]]
    if not active:
        return True
    req_margin = float(eval_res.get("params", {}).get("target_margin_db", 10.0))
    return all(
        r["route"]["active_margin_db"] >= req_margin
        and r["route"]["active_pdr_pct"] >= 95.0
        for r in active
    )


def _worst_active_node(eval_res: dict[str, Any]) -> dict[str, Any] | None:
    active = [r for r in eval_res["nodes"] if not r["is_failed_relay"]]
    if not active:
        return None
    return min(active, key=lambda r: (r["route"]["active_margin_db"], r["route"]["active_pdr_pct"]))


def solve_fresnel_clearance_targets(
    fresnel_info: dict[str, Any],
    h_gw_m: float,
    h_node_m: float,
    crop_height_m: float,
    max_h_node_m: float = MAX_ANTENNA_HEIGHT_M,
    building_height_m: float = 0.0,
    max_h_gw_m: float = MAX_ANTENNA_HEIGHT_M,
) -> dict[str, Any]:
    """
    Sekme 2 canlı uyarı kutusu için tek bir bağlantının Min. 1. Fresnel >= %60 ve açık LoS
    hedefini kurtaran en düşük Ev (2-50 m) ve Düğüm (0.5-50 m) anten yüksekliklerini bulur.
    """
    d_arr = fresnel_info["distances_m"]
    e_arr = fresnel_info["elevations_m"]
    min_pct = float(fresnel_info.get("min_fresnel_pct", 100.0))
    los_open = bool(fresnel_info.get("los_open", True))
    bldg_h = float(building_height_m or fresnel_info.get("building_height_m", 0.0))
    is_healthy = los_open and (min_pct >= 60.0)

    req_h_gw_m: float | None = None
    req_h_node_m: float | None = None

    if not is_healthy and len(d_arr) >= 3:
        h_try = round(h_gw_m + 0.5, 1)
        while h_try <= max_h_gw_m + 1e-6:
            cand = analyze_fresnel_profile(
                d_arr, e_arr, h_tx_m=h_node_m, h_rx_m=h_try,
                crop_height_m=crop_height_m, building_height_m=bldg_h,
            )
            if cand["los_open"] and cand["min_fresnel_pct"] >= 60.0:
                req_h_gw_m = round(h_try, 1)
                break
            h_try += 0.5

        n_try = round(h_node_m + 0.5, 1)
        while n_try <= max_h_node_m + 1e-6:
            cand = analyze_fresnel_profile(
                d_arr, e_arr, h_tx_m=n_try, h_rx_m=h_gw_m,
                crop_height_m=crop_height_m, building_height_m=bldg_h,
            )
            if cand["los_open"] and cand["min_fresnel_pct"] >= 60.0:
                req_h_node_m = round(n_try, 1)
                break
            n_try += 0.5

    return {
        "is_healthy": is_healthy,
        "los_open": los_open,
        "min_fresnel_pct": min_pct,
        "req_h_gw_m": req_h_gw_m,
        "req_h_node_m": req_h_node_m,
    }


def _antenna_unit_price(gain_dbi: float, fx_mult: float) -> float:
    g = int(round(float(gain_dbi)))
    if g <= 2:
        base = MARKET_PRICES_TRY["ANT_2DBI"]
    elif g in (3, 4, 5):
        base = MARKET_PRICES_TRY["ANT_3_5DBI"]
    elif g == 6:
        base = MARKET_PRICES_TRY["ANT_YAGI_6DBI"]
    elif g in (7, 8):
        base = MARKET_PRICES_TRY["ANT_8DBI"]
    elif g in (9, 10):
        base = MARKET_PRICES_TRY["ANT_YAGI_9DBI"]
    else:
        base = MARKET_PRICES_TRY["ANT_YAGI_12DBI"]
    return round(base * fx_mult, 2)


def _antenna_model_label(gain_dbi: float, is_gw: bool = False) -> str:
    g = int(round(float(gain_dbi)))
    if g in (6, 9, 12):
        return f"868 MHz {g} dBi Yönlü Yagi Anten + LMR200 Pigtail"
    if is_gw:
        return f"868 MHz {g} dBi Omni Anten + SMA Konnektör"
    return f"868 MHz {g} dBi Su Geçirmez Omni Anten + Pigtail"


def _format_worst_metrics(eval_res: dict[str, Any]) -> str:
    w = _worst_active_node(eval_res)
    if w is None:
        return "-"
    rt = w["route"]
    return (
        f"{w['name']}: Marj {rt['active_margin_db']:.1f} dB | "
        f"PDR %{rt['active_pdr_pct']:.1f} | Fresnel %{rt['active_fresnel_pct']:.1f}"
    )


def generate_recommendations_and_bom(
    network_result: dict[str, Any],
    elevation_cache: dict[tuple[float, float], float] | None = None,
    fx_rate: float | None = None,
) -> dict[str, Any]:
    """
    Seçilen arazi ve koşullara göre:
    1) Çok seçenekli paralel mühendislik tavsiye motoru (Seçenek A/B/C/D)
    2) Dinamik direk yükseltme (+120 TL/m GW, +65 TL/m Tarla) ve güncel Türkiye piyasa
       fiyatlı (isteğe bağlı canlı USD/TRY kurlu) Malzeme & Maliyet (BOM) tablosu üretir.
    """
    gateway = network_result["gateway"]
    params = dict(network_result["params"])
    module_key = params.get("module_key", "E32_14DBM")
    h_gw_m = float(params.get("h_gw_m", 6.0))
    g_gw_dbi = float(params.get("g_gw_dbi", 3.0))
    h_node_m = float(params.get("h_node_m", 2.5))
    g_node_dbi = float(params.get("g_node_dbi", 2.0))
    nodes_raw = [
        {
            "id": r["id"],
            "name": r["name"],
            "lat": r["lat"],
            "lon": r["lon"],
            "is_relay": r["is_relay_flag"],
            "h_node_m": float(r.get("h_node_m", h_node_m)),
            "g_node_dbi": float(r.get("g_node_dbi", g_node_dbi)),
        }
        for r in network_result["nodes"]
    ]

    active_fx = float(fx_rate) if (fx_rate is not None and fx_rate > 1.0) else BASE_USD_TRY
    fx_mult = active_fx / BASE_USD_TRY

    advice_items: list[dict[str, str]] = []
    options_comparison: list[dict[str, Any]] = []
    recommended_module_key = module_key
    recommended_g_gw = g_gw_dbi
    recommended_g_node = g_node_dbi
    recommended_h_gw = h_gw_m

    active_rows = [r for r in network_result["nodes"] if not r["is_failed_relay"]]
    n_fields = len(nodes_raw)
    gw_mast_rate = round(MARKET_PRICES_TRY["GW_MAST_PER_M"] * fx_mult, 2)
    node_mast_rate = round(MARKET_PRICES_TRY["NODE_MAST_PER_M"] * fx_mult, 2)
    relay_solar_rate = round(MARKET_PRICES_TRY["RELAY_SOLAR_5W"] * fx_mult, 2)

    if not active_rows:
        advice_items.append(
            {
                "seviye": "bilgi",
                "baslik": "Henüz Aktif Tarla Düğümü Yok",
                "detay": "Haritaya tıklayarak en az 1 tarla düğümü ekleyin veya üstteki Rastgele/Referans butonlarından bir senaryo yükleyin.",
            }
        )
    elif _all_active_safe(network_result):
        worst = _worst_active_node(network_result)
        worst_cls = classify_lora_link_status(
            worst["route"]["active_margin_db"],
            worst["route"]["active_pdr_pct"],
            worst["route"]["active_fresnel_pct"],
            worst["route"].get("active_diffraction_loss_db", 0.0),
        )
        all_ideal = all(
            classify_lora_link_status(
                r["route"]["active_margin_db"],
                r["route"]["active_pdr_pct"],
                r["route"]["active_fresnel_pct"],
                r["route"].get("active_diffraction_loss_db", 0.0),
            )["tier"] == 1
            for r in active_rows
        )
        if all_ideal:
            if module_key == "E32_14DBM":
                advice_items.append(
                    {
                        "seviye": "basari",
                        "baslik": "Çok Sağlıklı (İdeal) — Mevcut +14 dBm Kurulum Yeterli",
                        "detay": (
                            f"{worst_cls['description']} "
                            "(ETSI yasal sınırı +14 dBm içinde tüm düğümlerde Marj >= 15 dB ve PDR >= %98)."
                        ),
                    }
                )
            else:
                p_14 = dict(params, module_key="E32_14DBM")
                res_14 = evaluate_network(gateway, nodes_raw, p_14, elevation_cache)
                if _all_active_safe(res_14):
                    recommended_module_key = "E32_14DBM"
                    advice_items.append(
                        {
                            "seviye": "basari",
                            "baslik": "Çok Sağlıklı (İdeal) — +14 dBm ETSI Yasal Modu da Yeterli",
                            "detay": (
                                f"{worst_cls['description']} "
                                f"Seçili {MODULE_PROFILES[module_key]['short_label']} yerine E32-900T20D (+14 dBm) yasal moduyla da tüm hedefler sağlanıyor."
                            ),
                        }
                    )
                else:
                    advice_items.append(
                        {
                            "seviye": "basari",
                            "baslik": f"Çok Sağlıklı (İdeal) — {MODULE_PROFILES[module_key]['short_label']} Yeterli",
                            "detay": worst_cls["description"],
                        }
                    )
        else:
            if module_key != "E32_14DBM":
                res_14 = evaluate_network(gateway, nodes_raw, dict(params, module_key="E32_14DBM"), elevation_cache)
                if _all_active_safe(res_14):
                    recommended_module_key = "E32_14DBM"
            advice_items.append(
                {
                    "seviye": "oneri",
                    "baslik": f"İş Görür / Güvenli (Periyodik Veri İçin Yeterli) — En Kritik Hat: {worst['name']}",
                    "detay": (
                        f"{worst_cls['description']} "
                        "Ek direk yükseltmesine (9–10 m) veya ilave röle donanımına gerek yoktur."
                    ),
                }
            )
    else:
        worst = _worst_active_node(network_result)
        w_rt = worst["route"]
        w_diff = float(w_rt.get("active_diffraction_loss_db", 0.0))
        worst_cls = classify_lora_link_status(
            w_rt["active_margin_db"],
            w_rt["active_pdr_pct"],
            w_rt["active_fresnel_pct"],
            w_diff,
        )
        advice_items.append(
            {
                "seviye": worst_cls["advice_seviye"],
                "baslik": f"{worst_cls['label']}: {worst['name']} ({worst['dist_m']:.0f} m)",
                "detay": (
                    f"Marj = {w_rt['active_margin_db']:.1f} dB, PDR = %{w_rt['active_pdr_pct']:.1f}, "
                    f"Fresnel = %{w_rt['active_fresnel_pct']:.1f}, Kırınım Kaybı = {w_diff:.2f} dB. "
                    f"{worst_cls['description']} "
                    "Aşağıdaki 4 paralel çözüm seçeneğini (Seçenek A/B/C/D) maliyet ve performans açısından kıyaslayabilirsiniz."
                ),
            }
        )

        # --- SEÇENEK A: Sadece Ev (Gateway) Antenini Yükseltme (Tarla direği sabit) ---
        opt_a_solved = False
        opt_a_h = None
        opt_a_res = None
        h_scan = round(h_gw_m + 0.5, 1)
        while h_scan <= 15.0 + 1e-6:
            cand_res = evaluate_network(gateway, nodes_raw, dict(params, h_gw_m=h_scan), elevation_cache)
            opt_a_res = cand_res
            if _all_active_safe(cand_res):
                opt_a_solved = True
                opt_a_h = round(h_scan, 1)
                break
            h_scan += 0.5
        if opt_a_solved and opt_a_h is not None:
            extra_a = round((opt_a_h - h_gw_m) * gw_mast_rate, 0)
            options_comparison.append(
                {
                    "secenek": "Seçenek A (Sadece Ev Anteni)",
                    "durum": "Kurtarıyor",
                    "mudahale": f"Tarla direği {h_node_m:.1f} m sabitken Ev antenini {h_gw_m:.1f} m → {opt_a_h:.1f} m'ye çıkarın.",
                    "sonuc": _format_worst_metrics(opt_a_res),
                    "ek_maliyet_tl": extra_a,
                    "seviye": "basari",
                }
            )
            recommended_h_gw = opt_a_h
        else:
            fallback_a = opt_a_res or evaluate_network(gateway, nodes_raw, dict(params, h_gw_m=15.0), elevation_cache)
            extra_a = round(max(0.0, 15.0 - h_gw_m) * gw_mast_rate, 0)
            options_comparison.append(
                {
                    "secenek": "Seçenek A (Sadece Ev Anteni)",
                    "durum": "Tek Başına Yetmiyor",
                    "mudahale": f"Ev anteni 15.0 m (tavan) yapılsa dahi tüm hedefler sağlanamıyor.",
                    "sonuc": _format_worst_metrics(fallback_a),
                    "ek_maliyet_tl": extra_a,
                    "seviye": "uyari",
                }
            )

        # --- SEÇENEK B: Sadece Tarla Direği / Karma (Ev 4-5 m sınırında kalırsa) ---
        opt_b_solved = False
        opt_b_node_h = None
        opt_b_gw_h = min(h_gw_m, 5.0)
        opt_b_res = None
        min_cur_node_h = min((n["h_node_m"] for n in nodes_raw), default=h_node_m)
        for gw_cap in sorted({round(min(h_gw_m, 5.0), 1), 4.5, 5.0}):
            n_scan = round(min_cur_node_h + 0.5, 1)
            while n_scan <= 5.0 + 1e-6:
                nodes_b = [dict(n, h_node_m=max(n["h_node_m"], n_scan)) for n in nodes_raw]
                cand_res = evaluate_network(
                    gateway, nodes_b, dict(params, h_gw_m=gw_cap, h_node_m=n_scan), elevation_cache
                )
                opt_b_res = cand_res
                if _all_active_safe(cand_res):
                    opt_b_solved = True
                    opt_b_node_h = round(n_scan, 1)
                    opt_b_gw_h = gw_cap
                    break
                n_scan += 0.5
            if opt_b_solved:
                break
        if opt_b_solved and opt_b_node_h is not None:
            added_node_m = (
                sum(max(0.0, opt_b_node_h - n["h_node_m"]) for n in nodes_raw)
                if nodes_raw
                else max(0.0, opt_b_node_h - h_node_m)
            )
            extra_b = round(
                added_node_m * node_mast_rate
                + max(0.0, opt_b_gw_h - h_gw_m) * gw_mast_rate,
                0,
            )
            options_comparison.append(
                {
                    "secenek": "Seçenek B (Tarla Direği / Ev ≤5m)",
                    "durum": "Kurtarıyor",
                    "mudahale": f"Ev {opt_b_gw_h:.1f} m'de kalırken Tarla direklerini en az {opt_b_node_h:.1f} m'ye çıkarın.",
                    "sonuc": _format_worst_metrics(opt_b_res),
                    "ek_maliyet_tl": extra_b,
                    "seviye": "basari",
                }
            )
        else:
            nodes_b_fb = [dict(n, h_node_m=max(n["h_node_m"], 5.0)) for n in nodes_raw]
            fallback_b = opt_b_res or evaluate_network(
                gateway, nodes_b_fb, dict(params, h_gw_m=min(h_gw_m, 5.0), h_node_m=5.0), elevation_cache
            )
            added_fb_m = (
                sum(max(0.0, 5.0 - n["h_node_m"]) for n in nodes_raw)
                if nodes_raw
                else max(0.0, 5.0 - h_node_m)
            )
            extra_b = round(added_fb_m * node_mast_rate, 0)
            options_comparison.append(
                {
                    "secenek": "Seçenek B (Tarla Direği / Ev ≤5m)",
                    "durum": "Tek Başına Yetmiyor",
                    "mudahale": f"Ev {min(h_gw_m, 5.0):.1f} m + Tarla direği 5.0 m sınırında bile zayıflık sürüyor.",
                    "sonuc": _format_worst_metrics(fallback_b),
                    "ek_maliyet_tl": extra_b,
                    "seviye": "uyari",
                }
            )

        # --- SEÇENEK C: Çoklu Atlama / Röle (Multi-Hop) ---
        used_relays = sorted(
            {r["route"]["relay_name"] for r in active_rows if r["route"]["relay_name"] is not None}
        )
        mid_candidates = [
            r for r in active_rows if r["dist_m"] < worst["dist_m"] and r["direct_sim"]["link_margin_db"] >= 5.0
        ]
        if len(active_rows) >= 2 and mid_candidates:
            best_mid = min(mid_candidates, key=lambda c: abs(c["dist_m"] - worst["dist_m"] * 0.48))
            nodes_relay_try = [
                dict(n, is_relay=(int(n["id"]) == int(best_mid["id"]) or bool(n.get("is_relay"))))
                for n in nodes_raw
            ]
            res_c = evaluate_network(gateway, nodes_relay_try, params, elevation_cache)
            c_safe = _all_active_safe(res_c)
            extra_c = 0.0 if any(n.get("is_relay") for n in nodes_raw) else round(relay_solar_rate, 0)
            options_comparison.append(
                {
                    "secenek": "Seçenek C (Çoklu Atlama / Röle)",
                    "durum": "Kurtarıyor" if c_safe else "Kısmen İyileştiriyor",
                    "mudahale": (
                        f"Aktif röle ({', '.join(used_relays)}) zaten devrede; diğer ara engeller için direk/anten desteği gerekir."
                        if used_relays and not c_safe
                        else f"{best_mid['name']} ({best_mid['dist_m']:.0f} m) düğümünü röle yapın."
                    ),
                    "sonuc": _format_worst_metrics(res_c),
                    "ek_maliyet_tl": extra_c,
                    "seviye": "basari" if c_safe else "oneri",
                }
            )
        else:
            extra_c = round(
                (
                    MARKET_PRICES_TRY["ESP32"]
                    + MODULE_PROFILES[module_key]["cost_try"]
                    + MARKET_PRICES_TRY["ANT_2DBI"]
                    + MARKET_PRICES_TRY["MP1584"]
                    + MARKET_PRICES_TRY["IP65_BOX"]
                    + MARKET_PRICES_TRY["NODE_MAST_PER_M"] * 2.0
                    + MARKET_PRICES_TRY["RELAY_SOLAR_5W"]
                )
                * fx_mult,
                0,
            )
            options_comparison.append(
                {
                    "secenek": "Seçenek C (Çoklu Atlama / Röle)",
                    "durum": "Ek Röle Düğümü Gerekir",
                    "mudahale": "Uygun ara düğüm yok; hattın ortasındaki yüksek noktaya 1 adet bağımsız Röle Düğümü ekleyin.",
                    "sonuc": f"Mesafe iki kısa atlamaya bölünür (~{worst['dist_m'] / 2:.0f} m + {worst['dist_m'] / 2:.0f} m)",
                    "ek_maliyet_tl": extra_c,
                    "seviye": "oneri",
                }
            )

        # --- SEÇENEK D: Anten Kazancı (5-8 dBi) veya Modül Gücü (+20 / +30 dBm) ---
        d_trials = [
            ("5 dBi Ev + 5 dBi Tarla Anten", module_key, 5.0, 5.0),
            ("8 dBi Ev + 5 dBi Tarla Anten", module_key, 8.0, 5.0),
            ("E32-900T20D (+20 dBm) + 5 dBi Anten", "E32_20DBM", max(g_gw_dbi, 5.0), max(g_node_dbi, 5.0)),
            ("E32-900T30D (+30 dBm / 1W) + 5/8 dBi Anten", "E32_30DBM", max(g_gw_dbi, 5.0), max(g_node_dbi, 5.0)),
        ]
        cur_node_ant_cost = (
            sum(_antenna_unit_price(n["g_node_dbi"], fx_mult) for n in nodes_raw)
            if nodes_raw
            else _antenna_unit_price(g_node_dbi, fx_mult)
        )
        cur_hw_cost = (
            (1 + n_fields) * MODULE_PROFILES[module_key]["cost_try"] * fx_mult
            + _antenna_unit_price(g_gw_dbi, fx_mult)
            + cur_node_ant_cost
        )
        opt_d_desc = None
        opt_d_res = None
        opt_d_extra = 0.0
        opt_d_status = "RF Marjı Artar (Fresnel Engeli Kısıtlı)"

        for desc_d, mk_d, gg_d, gn_d in d_trials:
            nodes_d = [dict(n, g_node_dbi=max(n["g_node_dbi"], gn_d)) for n in nodes_raw]
            cand_d = evaluate_network(
                gateway,
                nodes_d,
                dict(params, module_key=mk_d, g_gw_dbi=gg_d, g_node_dbi=gn_d),
                elevation_cache,
            )
            opt_d_res = cand_d
            new_node_ant_cost = (
                sum(_antenna_unit_price(n["g_node_dbi"], fx_mult) for n in nodes_d)
                if nodes_d
                else _antenna_unit_price(gn_d, fx_mult)
            )
            new_hw_cost = (
                (1 + n_fields) * MODULE_PROFILES[mk_d]["cost_try"] * fx_mult
                + _antenna_unit_price(gg_d, fx_mult)
                + new_node_ant_cost
            )
            opt_d_extra = round(max(0.0, new_hw_cost - cur_hw_cost), 0)
            opt_d_desc = desc_d
            w_d = _worst_active_node(cand_d)
            if _all_active_safe(cand_d):
                opt_d_status = "Kurtarıyor"
                recommended_module_key = mk_d
                recommended_g_gw = gg_d
                recommended_g_node = gn_d
                break
            if w_d and w_d["route"]["active_margin_db"] >= 10.0 and w_d["route"]["active_pdr_pct"] >= 95.0:
                opt_d_status = "Marj & PDR Kurtarıyor (Fresnel < %60)"
                recommended_module_key = mk_d
                recommended_g_gw = gg_d
                recommended_g_node = gn_d
                break

        options_comparison.append(
            {
                "secenek": "Seçenek D (Anten Kazancı / Modül Gücü)",
                "durum": opt_d_status,
                "mudahale": f"{opt_d_desc} seçin (direk yüksekliği değişmeden).",
                "sonuc": _format_worst_metrics(opt_d_res) if opt_d_res else "-",
                "ek_maliyet_tl": opt_d_extra,
                "seviye": "basari" if opt_d_status == "Kurtarıyor" else "oneri",
            }
        )

    etsi_check = check_etsi_compliance(
        module_key,
        g_gw_dbi,
        [float(n["g_node_dbi"]) for n in nodes_raw],
        default_g_node_dbi=g_node_dbi,
    )
    etsi_note = None
    if not etsi_check["is_compliant"] or not MODULE_PROFILES[recommended_module_key]["etsi_legal"]:
        etsi_note = (
            f"ETSI EN 300 220 Yasal Bilgi Notu ({etsi_check['message']}): Türkiye ve AB'de 868 MHz "
            "lisanssız ISM bandında genel alt bantlarda azami ERP çıkışı +14 dBm (16.15 dBm EIRP) ve "
            "%1 görev döngüsüdür."
        )

    # Dinamik BOM Tablosu (Kullanıcının aktif kurulumu + Direk yükseltme maliyetleri + Güncel Türkiye piyasa fiyatları)
    total_units = 1 + n_fields
    active_mod = MODULE_PROFILES[module_key]
    relay_count = sum(1 for n in nodes_raw if n.get("is_relay")) or sum(
        1 for r in active_rows if r.get("is_acting_relay")
    )

    node_heights = [float(n["h_node_m"]) for n in nodes_raw]
    total_node_mast_m = round(sum(node_heights), 2) if node_heights else round(h_node_m, 2)
    if not node_heights or len({round(h, 2) for h in node_heights}) == 1:
        h_disp = node_heights[0] if node_heights else h_node_m
        mast_desc = f"Tarla Düğümü Direk/Boru Yükseltme Payı ({max(1, n_fields)} düğüm × {h_disp:.1f} m × 65 TL/m)"
    else:
        mast_desc = f"Tarla Düğümü Direk/Boru Yükseltme Payı ({n_fields} düğüm toplam {total_node_mast_m:.1f} m × 65 TL/m)"

    node_gains = [float(n["g_node_dbi"]) for n in nodes_raw]
    if not node_gains or len({round(g, 1) for g in node_gains}) == 1:
        g_disp = node_gains[0] if node_gains else g_node_dbi
        node_ant_desc = _antenna_model_label(g_disp, is_gw=False)
        node_ant_unit_try = _antenna_unit_price(g_disp, fx_mult)
        node_ant_base_usd = round(_antenna_unit_price(g_disp, 1.0) / BASE_USD_TRY, 2)
    else:
        node_ant_desc = "868 MHz Karma Kazançlı (Omni / Yönlü Yagi) Anten + Pigtail"
        node_ant_unit_try = round(sum(_antenna_unit_price(g, fx_mult) for g in node_gains) / len(node_gains), 2)
        node_ant_base_usd = round(
            (sum(_antenna_unit_price(g, 1.0) for g in node_gains) / len(node_gains)) / BASE_USD_TRY, 2
        )

    bom_rows = [
        {
            "Kategori": "Mikrodenetleyici",
            "Bileşen / Model": "ESP32-WROOM-32 DevKit (Wi-Fi/BLE + Deep Sleep)",
            "Kullanım Yeri": "Ev (Gateway) + Tüm Tarla Düğümleri",
            "Adet": float(total_units),
            "Baz USD ($)": round(MARKET_PRICES_TRY["ESP32"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": round(MARKET_PRICES_TRY["ESP32"] * fx_mult, 2),
        },
        {
            "Kategori": "868 MHz LoRa Radyo",
            "Bileşen / Model": active_mod["part_name"],
            "Kullanım Yeri": "Ev (Gateway) + Tüm Tarla Düğümleri",
            "Adet": float(total_units),
            "Baz USD ($)": round(active_mod["cost_try"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": round(active_mod["cost_try"] * fx_mult, 2),
        },
        {
            "Kategori": "Gateway Anteni",
            "Bileşen / Model": _antenna_model_label(g_gw_dbi, is_gw=True),
            "Kullanım Yeri": "Ev / Ağ Geçidi",
            "Adet": 1.0,
            "Baz USD ($)": round(_antenna_unit_price(g_gw_dbi, 1.0) / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": _antenna_unit_price(g_gw_dbi, fx_mult),
        },
        {
            "Kategori": "Tarla Anteni",
            "Bileşen / Model": node_ant_desc,
            "Kullanım Yeri": "Tarla Düğümleri",
            "Adet": float(max(1, n_fields)),
            "Baz USD ($)": node_ant_base_usd,
            "Birim Fiyat (TL)": node_ant_unit_try,
        },
        {
            "Kategori": "Gateway Direk & Kablo",
            "Bileşen / Model": f"Ev Anten Direği + Kelepçe + LMR200/RG58 Koaksiyel Payı ({h_gw_m:.1f} m × 120 TL/m)",
            "Kullanım Yeri": "Ev / Ağ Geçidi (Metre Bazlı)",
            "Adet": round(h_gw_m, 2),
            "Baz USD ($)": round(MARKET_PRICES_TRY["GW_MAST_PER_M"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": gw_mast_rate,
        },
        {
            "Kategori": "Tarla Direk Yükseltme",
            "Bileşen / Model": mast_desc,
            "Kullanım Yeri": "Tarla Düğümleri (Metre Bazlı)",
            "Adet": total_node_mast_m,
            "Baz USD ($)": round(MARKET_PRICES_TRY["NODE_MAST_PER_M"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": node_mast_rate,
        },
        {
            "Kategori": "Güç Regülatörü",
            "Bileşen / Model": "MP1584EN 12V -> 3.3V / 5V Yüksek Verimli Buck Dönüştürücü",
            "Kullanım Yeri": "Ev + 12V Akülü Tarla Düğümleri",
            "Adet": float(total_units),
            "Baz USD ($)": round(MARKET_PRICES_TRY["MP1584"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": round(MARKET_PRICES_TRY["MP1584"] * fx_mult, 2),
        },
        {
            "Kategori": "Çit & Çevre Sensör Kiti",
            "Bileşen / Model": "Temassız Y.G. Çit Darbe Bobini + 12V Akü Bölücü + LDR Sensör Kiti",
            "Kullanım Yeri": "Tarla Düğümleri",
            "Adet": float(max(1, n_fields)),
            "Baz USD ($)": round(MARKET_PRICES_TRY["SENSOR_KIT"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": round(MARKET_PRICES_TRY["SENSOR_KIT"] * fx_mult, 2),
        },
        {
            "Kategori": "Mekanik & Koruma",
            "Bileşen / Model": "IP65 Sızdırmaz Saha Kutusu + PG7 Rakor + Klemens/Kablo Seti",
            "Kullanım Yeri": "Ev (Dış Ünite) + Tarla Düğümleri",
            "Adet": float(total_units),
            "Baz USD ($)": round(MARKET_PRICES_TRY["IP65_BOX"] / BASE_USD_TRY, 2),
            "Birim Fiyat (TL)": round(MARKET_PRICES_TRY["IP65_BOX"] * fx_mult, 2),
        },
    ]

    if relay_count > 0:
        bom_rows.append(
            {
                "Kategori": "Röle Güç Takviyesi",
                "Bileşen / Model": "5W 18V Küçük Solar Panel + Şarj Kontrol Modülü (Sürekli CAD Röle Desteği)",
                "Kullanım Yeri": "Aktif Röle Düğümü",
                "Adet": float(relay_count),
                "Baz USD ($)": round(MARKET_PRICES_TRY["RELAY_SOLAR_5W"] / BASE_USD_TRY, 2),
                "Birim Fiyat (TL)": relay_solar_rate,
            }
        )

    bom_df = pd.DataFrame(bom_rows)
    bom_df["Toplam Tutar (TL)"] = (bom_df["Adet"] * bom_df["Birim Fiyat (TL)"]).round(2)

    mast_cost_try = float(
        bom_df.loc[
            bom_df["Kategori"].isin(["Gateway Direk & Kablo", "Tarla Direk Yükseltme"]),
            "Toplam Tutar (TL)",
        ].sum()
    )

    return {
        "advice": advice_items,
        "options_comparison": options_comparison,
        "etsi_note": etsi_note,
        "recommended_module_key": recommended_module_key,
        "recommended_h_gw_m": recommended_h_gw,
        "recommended_g_gw_dbi": recommended_g_gw,
        "recommended_g_node_dbi": recommended_g_node,
        "bom_df": bom_df,
        "mast_cost_try": round(mast_cost_try, 2),
        "total_cost_try": round(float(bom_df["Toplam Tutar (TL)"].sum()), 2),
    }


def build_sample_validation_csv(network_result: dict[str, Any]) -> str:
    """
    6. Saha Doğrulama sekmesi için aktif senaryo düğümlerine (veya 4 noktalı örnek mesafeye)
    uyumlu indirilebilir örnek saha ölçüm CSV şablonu üretir.
    """
    offsets = [-1.8, 1.4, -0.9, -2.3, 1.1, -1.5, 0.8, -2.0, 1.3, -1.1]
    rows: list[dict[str, Any]] = []
    active_nodes = [r for r in network_result.get("nodes", []) if not r.get("is_failed_relay")]
    if active_nodes:
        for idx, r in enumerate(active_nodes):
            ds = r["direct_sim"]
            off = offsets[idx % len(offsets)]
            rows.append(
                {
                    "dugum_adi": r["name"],
                    "mesafe_m": round(float(r["dist_m"]), 1),
                    "olculen_rssi_dbm": round(float(ds["rssi_mean_dbm"]) + off, 1),
                    "olculen_snr_db": round(float(ds["snr_mean_db"]) + off * 0.7, 1),
                    "olculen_pdr_pct": round(float(np.clip(ds["pdr_pct"] - abs(off) * 0.4, 0.0, 100.0)), 1),
                    "notlar": "Örnek saha yürüyüş testi (100 paket ortalaması)",
                }
            )
    else:
        for idx, dist_m in enumerate((250.0, 600.0, 1050.0, 1550.0)):
            rows.append(
                {
                    "dugum_adi": f"Test Noktası {idx + 1}",
                    "mesafe_m": dist_m,
                    "olculen_rssi_dbm": round(-98.0 - 9.5 * idx, 1),
                    "olculen_snr_db": round(12.0 - 6.5 * idx, 1),
                    "olculen_pdr_pct": round(max(82.0, 99.5 - 3.2 * idx), 1),
                    "notlar": "Örnek mesafe taraması",
                }
            )
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)


def _match_csv_col(cols_lower: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    for al in aliases:
        if al in cols_lower:
            return cols_lower[al]
    for low_k, orig_k in cols_lower.items():
        if any(al in low_k for al in aliases):
            return orig_k
    return None


def evaluate_field_validation_csv(
    csv_content: bytes | str,
    network_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Yüklenen saha ölçümü CSV dosyasını (düğüm/mesafe, ölçülen RSSI, opsiyonel SNR/PDR)
    aktif simülasyon tahminleriyle eşleştirir; RMSE, MAE, Bias metriklerini ve kıyaslama tablosunu üretir.
    """
    if isinstance(csv_content, bytes):
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
            try:
                text = csv_content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return {"ok": False, "error": "CSV dosyası karakter kodlaması okunamadı (UTF-8 kaydedin)."}
    else:
        text = str(csv_content)

    cleaned_text = text.strip()
    if not cleaned_text:
        return {"ok": False, "error": "Yüklenen CSV dosyası boş."}

    first_line = cleaned_text.splitlines()[0]
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    try:
        raw_df = pd.read_csv(io.StringIO(cleaned_text), sep=sep)
    except Exception as exc:
        return {"ok": False, "error": f"CSV ayrıştırma hatası: {exc}"}

    if raw_df.empty:
        return {"ok": False, "error": "CSV dosyasında ölçüm satırı bulunamadı."}

    cols_lower = {str(c).strip().lower(): str(c) for c in raw_df.columns}
    col_rssi = _match_csv_col(
        cols_lower, ("olculen_rssi_dbm", "measured_rssi_dbm", "measured_rssi", "rssi_dbm", "rssi")
    )
    if col_rssi is None:
        return {
            "ok": False,
            "error": "CSV içinde 'olculen_rssi_dbm' (veya 'rssi') sütunu bulunamadı. Örnek şablonu indirip kontrol edin.",
        }
    col_name = _match_csv_col(cols_lower, ("dugum_adi", "node_name", "dugum", "tarla", "node", "nokta"))
    col_dist = _match_csv_col(cols_lower, ("mesafe_m", "distance_m", "dist_m", "mesafe", "distance"))
    col_snr = _match_csv_col(cols_lower, ("olculen_snr_db", "measured_snr", "snr_db", "snr"))
    col_pdr = _match_csv_col(cols_lower, ("olculen_pdr_pct", "measured_pdr", "pdr_pct", "pdr"))

    if col_name is None and col_dist is None:
        return {
            "ok": False,
            "error": "Eşleştirme için CSV içinde en az 'dugum_adi' veya 'mesafe_m' sütunu bulunmalıdır.",
        }

    params = network_result.get("params", {})
    module_key = str(params.get("module_key", "E32_14DBM"))
    g_gw_dbi = float(params.get("g_gw_dbi", 3.0))
    g_node_dbi = float(params.get("g_node_dbi", 2.0))
    h_gw_m = float(params.get("h_gw_m", 6.0))
    h_node_m = float(params.get("h_node_m", 2.5))
    clutter_pct = float(params.get("clutter_pct", 20.0))
    crop_h = float(params.get("crop_height_m", 0.0))
    bldg_h = float(params.get("building_height_m", 0.0))
    extra_loss = float(params.get("weather_extra_loss_db", 0.0))
    sigma_db = float(params.get("shadowing_sigma_db", SHADOWING_SIGMA_DB))
    mc_trials = min(int(params.get("mc_trials", MONTE_CARLO_TRIALS)), 100_000)
    target_margin_db = float(params.get("target_margin_db", 10.0))
    cable_loss_db = float(params.get("cable_loss_db", CABLE_MISC_LOSS_DB))
    enable_two_ray = bool(params.get("enable_two_ray", False))

    sim_nodes = [r for r in network_result.get("nodes", []) if not r.get("is_failed_relay")]
    nodes_by_lower = {str(r["name"]).strip().lower(): r for r in sim_nodes}

    def _to_float(val: Any) -> float | None:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        s = str(val).strip().replace(",", ".")
        if not s or s.lower() == "nan":
            return None
        try:
            return float(s)
        except ValueError:
            return None

    comp_rows: list[dict[str, Any]] = []
    rssi_errs: list[float] = []
    snr_errs: list[float] = []
    pdr_errs: list[float] = []

    for idx, row in raw_df.iterrows():
        meas_rssi = _to_float(row[col_rssi])
        if meas_rssi is None:
            continue

        raw_name = str(row[col_name]).strip() if (col_name and pd.notna(row[col_name])) else ""
        meas_dist = _to_float(row[col_dist]) if col_dist else None
        matched_node = nodes_by_lower.get(raw_name.lower()) if raw_name else None

        if matched_node is None and raw_name:
            for k_low, cand_n in nodes_by_lower.items():
                if raw_name.lower() in k_low or k_low in raw_name.lower():
                    matched_node = cand_n
                    break

        if matched_node is None and meas_dist is not None and sim_nodes:
            closest = min(sim_nodes, key=lambda r: abs(float(r["dist_m"]) - meas_dist))
            if abs(float(closest["dist_m"]) - meas_dist) <= 25.0:
                matched_node = closest

        if matched_node is not None:
            sim_d = matched_node["direct_sim"]
            eff_dist = float(meas_dist) if meas_dist is not None else float(matched_node["dist_m"])
            label = raw_name or str(matched_node["name"])
            match_src = f"Senaryo Düğümü ({matched_node['name']})"
        elif meas_dist is not None and meas_dist > 0.5:
            d_grid = np.linspace(0.0, float(meas_dist), 30)
            e_grid = np.full(30, 850.0)
            fr_pt = analyze_fresnel_profile(
                d_grid, e_grid, h_tx_m=h_node_m, h_rx_m=h_gw_m,
                crop_height_m=crop_h, building_height_m=bldg_h,
            )
            sim_d = simulate_link(
                dist_m=float(meas_dist),
                fresnel_info=fr_pt,
                module_key=module_key,
                g_tx_dbi=g_node_dbi,
                g_rx_dbi=g_gw_dbi,
                h_tx_m=h_node_m,
                h_rx_m=h_gw_m,
                clutter_pct=clutter_pct,
                crop_height_m=crop_h,
                random_seed=RANDOM_SEED + int(idx) + 1,
                trials=mc_trials,
                extra_loss_db=extra_loss,
                shadowing_sigma_db=sigma_db,
                building_height_m=bldg_h,
                target_margin_db=target_margin_db,
                cable_loss_db=cable_loss_db,
                enable_two_ray=enable_two_ray,
            )
            eff_dist = float(meas_dist)
            label = raw_name or f"Nokta {int(idx) + 1} ({eff_dist:.0f} m)"
            match_src = "Mesafe Bazlı Model Tahmini"
        else:
            continue

        pred_rssi = float(sim_d["rssi_mean_dbm"])
        pred_snr = float(sim_d["snr_mean_db"])
        pred_pdr = float(sim_d["pdr_pct"])
        err_rssi = round(meas_rssi - pred_rssi, 2)
        rssi_errs.append(err_rssi)

        entry: dict[str, Any] = {
            "Nokta / Düğüm": label,
            "Eşleşme": match_src,
            "Mesafe (m)": round(eff_dist, 1),
            "Simülasyon RSSI (dBm)": round(pred_rssi, 2),
            "Ölçülen RSSI (dBm)": round(meas_rssi, 2),
            "Fark ΔRSSI (dB)": err_rssi,
            "Mutlak Hata |e| (dB)": round(abs(err_rssi), 2),
        }

        meas_snr = _to_float(row[col_snr]) if col_snr else None
        if meas_snr is not None:
            e_snr = round(meas_snr - pred_snr, 2)
            snr_errs.append(e_snr)
            entry["Simülasyon SNR (dB)"] = round(pred_snr, 2)
            entry["Ölçülen SNR (dB)"] = round(meas_snr, 2)
            entry["Fark ΔSNR (dB)"] = e_snr

        meas_pdr = _to_float(row[col_pdr]) if col_pdr else None
        if meas_pdr is not None:
            e_pdr = round(meas_pdr - pred_pdr, 2)
            pdr_errs.append(e_pdr)
            entry["Simülasyon PDR (%)"] = round(pred_pdr, 2)
            entry["Ölçülen PDR (%)"] = round(meas_pdr, 2)
            entry["Fark ΔPDR (%)"] = e_pdr

        comp_rows.append(entry)

    if not comp_rows:
        return {
            "ok": False,
            "error": "CSV içindeki hiçbir satır geçerli bir düğüm adı veya mesafe/RSSI değeriyle eşleştirilemedi.",
        }

    errs_arr = np.asarray(rssi_errs, dtype=float)
    rmse_rssi = float(np.sqrt(np.mean(errs_arr ** 2)))
    mae_rssi = float(np.mean(np.abs(errs_arr)))
    bias_rssi = float(np.mean(errs_arr))

    snr_rmse = float(np.sqrt(np.mean(np.asarray(snr_errs) ** 2))) if snr_errs else None
    snr_mae = float(np.mean(np.abs(np.asarray(snr_errs)))) if snr_errs else None
    pdr_rmse = float(np.sqrt(np.mean(np.asarray(pdr_errs) ** 2))) if pdr_errs else None
    pdr_mae = float(np.mean(np.abs(np.asarray(pdr_errs)))) if pdr_errs else None

    return {
        "ok": True,
        "count": len(comp_rows),
        "rmse_rssi_db": round(rmse_rssi, 2),
        "mae_rssi_db": round(mae_rssi, 2),
        "bias_rssi_db": round(bias_rssi, 2),
        "max_abs_err_db": round(float(np.max(np.abs(errs_arr))), 2),
        "rmse_snr_db": round(snr_rmse, 2) if snr_rmse is not None else None,
        "mae_snr_db": round(snr_mae, 2) if snr_mae is not None else None,
        "rmse_pdr_pct": round(pdr_rmse, 2) if pdr_rmse is not None else None,
        "mae_pdr_pct": round(pdr_mae, 2) if pdr_mae is not None else None,
        "shadowing_sigma_db": sigma_db,
        "comparison_df": pd.DataFrame(comp_rows),
    }
