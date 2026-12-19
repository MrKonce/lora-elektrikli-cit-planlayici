"""
test_platform.py
lora_cit_planlayici modülleri için doğrulama testleri:
1. Referans 4 tarla senaryosu mesafe ve azimut doğruluğu
2. Rastgele senaryo ve boş (sadece Ana Ev) senaryo güvenliği
3. Takvim & bölgesel mahsül fenolojisi (Ayçiçeği, Mısır, Buğday - kış/ilkbahar/yaz)
4. Monte Carlo (seed=42) tekrarlanabilirlik kontrolü
5. Clutter sınır değerleri (%0 ve %100), Multi-Hop ve Failover testi
6. Çevrimdışı (offline_mode=True) yedek mod ve canlı Overpass/Sentinel-2 API testi
7. IEEE 300 DPI grafik ve CSV çıktılarının üretimi ve DPI doğrulaması
"""

from __future__ import annotations

import datetime
import shutil
from pathlib import Path

from PIL import Image

from coverage_map import build_combined_coverage_png, build_coverage_png, compute_radial_coverage
from export_ieee import build_summary_tables, export_all_ieee_outputs, export_paper_summary_report
from profile_manager import delete_profile, ensure_default_profiles, list_profiles, load_profile, save_profile
from geo_services import (
    CROP_PROFILES_TR,
    GEO_CACHE_FILE,
    _score_clutter_metrics,
    build_random_scenario,
    build_reference_scenario,
    calculate_azimuth_deg,
    compute_study_area_bbox,
    estimate_clutter_overpass,
    estimate_daily_crop_and_season,
    fetch_recent_sentinel2_imagery_and_ndvi,
    fetch_usd_try_rate,
    get_last_dem_status,
    get_link_elevation_profile,
    haversine_distance_m,
    parse_parcel_file,
)
from rf_engine import (
    GW_ANTENNA_OPTIONS,
    MODULE_PROFILES,
    NODE_ANTENNA_OPTIONS,
    RANDOM_SEED,
    analyze_fresnel_profile,
    build_hop_decision_summaries,
    build_sample_validation_csv,
    calculate_daily_energy,
    calculate_duty_cycle_info,
    calculate_toa_ms,
    check_etsi_compliance,
    clutter_to_rf_params,
    compute_effective_pdr_pct,
    evaluate_field_validation_csv,
    evaluate_network,
    generate_recommendations_and_bom,
    solve_fresnel_clearance_targets,
)


def run_all_tests() -> None:
    # 1. Referans senaryo mesafe ve azimut doğrulaması
    gw, nodes = build_reference_scenario()
    expected = [
        ("Düğüm 1", 725.0, 238.0),
        ("Düğüm 2", 950.0, 188.0),
        ("Düğüm 3 (Röle)", 700.0, 132.0),
        ("Düğüm 4", 1700.0, 132.0),
    ]
    assert len(nodes) == 4
    for node, (ename, edist, eaz) in zip(nodes, expected):
        assert node["name"] == ename
        d = haversine_distance_m(gw["lat"], gw["lon"], node["lat"], node["lon"])
        az = calculate_azimuth_deg(gw["lat"], gw["lon"], node["lat"], node["lon"])
        assert abs(d - edist) < 0.5, f"{ename} mesafe hatası: {d} != {edist}"
        assert abs(az - eaz) < 0.2, f"{ename} azimut hatası: {az} != {eaz}"

    # 1b. Rastgele senaryo ve boş senaryo kontrolü
    rgw, rnodes = build_random_scenario(39.5842, 32.1456, node_count=5, max_dist_m=1750.0, seed=7)
    assert len(rnodes) == 5
    for nd in rnodes:
        d = haversine_distance_m(rgw["lat"], rgw["lon"], nd["lat"], nd["lon"])
        assert 250.0 <= d <= 1850.0

    blank_params = {
        "module_key": "E32_14DBM",
        "h_gw_m": 6.0,
        "g_gw_dbi": 3.0,
        "h_node_m": 2.0,
        "g_node_dbi": 2.0,
        "clutter_pct": 20.0,
        "crop_height_m": 0.0,
        "offline_mode": True,
        "manual_delta_h": 0.0,
        "failover_mode": False,
    }
    blank_res = evaluate_network(gw, [], blank_params)
    assert blank_res["summary"]["node_count"] == 0
    blank_adv = generate_recommendations_and_bom(blank_res)
    assert len(blank_adv["bom_df"]) >= 7

    # 1c. Takvim & bölgesel mahsül fenolojisi doğrulaması
    dec_sunflower = estimate_daily_crop_and_season(39.5842, 32.1456, datetime.date(2026, 12, 10), "AYCICEGI")
    jul_sunflower = estimate_daily_crop_and_season(39.5842, 32.1456, datetime.date(2026, 7, 20), "AYCICEGI")
    jul_corn = estimate_daily_crop_and_season(39.5842, 32.1456, datetime.date(2026, 7, 25), "MISIR")
    may_wheat = estimate_daily_crop_and_season(39.5842, 32.1456, datetime.date(2026, 5, 25), "BUGDAY")
    aug_wheat = estimate_daily_crop_and_season(39.5842, 32.1456, datetime.date(2026, 8, 15), "BUGDAY")

    assert dec_sunflower["crop_height_m"] <= 0.1 and dec_sunflower["season_tr"] == "Kış"
    assert jul_sunflower["crop_height_m"] >= 1.6 and jul_sunflower["season_tr"] == "Yaz"
    assert jul_corn["crop_height_m"] >= 2.0
    assert may_wheat["crop_height_m"] >= 0.7 and aug_wheat["crop_height_m"] <= 0.1

    # 2. Clutter sınır değerleri
    n0, l0 = clutter_to_rf_params(0)
    n100, l100 = clutter_to_rf_params(100)
    assert abs(n0 - 2.5) < 1e-6 and abs(l0 - 0.0) < 1e-6
    assert abs(n100 - 3.4) < 1e-6 and abs(l100 - 3.6) < 1e-6

    # 3. ToA doğrulaması (SF7 < SF12)
    toa7 = calculate_toa_ms(7)
    toa12 = calculate_toa_ms(12)
    assert 40.0 < toa7 < 80.0 and 1000.0 < toa12 < 1800.0

    # 4. Çevrimdışı mod ve Monte Carlo tekrarlanabilirlik (seed=42)
    base_params = dict(blank_params, clutter_pct=40.0)
    res1 = evaluate_network(gw, nodes, base_params)
    res2 = evaluate_network(gw, nodes, base_params)
    for r1, r2 in zip(res1["nodes"], res2["nodes"]):
        assert r1["direct_sim"]["pdr_pct"] == r2["direct_sim"]["pdr_pct"]
        assert r1["direct_sim"]["rssi_mean_dbm"] == r2["direct_sim"]["rssi_mean_dbm"]
        assert r1["route"]["active_pdr_pct"] == r2["route"]["active_pdr_pct"]

    # 5. Yaz 2m mısır senaryosu zayıflatması ve Düğüm 4 için Çoklu Atlama (Multi-Hop)
    summer_params = dict(base_params, clutter_pct=60.0, crop_height_m=2.0)
    res_summer = evaluate_network(gw, nodes, summer_params)
    n4_spring = next(r for r in res1["nodes"] if r["id"] == 4)
    n4_summer = next(r for r in res_summer["nodes"] if r["id"] == 4)
    assert n4_summer["direct_sim"]["rssi_mean_dbm"] < n4_spring["direct_sim"]["rssi_mean_dbm"]
    assert n4_summer["route"]["relay_id"] == 3
    assert n4_summer["route"]["active_pdr_pct"] > n4_summer["direct_sim"]["pdr_pct"]

    # 6. Röle Arıza Testi (Failover)
    res_failover = evaluate_network(gw, nodes, dict(summer_params, failover_mode=True))
    n3_fail = next(r for r in res_failover["nodes"] if r["id"] == 3)
    n4_fail = next(r for r in res_failover["nodes"] if r["id"] == 4)
    assert n3_fail["is_failed_relay"] is True
    assert n4_fail["route"]["relay_id"] != 3
    assert res_failover["failover_report"]["triggered"] is True

    # 7. Çevrimdışı rakım profili 30 nokta kontrolü
    prof = get_link_elevation_profile(
        gw["lat"], gw["lon"], nodes[0]["lat"], nodes[0]["lon"],
        num_points=30, offline_mode=True, manual_delta_h=15.0
    )
    assert len(prof["elevations_m"]) == 30
    assert abs(prof["delta_h_m"] - 15.0) < 1e-6

    # 8. Overpass (waterway dahil) + Sentinel-2 L2A + Canlı FX + KML/GeoJSON Parsel testleri
    ov_res = estimate_clutter_overpass(gw, nodes)
    assert "clutter_pct" in ov_res and "waterway" in ov_res["counts"] and "node_corridors" in ov_res
    assert isinstance(ov_res["node_corridors"], list)
    if ov_res["ok"] and not ov_res.get("is_cached"):
        assert len(ov_res["node_corridors"]) == len(nodes)
        assert ov_res["clutter_loss_db"] <= 3.6
        for nc in ov_res["node_corridors"]:
            for req_k in ("clutter_pct", "n_exp", "zone_label", "bldg_hits", "tree_hits"):
                assert req_k in nc
    s2_res = fetch_recent_sentinel2_imagery_and_ndvi(gw, nodes, target_date=datetime.date(2026, 12, 10))
    assert "ok" in s2_res and "message" in s2_res
    fx_res = fetch_usd_try_rate()
    assert fx_res["rate"] > 10.0
    print("  Overpass:", ov_res["ok"], "|", ov_res["message"])
    print("  Sentinel-2:", s2_res["ok"], "|", s2_res["message"])
    print("  FX USD/TRY:", fx_res["ok"], "|", fx_res["rate"], fx_res["source"])

    sample_kml = """<?xml version="1.0" encoding="UTF-8"?>
    <kml xmlns="http://www.opengis.net/kml/2.2">
      <Document>
        <Placemark>
          <name>101/5 Tarla</name>
          <Polygon><outerBoundaryIs><LinearRing><coordinates>
            32.1450,39.5840,0 32.1470,39.5840,0 32.1470,39.5855,0 32.1450,39.5855,0 32.1450,39.5840,0
          </coordinates></LinearRing></outerBoundaryIs></Polygon>
        </Placemark>
      </Document>
    </kml>""".encode("utf-8")
    kml_parsed = parse_parcel_file("tkgm_ornek.kml", sample_kml)
    assert kml_parsed["ok"] is True and kml_parsed["feature_count"] == 1 and kml_parsed["area_dekar"] > 15.0

    # 8b. Sekme 2 Fresnel hedef çözücü testi
    import numpy as np
    d_test = np.linspace(0.0, 700.0, 30)
    e_test = np.full(30, 850.0)
    e_test[22] = 852.5  # Gateway'e yakın 2.5m sırt engeli -> GW yükseltmesi ile kurtarılır
    fr_bad = analyze_fresnel_profile(d_test, e_test, h_tx_m=3.0, h_rx_m=4.0, crop_height_m=0.0)
    rem = solve_fresnel_clearance_targets(fr_bad, h_gw_m=4.0, h_node_m=3.0, crop_height_m=0.0)
    assert rem["is_healthy"] is False and rem["req_h_gw_m"] is not None

    # 9. Güncel piyasa fiyatları, direk maliyeti ve 4 seçenekli mühendislik tavsiyesi
    adv = generate_recommendations_and_bom(res_summer)
    assert len(adv["advice"]) >= 1
    assert len(adv["options_comparison"]) == 4, f"4 seçenek bekleniyordu: {len(adv['options_comparison'])}"
    bom_df = adv["bom_df"]
    assert float(bom_df.loc[bom_df["Kategori"] == "Mikrodenetleyici", "Birim Fiyat (TL)"].iloc[0]) == 435.0
    assert float(bom_df.loc[bom_df["Kategori"] == "868 MHz LoRa Radyo", "Birim Fiyat (TL)"].iloc[0]) == 650.0
    assert float(bom_df.loc[bom_df["Kategori"] == "Gateway Direk & Kablo", "Toplam Tutar (TL)"].iloc[0]) == 6.0 * 120.0
    assert float(bom_df.loc[bom_df["Kategori"] == "Tarla Direk Yükseltme", "Toplam Tutar (TL)"].iloc[0]) == 4 * 2.0 * 65.0
    assert adv["mast_cost_try"] == 6.0 * 120.0 + 4 * 2.0 * 65.0
    assert adv["total_cost_try"] > 0

    adv_fx = generate_recommendations_and_bom(res_summer, fx_rate=55.0)
    assert float(adv_fx["bom_df"].loc[adv_fx["bom_df"]["Kategori"] == "Mikrodenetleyici", "Birim Fiyat (TL)"].iloc[0]) == round(435.0 * 1.1, 2)

    # 10. IEEE 300 DPI Dışa Aktarım Doğrulaması (fig0..fig5)
    test_out = Path(__file__).resolve().parent / "_test_cikti_makale"
    if test_out.exists():
        shutil.rmtree(test_out)
    export_all_ieee_outputs(res_summer, adv["bom_df"], out_dir=test_out)
    for pname in [
        "fig0_uydu_topoloji.png",
        "fig1_rssi_mesafe.png",
        "fig2a_link_marji.png",
        "fig2b_monte_carlo_pdr.png",
        "fig3a_toa.png",
        "fig3b_gunluk_enerji.png",
        "fig4a_fresnel_t1_t2.png",
        "fig4b_fresnel_t3_t4.png",
        "fig5_kapsama_haritasi.png",
    ]:
        fpath = test_out / pname
        assert fpath.exists() and fpath.stat().st_size > 10_000, f"Eksik makale grafiği: {pname}"
        with Image.open(fpath) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 300 and round(dpi[1]) == 300

    for cname in [
        "tablo1_dugum_rf_ozet.csv",
        "tablo2_tek_vs_coklu_atlama.csv",
        "tablo3_toa_ve_enerji_sf7_sf12.csv",
        "tablo4_onerilen_bom_maliyet.csv",
    ]:
        cpath = test_out / cname
        assert cpath.exists() and cpath.stat().st_size > 50

    shutil.rmtree(test_out)

    # 11. Profil Yöneticisi (profiles/*.json) + Birleşik Kapsama + Çorlu Şehir Merkezi Overpass >= %60 Testi
    ensure_default_profiles()
    profs = list_profiles()
    pnames = [p["name"] for p in profs]
    assert "Kendi Arazim" in pnames and "Hoca Sunum / Demo Profili" in pnames
    kendi = load_profile("Kendi Arazim")
    assert kendi is not None and len(kendi["nodes"]) == 4

    tmp_prof = dict(kendi, name="_SelfTest_Profil", clutter_pct=70)
    save_profile(tmp_prof)
    reloaded = load_profile("_SelfTest_Profil")
    assert reloaded is not None and reloaded["clutter_pct"] == 70
    assert delete_profile("_SelfTest_Profil") is True

    cov_h = compute_radial_coverage(gw["lat"], gw["lon"], 6.5, 2.0, 17.0, 2.0, summer_params, 2000.0)
    cov_f = compute_radial_coverage(nodes[2]["lat"], nodes[2]["lon"], 2.0, 6.5, 16.0, 3.0, summer_params, 2000.0)
    rgba_f, _ = build_coverage_png(cov_f, "field", px=120)
    rgba_c, _ = build_combined_coverage_png(cov_h, cov_f, px=140)
    assert rgba_f.shape == (120, 120, 4) and rgba_c.shape == (140, 140, 4)

    corlu_ov = estimate_clutter_overpass({"name": "Çorlu Çarşı", "lat": 41.1591, "lon": 27.8041}, [])
    print("  Çorlu Overpass Self-Test:", corlu_ov["ok"], "|", corlu_ov["clutter_pct"], "|", corlu_ov["message"])
    assert corlu_ov["ok"] is True and corlu_ov["clutter_pct"] >= 60, f"Çorlu bina yoğunluğu >= 60 bekleniyordu: {corlu_ov}"

    # 11b. Makale Varsayılan Senaryosu ("Kendi Arazim") birebir korunum + Düğüm bazlı h_node + Atlama Karar Özeti testi
    assert kendi["gateway"]["lat"] == 41.215 and kendi["gateway"]["lon"] == 27.515
    assert kendi["h_gw_m"] == 7.0 and kendi["g_gw_dbi"] == 3
    assert kendi["h_node_m"] == 2.5 and kendi["g_node_dbi"] == 2
    assert kendi["module_key"] == "E32_14DBM" and kendi["crop_height_m"] == 1.9 and kendi["clutter_pct"] == 50
    paper_params = {
        "module_key": kendi["module_key"],
        "h_gw_m": kendi["h_gw_m"],
        "g_gw_dbi": kendi["g_gw_dbi"],
        "h_node_m": kendi["h_node_m"],
        "g_node_dbi": kendi["g_node_dbi"],
        "clutter_pct": kendi["clutter_pct"],
        "crop_height_m": kendi["crop_height_m"],
        "offline_mode": False,
        "manual_delta_h": 0.0,
        "failover_mode": False,
        "weather_extra_loss_db": 0.0,
    }
    paper_res = evaluate_network(kendi["gateway"], kendi["nodes"], paper_params)
    if paper_res["api_online"]:
        p_t1, p_t2, p_t3, p_t4 = paper_res["nodes"]
        assert abs(p_t1["direct_sim"]["link_margin_db"] - 10.58) < 0.05
        assert abs(p_t2["direct_sim"]["link_margin_db"] - 11.16) < 0.05
        assert abs(p_t3["direct_sim"]["link_margin_db"] - 11.63) < 0.05
        assert abs(p_t4["direct_sim"]["link_margin_db"] - 12.43) < 0.05
        assert abs(p_t4["route"]["active_margin_db"] - 12.43) < 0.05
        assert p_t4["route"]["relay_id"] is None
        assert p_t4["direct_sim"]["optimal_sf"] == 11
        assert abs(p_t4["route"]["active_toa_ms"] - 659.46) < 0.05
        assert abs(p_t3["active_energy"]["mah_per_day_rail"] - 7.35) < 0.05
        print("  Makale 4-Tarla Doğrulaması: BİREBİR KORUNDU (T4: 12.43 dB doğrudan, SF11, 659.46 ms)")

    # Düğüm bazlı h_node testi: Sadece Düğüm 4 yüksekliği 2.5 m -> 9.0 m yapılınca Düğüm 1 değişmemeli, Düğüm 4 iyileşmeli
    custom_nodes = [dict(n, h_node_m=(9.0 if n["id"] == 4 else 2.5)) for n in kendi["nodes"]]
    custom_res = evaluate_network(kendi["gateway"], custom_nodes, dict(paper_params, offline_mode=True))
    base_off_res = evaluate_network(kendi["gateway"], kendi["nodes"], dict(paper_params, offline_mode=True))
    assert custom_res["nodes"][0]["direct_sim"]["path_loss_db"] == base_off_res["nodes"][0]["direct_sim"]["path_loss_db"]
    assert custom_res["nodes"][3]["direct_sim"]["link_margin_db"] > base_off_res["nodes"][3]["direct_sim"]["link_margin_db"]
    assert custom_res["nodes"][3]["direct_sim"]["fresnel"]["min_fresnel_pct"] > base_off_res["nodes"][3]["direct_sim"]["fresnel"]["min_fresnel_pct"]

    # BBox kapsam ve Atlama Karar Özeti + Teorik Röle sütunları kontrolü
    bbox_check = compute_study_area_bbox(kendi["gateway"], kendi["nodes"])
    assert bbox_check["node_count"] == 4 and "Ev + 4 tarla" in bbox_check["scope_summary"]
    spring_cmp = evaluate_network(kendi["gateway"], kendi["nodes"], dict(paper_params, crop_height_m=0.0, clutter_pct=20))
    summer_hop_res = evaluate_network(kendi["gateway"], kendi["nodes"], dict(paper_params, target_margin_db=15.0))
    hop_sums = build_hop_decision_summaries(spring_cmp, summer_result=summer_hop_res)
    assert len(hop_sums) == 4 and any("çoklu atlama" in s["text"] for s in hop_sums)
    sum_tables = build_summary_tables(paper_res, adv["bom_df"])
    hop_df = sum_tables["tablo2_tek_vs_coklu_atlama.csv"]
    assert "Teorik En İyi Röle Rotası" in hop_df.columns and "Anten Boyu (m)" in hop_df.columns

    test_phase1_and_phase2_upgrades(kendi, paper_params, paper_res)
    test_ui_callbacks()
    test_makale_v10_regression()
    test_per_link_corridor_clutter()
    print("TUM DOGRULAMA TESTLERI BASARIYLA GECTI!")


def test_phase1_and_phase2_upgrades(
    kendi: dict,
    paper_params: dict,
    paper_res: dict,
) -> None:
    """Bölüm 1 (Veri Hatları & Önbellek) ve Bölüm 2 (SX1262/Yagi, Şehir, 1M MC, Duty Cycle, Sekme 6) testleri."""
    # 1.1 .geo_cache.json disk önbelleği ve DEM durum doğrulaması
    assert GEO_CACHE_FILE.exists(), ".geo_cache.json oluşturulmalı"
    dem_st = get_last_dem_status()
    assert "level" in dem_st and dem_st["level"] in ("green", "yellow", "red")

    # 1.2 Overpass başarısızlığında sessiz %20'ye düşmeme kontrolü (önbellekte olmayan okyanus koordinatı + 1ms timeout)
    ov_fail = estimate_clutter_overpass({"lat": 12.3456, "lon": -45.6789}, [], timeout=0.001)
    assert ov_fail["ok"] is False and ov_fail["clutter_pct"] is None and ov_fail["node_corridors"] == []

    # 2.1 SX1262 (E22-900T22D) & RFM95W modülleri, Yönlü Yagi antenler ve ETSI EN 300 220 kontrolü
    for mk in ("E22_14DBM", "E22_22DBM", "RFM95W_14DBM", "RFM95W_20DBM"):
        assert mk in MODULE_PROFILES
    assert MODULE_PROFILES["E22_14DBM"]["rx_ma"] < MODULE_PROFILES["E32_14DBM"]["rx_ma"]
    assert MODULE_PROFILES["E22_14DBM"]["sens_offset_db"] < 0.0
    for yagi_g in (6, 9, 12):
        assert yagi_g in GW_ANTENNA_OPTIONS and yagi_g in NODE_ANTENNA_OPTIONS

    e22_res = evaluate_network(
        kendi["gateway"], kendi["nodes"], dict(paper_params, module_key="E22_14DBM", offline_mode=True)
    )
    e32_res = evaluate_network(
        kendi["gateway"], kendi["nodes"], dict(paper_params, module_key="E32_14DBM", offline_mode=True)
    )
    assert e22_res["nodes"][0]["direct_sim"]["link_margin_db"] > e32_res["nodes"][0]["direct_sim"]["link_margin_db"]
    assert e22_res["nodes"][0]["active_energy"]["mah_per_day_rail"] < e32_res["nodes"][0]["active_energy"]["mah_per_day_rail"]

    etsi_ok = check_etsi_compliance("E22_14DBM", 2.0, [2.0])
    etsi_yagi = check_etsi_compliance("E22_14DBM", 9.0, [2.0])
    etsi_high_p = check_etsi_compliance("E22_22DBM", 3.0, [2.0])
    assert etsi_ok["is_compliant"] is True and etsi_ok["severity"] == "green"
    assert etsi_yagi["is_compliant"] is False and etsi_yagi["severity"] == "yellow"
    assert "ETSI EN 300 220 yasal sınırının üzerinde — yalnızca teorik kıyaslama" in etsi_yagi["message"]
    assert etsi_high_p["is_compliant"] is False and etsi_high_p["severity"] == "red"

    # 2.2 Şehir & Yarı-Kentsel Modu, 50 m çatı anten sınırı ve σ (4 / 6 / 8 dB) kontrolü
    assert "SEHIR" in CROP_PROFILES_TR
    urban_pheno = estimate_daily_crop_and_season(41.1591, 27.8041, datetime.date(2026, 7, 20), "SEHIR")
    assert urban_pheno["is_urban"] is True and urban_pheno["crop_height_m"] == 0.0

    street_nodes = [dict(n, h_node_m=2.5) for n in kendi["nodes"][:2]]
    roof_nodes = [dict(n, h_node_m=32.0) for n in kendi["nodes"][:2]]
    urban_street = evaluate_network(
        kendi["gateway"],
        street_nodes,
        dict(paper_params, offline_mode=True, h_gw_m=35.0, building_height_m=18.0, clutter_pct=75, shadowing_sigma_db=8.0),
    )
    urban_roof = evaluate_network(
        kendi["gateway"],
        roof_nodes,
        dict(paper_params, offline_mode=True, h_gw_m=35.0, building_height_m=18.0, clutter_pct=75, shadowing_sigma_db=8.0),
    )
    assert urban_roof["nodes"][0]["h_node_m"] == 32.0
    assert urban_roof["nodes"][0]["direct_sim"]["link_margin_db"] > urban_street["nodes"][0]["direct_sim"]["link_margin_db"]

    # 2.3 1.000.000x float32 Monte Carlo, bağımsız seed (RANDOM_SEED + node_id) ve 60 kutulu histogram
    mc1m_res = evaluate_network(
        kendi["gateway"],
        kendi["nodes"],
        dict(paper_params, offline_mode=True, mc_trials=1_000_000, shadowing_sigma_db=6.0),
    )
    seeds_seen = set()
    for nd_r in mc1m_res["nodes"]:
        dsim_1m = nd_r["direct_sim"]
        assert dsim_1m["mc_trials"] == 1_000_000
        assert dsim_1m["random_seed"] == RANDOM_SEED + nd_r["id"]
        seeds_seen.add(dsim_1m["random_seed"])
        assert len(dsim_1m["hist_counts"]) == 60 and len(dsim_1m["hist_edges"]) == 61
        assert sum(dsim_1m["hist_counts"]) == 1_000_000
    assert len(seeds_seen) == 4

    # 2.4 ETSI %1 Duty Cycle, Alarm Tekrar Gönderimi (1 - (1 - PDR)^k) ve 15 dB Hedef Marj
    dc_bad = calculate_duty_cycle_info(sf=12, packet_interval_min=1.0)
    dc_good = calculate_duty_cycle_info(sf=10, packet_interval_min=60.0)
    assert dc_bad["exceeds_etsi_1pct"] is True and dc_good["exceeds_etsi_1pct"] is False
    assert abs(compute_effective_pdr_pct(80.0, 3) - 99.2) < 0.01
    en_k1 = calculate_daily_energy(10, "E32_14DBM", alarm_attempts=1)
    en_k3 = calculate_daily_energy(10, "E32_14DBM", alarm_attempts=3)
    assert en_k3["mah_per_day_rail"] > en_k1["mah_per_day_rail"] and en_k3["extra_retry_mah_rail"] > 0.0

    res_m15 = evaluate_network(
        kendi["gateway"], kendi["nodes"], dict(paper_params, offline_mode=True, target_margin_db=15.0)
    )
    assert res_m15["nodes"][0]["direct_sim"]["optimal_sf"] >= e32_res["nodes"][0]["direct_sim"]["optimal_sf"]

    # 2.5 6. Saha Doğrulama (Validation) örnek CSV şablonu ve RMSE/MAE hesaplama
    sample_csv = build_sample_validation_csv(paper_res)
    val_out = evaluate_field_validation_csv(sample_csv.encode("utf-8-sig"), paper_res)
    assert val_out["ok"] is True and val_out["count"] == 4
    assert 0.5 < val_out["rmse_rssi_db"] < 3.5 and 0.5 < val_out["mae_rssi_db"] < 3.0
    assert val_out["rmse_snr_db"] is not None and val_out["rmse_pdr_pct"] is not None

    walk_csv = "mesafe_m;olculen_rssi_dbm\n350;-102,5\n900;-113,0\n"
    walk_out = evaluate_field_validation_csv(walk_csv, paper_res)
    assert walk_out["ok"] is True and walk_out["count"] == 2


def test_ui_callbacks() -> None:
    """12. Saha Profili ve Otomatik Tarih/Bugün callback & session_state doğrulaması."""
    import streamlit as st
    import app as lora_app

    today = datetime.date.today()
    test_prof_name = "_SelfTest_UI_Deneme_1"
    delete_profile(test_prof_name)

    try:
        st.session_state.clear()
        lora_app._init_session_state()
        assert st.session_state.active_profile_name == "Kendi Arazim"
        assert st.session_state.w_profile_select == "Kendi Arazim"
        assert st.session_state.new_prof_name_box == ""
        assert st.session_state.w_analysis_date == today
        assert st.session_state.w_season_mode == "Takvim & Uydu Otomatik (Güncel)"
        assert st.session_state.w_use_per_link_clutter is False

        # 1) "📅 Bugün" butonu eski profil tarihini bugüne çekmeli
        st.session_state.w_analysis_date = datetime.date(2026, 7, 20)
        lora_app._on_today_btn_click()
        assert st.session_state.w_analysis_date == today

        # 2) Başka bir profile geç ("Hoca Sunum / Demo Profili" -> 2026-07-25, Yaz modu)
        st.session_state.w_profile_select = "Hoca Sunum / Demo Profili"
        lora_app._on_profile_select_change()
        assert st.session_state.active_profile_name == "Hoca Sunum / Demo Profili"
        assert st.session_state.w_analysis_date == datetime.date(2026, 7, 25)

        # 3) "Takvim & Uydu Otomatik (Güncel)" moduna geçince tarih otomatik bugün olmalı; elle değiştirilince korunmalı
        st.session_state.w_season_mode = "Takvim & Uydu Otomatik (Güncel)"
        lora_app._on_season_mode_change()
        assert st.session_state.w_analysis_date == today
        manual_dt = datetime.date(2026, 5, 18)
        st.session_state.w_analysis_date = manual_dt
        lora_app._on_analysis_date_change()
        assert st.session_state.analysis_date_manual_override is True
        st.session_state.w_crop_code = "BUGDAY"
        lora_app._on_crop_code_change()
        assert st.session_state.w_analysis_date == manual_dt

        # 4) "+ Yeni" ile yeni profil oluştur -> eski 4 tarlayı kopyalamamalı, tertemiz boş saha açmalı
        st.session_state.map_basemap = "OpenStreetMap (Sokak)"
        st.session_state.cov_view_mode = "Tarla/Röle Kapsaması"
        st.session_state.new_prof_name_box = f"  {test_prof_name}  "
        lora_app._on_profile_create_click()
        assert st.session_state.active_profile_name == test_prof_name
        assert st.session_state.w_profile_select == test_prof_name
        assert st.session_state.new_prof_name_box == ""
        assert st.session_state.blank_awaiting_home is True
        assert st.session_state.nodes == []
        created_p = load_profile(test_prof_name)
        assert created_p is not None and len(created_p["nodes"]) == 0
        assert created_p["map_basemap"] == "OpenStreetMap (Sokak)"
        assert created_p["click_mode"] == "Tarla Ekle"
        assert created_p["season_mode"] == "Takvim & Uydu Otomatik (Güncel)"

        # Boş sahaya 1 tarla ekleyip düğüm bazlı h_node/g_node ile Kaydet testi
        st.session_state.nodes = [{
            "id": 1,
            "name": "Tarla 1",
            "lat": 41.2100,
            "lon": 27.5100,
            "is_relay": False,
            "h_node_m": 6.5,
            "g_node_dbi": 5,
        }]
        lora_app._seed_node_widget_keys(st.session_state.nodes)
        st.session_state.hnode_1 = 6.5
        st.session_state.gnode_1 = 5
        st.session_state.w_analysis_date = manual_dt
        st.session_state.analysis_date_manual_override = True
        lora_app._on_profile_save_click()
        saved_nodes_p = load_profile(test_prof_name)
        assert saved_nodes_p is not None
        assert saved_nodes_p["nodes"][0]["h_node_m"] == 6.5 and saved_nodes_p["nodes"][0]["g_node_dbi"] == 5

        # 4b) Mevcut tüm kayıtlı profiller (50 m çatı anten sınırı ve Yagi dahil) hatasız yüklenebilmeli
        for existing_prof in list_profiles():
            lora_app._apply_profile_to_state(existing_prof)
            assert all(0.5 <= float(n["h_node_m"]) <= 50.0 for n in st.session_state.nodes)
        lora_app._apply_profile_to_state(saved_nodes_p)
        assert st.session_state.nodes[0]["h_node_m"] == 6.5

        # 4c) Overpass çöktüğünde sessizce %20'ye düşmeme + 5 noktalı sağlık rozeti + çatı (35 m / 9 dBi Yagi) kontrolü
        st.session_state.w_clutter_pct = 75
        st.session_state.clutter_pct = 75
        st.session_state.overpass_info = {"ok": False, "clutter_pct": None}
        lora_app._sync_auto_phenology_for_date(today)
        assert st.session_state.w_clutter_pct == 75, "Overpass başarısızken yoğunluk %20'ye sıfırlanmamalı!"

        badge_html, badge_items, badge_issue = lora_app._build_data_health_badge_html(
            get_last_dem_status(),
            st.session_state.overpass_info,
            None,
            {"ok": True, "is_cached": False, "temp_c": 18.0, "rh_pct": 55.0},
            {"ok": True, "is_live": True, "rate": 51.2, "updated_at": "test"},
            False,
        )
        assert len(badge_items) == 5 and badge_issue is True and "health-dot" in badge_html

        st.session_state.hnode_1 = 35.0
        st.session_state.gnode_1 = 9
        lora_app._sync_nodes_from_widgets()
        assert st.session_state.nodes[0]["h_node_m"] == 35.0 and st.session_state.nodes[0]["g_node_dbi"] == 9

        # 5) "Kaydet", "pending_profile_action" ve "Sil" hatasız çalışmalı
        st.session_state.w_h_gw_m = 8.5
        lora_app._on_profile_save_click()
        saved_p = load_profile(test_prof_name)
        assert saved_p is not None and saved_p["h_gw_m"] == 8.5

        st.session_state.pending_profile_action = {"type": "delete"}
        lora_app._process_pending_profile_action()
        assert st.session_state.pending_profile_action is None
        assert load_profile(test_prof_name) is None
        assert st.session_state.active_profile_name == "Kendi Arazim"
        assert st.session_state.w_profile_select == "Kendi Arazim"
    finally:
        delete_profile(test_prof_name)


def test_makale_v10_regression() -> None:
    """13. Makale v10 Son Regresyon Doğrulaması (Referans 4 Tarla, 1.000 MC, +14 dBm, σ=4 dB, Yaz 1.9m/%50)."""
    gw, nodes = build_reference_scenario(41.2150, 27.5150)
    params_v10 = {
        "module_key": "E32_14DBM",
        "h_gw_m": 7.0,
        "g_gw_dbi": 3,
        "h_node_m": 2.5,
        "g_node_dbi": 2,
        "clutter_pct": 50,
        "crop_height_m": 1.9,
        "building_height_m": 0.0,
        "offline_mode": False,
        "manual_delta_h": 0.0,
        "failover_mode": False,
        "weather_extra_loss_db": 0.0,
        "mc_trials": 1000,
        "shadowing_sigma_db": 4.0,
        "target_margin_db": 10.0,
        "packet_interval_min": 60.0,
        "alarm_attempts": 1,
    }
    res = evaluate_network(gw, nodes, params_v10)
    t1, t2, t3, t4 = res["nodes"]

    # Mesafeler: 725 m, 950 m, 700 m, 1700 m
    expected_dists = [725.0, 950.0, 700.0, 1700.0]
    for r, exp_d in zip(res["nodes"], expected_dists):
        assert abs(r["dist_m"] - exp_d) < 1.0, f"{r['name']} mesafe hatası: {r['dist_m']} != {exp_d}"

    if res["api_online"]:
        # Link Marjı ve Çoklu Atlama SF / ToA / PDR tutarlılığı
        assert abs(t1["direct_sim"]["link_margin_db"] - 10.58) < 0.05
        assert abs(t2["direct_sim"]["link_margin_db"] - 11.16) < 0.05
        assert abs(t3["direct_sim"]["link_margin_db"] - 11.63) < 0.05
        assert abs(t4["direct_sim"]["link_margin_db"] - 12.43) < 0.05
        assert t4["route"]["relay_id"] is None
        assert t4["direct_sim"]["optimal_sf"] == 11
        assert abs(t4["route"]["active_margin_db"] - 12.43) < 0.05
        assert abs(t4["route"]["active_toa_ms"] - 659.46) < 0.05
        assert t4["route"]["active_pdr_pct"] >= 97.0

        # Yüksek hedef marj (15 dB) altında T4 için T3 röle tetiklenmesi korunmalı
        res_relay = evaluate_network(gw, nodes, dict(params_v10, target_margin_db=15.0))
        t4_relay = res_relay["nodes"][3]
        assert t4_relay["route"]["relay_id"] == 3
        assert t4_relay["route"]["hop1_sim"]["optimal_sf"] == 11 and t4_relay["route"]["hop2_sim"]["optimal_sf"] == 10
        assert abs(t4_relay["route"]["active_toa_ms"] - 989.19) < 0.05
        assert t4_relay["route"]["active_pdr_pct"] > t4_relay["direct_sim"]["pdr_pct"]

    # Tablo 3 (ToA & Enerji SF7-SF12) ve Tablo 4 (Önerilen BOM Maliyeti) doğrulaması
    adv = generate_recommendations_and_bom(res)
    tables = build_summary_tables(res, adv["bom_df"])
    tablo3 = tables["tablo3_toa_ve_enerji_sf7_sf12.csv"]
    tablo4 = tables["tablo4_onerilen_bom_maliyet.csv"]
    assert len(tablo3) == 6, "Tablo 3 SF7-SF12 (6 satır) içermeli."
    assert not tablo4.empty and "Baz USD ($)" in tablo4.columns and "Toplam Tutar (TL)" in tablo4.columns
    print("  Makale v10 Regresyon Doğrulaması: BASARILI (725/950/700/1700 m, SF11+SF10, 989.19 ms, Tablo 3 & 4 uyumlu)")


def test_per_link_corridor_clutter() -> None:
    """14. Düğüm Bazlı Hat Koridoru OSM Yoğunluğu (use_per_link_clutter & _score_clutter_metrics) birim testi."""
    m_low = _score_clutter_metrics(0, 0, 0, 0, 0, 3, 0.20)
    m_high = _score_clutter_metrics(180, 4, 2, 5, 0, 0, 0.20)
    assert m_low["clutter_pct_step10"] == 10 and abs(m_low["clutter_loss_db"] - 1.8) < 1e-6
    assert m_high["clutter_pct_step10"] >= 60 and abs(m_high["clutter_loss_db"] - 3.6) < 1e-6

    gw, nodes = build_reference_scenario(41.2150, 27.5150)
    base_p = {
        "module_key": "E32_14DBM",
        "h_gw_m": 7.0,
        "g_gw_dbi": 3,
        "h_node_m": 2.5,
        "g_node_dbi": 2,
        "clutter_pct": 30.0,
        "crop_height_m": 1.0,
        "offline_mode": True,
        "manual_delta_h": 0.0,
        "failover_mode": False,
    }
    cmap = {1: 60.0, 4: 10.0}

    res_legacy = evaluate_network(gw, nodes, base_p)
    res_off = evaluate_network(gw, nodes, dict(base_p, use_per_link_clutter=False, node_clutter_map=cmap))
    for r_leg, r_off in zip(res_legacy["nodes"], res_off["nodes"]):
        assert r_off["effective_clutter_pct"] == 30.0
        assert r_leg["direct_sim"]["path_loss_db"] == r_off["direct_sim"]["path_loss_db"]
        assert r_leg["direct_sim"]["rssi_mean_dbm"] == r_off["direct_sim"]["rssi_mean_dbm"]
        assert r_leg["route"]["active_margin_db"] == r_off["route"]["active_margin_db"]

    res_on = evaluate_network(gw, nodes, dict(base_p, use_per_link_clutter=True, node_clutter_map=cmap))
    t1_leg, t2_leg, _, t4_leg = res_legacy["nodes"]
    t1_on, t2_on, _, t4_on = res_on["nodes"]

    assert t1_on["effective_clutter_pct"] == 60.0
    assert t2_on["effective_clutter_pct"] == 30.0
    assert t4_on["effective_clutter_pct"] == 10.0
    assert t1_on["direct_sim"]["path_loss_db"] > t1_leg["direct_sim"]["path_loss_db"]
    assert t4_on["direct_sim"]["path_loss_db"] < t4_leg["direct_sim"]["path_loss_db"]
    assert t2_on["direct_sim"]["path_loss_db"] == t2_leg["direct_sim"]["path_loss_db"]
    print("  Düğüm Bazlı Hat Koridoru Yoğunluğu Testi: BASARILI (T1=%60 yüksek kayıp, T4=%10 düşük kayıp, False=legacy)")


if __name__ == "__main__":
    run_all_tests()
