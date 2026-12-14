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
    build_random_scenario,
    build_reference_scenario,
    calculate_azimuth_deg,
    compute_study_area_bbox,
    estimate_clutter_overpass,
    estimate_daily_crop_and_season,
    fetch_recent_sentinel2_imagery_and_ndvi,
    fetch_usd_try_rate,
    get_link_elevation_profile,
    haversine_distance_m,
    parse_parcel_file,
)
from rf_engine import (
    analyze_fresnel_profile,
    build_hop_decision_summaries,
    calculate_toa_ms,
    clutter_to_rf_params,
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
    assert abs(n100 - 3.4) < 1e-6 and abs(l100 - 18.0) < 1e-6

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
    assert "clutter_pct" in ov_res and "waterway" in ov_res["counts"]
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
        assert abs(p_t1["direct_sim"]["link_margin_db"] - 11.18) < 0.05
        assert abs(p_t2["direct_sim"]["link_margin_db"] - 11.26) < 0.05
        assert abs(p_t3["direct_sim"]["link_margin_db"] - 12.23) < 0.05
        assert abs(p_t4["direct_sim"]["link_margin_db"] - 7.03) < 0.05
        assert abs(p_t4["route"]["active_margin_db"] - 11.49) < 0.05
        assert p_t4["route"]["relay_id"] == 3
        assert abs(p_t3["active_energy"]["mah_per_day_rail"] - 7.69) < 0.05
        print("  Makale 4-Tarla Doğrulaması: BİREBİR KORUNDU (T4: 7.03 -> 11.49 dB, PDR %99.6)")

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
    hop_sums = build_hop_decision_summaries(spring_cmp, summer_result=paper_res)
    assert len(hop_sums) == 4 and any("çoklu atlama" in s["text"] for s in hop_sums)
    sum_tables = build_summary_tables(paper_res, adv["bom_df"])
    hop_df = sum_tables["tablo2_tek_vs_coklu_atlama.csv"]
    assert "Teorik En İyi Röle Rotası" in hop_df.columns and "Anten Boyu (m)" in hop_df.columns

    test_ui_callbacks()
    print("TUM DOGRULAMA TESTLERI BASARIYLA GECTI!")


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

        # 4) "+ Yeni" ile yeni profil oluştur -> düğüm bazlı h_node, harita altlığı/modu dahil tüm ayarlar kaydedilmeli
        st.session_state.hnode_1 = 6.5
        st.session_state.gnode_1 = 5
        st.session_state.map_basemap = "OpenStreetMap (Sokak)"
        st.session_state.click_mode = "Tarla Ekle"
        st.session_state.cov_view_mode = "Tarla/Röle Kapsaması"
        st.session_state.new_prof_name_box = f"  {test_prof_name}  "
        lora_app._on_profile_create_click()
        assert st.session_state.active_profile_name == test_prof_name
        assert st.session_state.w_profile_select == test_prof_name
        assert st.session_state.new_prof_name_box == ""
        created_p = load_profile(test_prof_name)
        assert created_p is not None
        assert created_p["nodes"][0]["h_node_m"] == 6.5 and created_p["nodes"][0]["g_node_dbi"] == 5
        assert created_p["map_basemap"] == "OpenStreetMap (Sokak)"
        assert created_p["click_mode"] == "Tarla Ekle"
        assert created_p["cov_view_mode"] == "Tarla/Röle Kapsaması"
        assert st.session_state.w_analysis_date == manual_dt

        # 4b) Mevcut tüm kayıtlı profiller (eski şemalı profiller dahil) hatasız yüklenebilmeli
        for existing_prof in list_profiles():
            lora_app._apply_profile_to_state(existing_prof)
            assert all(0.5 <= float(n["h_node_m"]) <= 15.0 for n in st.session_state.nodes)
        lora_app._apply_profile_to_state(created_p)
        assert st.session_state.nodes[0]["h_node_m"] == 6.5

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


if __name__ == "__main__":
    run_all_tests()
