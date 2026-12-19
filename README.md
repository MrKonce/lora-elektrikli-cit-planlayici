# LoRa Tabanlı Kırsal & Şehir İçi 868 MHz RF Saha Planlayıcı

> **Canlı Uygulama (Streamlit Community Cloud):** [Uygulamayı Tarayıcıda Aç](https://lora-elektrikli-cit-planlayici-nbkm7zd385qbeeeaoeady2.streamlit.app)

**Yazarlar:** Emre Konçe ve Alperen Hoçur — Tekirdağ Namık Kemal Üniversitesi, Çorlu Mühendislik Fakültesi EEMS413

## Öne Çıkan Özellikler

- **3 Katmanlı Yedekli Açık Kaynak Veri Hattı:**
  - **DEM Rakım:** Open-Meteo → OpenTopoData → Open-Elevation (yerel `.geo_cache.json` önbellekli).
  - **Arazi & Bina Dokusu (Overpass):** 3 sunuculu yedekli OpenStreetMap Overpass analizi (kırsal parsel, orman/ağaç, su kanalı, şehir içi bina yoğunluğu ve ortalama bina yüksekliği).
  - **Sentinel-2 Uydu & NDVI:** Earth Search STAC üzerinden 60 günlük pencerede en güncel bulutsuz Sentinel-2 görüntüsü ve canlı NDVI bitki örtüsü analizi.
  - **5 Noktalı Canlı Veri Sağlığı Rozeti:** DEM, Overpass, Sentinel-2, Canlı Hava (Open-Meteo + ITU-R P.453) ve Canlı USD/TRY kur durumunu anlık gösterir.
- **Kırsal & Şehir İçi RF Modelleme:**
  - ITU-R P.526 Knife-Edge kırınım, 1. Fresnel bölgesi (%60 / %100 açıklık), mevsimsel ürün boyu, şehir içi ortalama bina yüksekliği ve **0.5–50.0 m** çatı/direk anten yüksekliği desteği.
- **Genişletilmiş Donanım & ETSI Uyumluluk Denetimi:**
  - **Modüller:** EBYTE E32-900T20D (+14/+20 dBm), E32-900T30D (+30 dBm), EBYTE E22-900T22D (SX1262, +14/+22 dBm), HopeRF RFM95W (SX1276, +14/+20 dBm).
  - **Antenler:** 2–8 dBi Omni ve 6 / 9 / 12 dBi yönlü Yagi anten seçenekleri, otomatik ETSI EN 300 220 EIRP/ERP ve %1 Duty Cycle kontrolü, güncel USD/TL BOM maliyet tablosu.
- **1.000–1.000.000 Monte Carlo & P2P (2 Nokta / 2 Röle) Modu:**
  - Log-normal gölgeleme (`σ = 2 / 4 / 6 / 8 dB`) ile 1M denemeye kadar PDR simülasyonu ve canlı RSSI/Marj histogramı.
  - **P2P Modu:** Ev tanımlamadan doğrudan iki nokta (Nokta A ↔ Nokta B) arası RF, Fresnel, kırınım ve Monte Carlo analizi.
- **6. Saha Doğrulama (Validation) Sekmesi:**
  - Gerçek saha RSSI/SNR/PDR ölçümlerini CSV ile yükleyip simülasyonla kıyaslama (RMSE, MAE, Bias metrikleri).
- **Kalibre Edilmiş RF Motoru (d2a2ada / f42e88b):** 3.6 dB clutter sabit kayıp tavanı, 1.5 dB kablo/konnektör kaybı, canlı Sentinel-2 NDVI → ıslak bitki örtüsü kaybı bağlantısı, iyileştirilmiş 1. Fresnel kırınım geçişi ve düz açık araziler için opsiyonel Two-Ray yer yansıması.
- **Düğüm Bazlı Hat Koridoru OSM Yoğunluğu (f42e88b):** Ekstra Overpass API çağrısı yapmadan her Ev–Tarla hattının kendi 60 m koridorundaki bina/ağaç yoğunluğunu ayrı hesaplar (`node_corridors`) ve özet tabloda `Koridor %` sütunuyla gösterir.

## Açık Saha Doğrulama Özeti (5 Bağımsız Veri Seti)

4/4 zaman eşleştirmeli doğrulama özeti (commit `f42e88b`):

| Veri Seti | Frekans / Ortam | Nokta | n (Ölç. vs Sim.) | n Uyumu | RMSE (dB) | Bias (dB) | Doğruluk | Bağlantı Kararı |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Antwerp 2019 | 868 MHz, Şehir | 10 | 3.32 vs 3.31 | %99.7 | 7.70 | -5.23 | %94.5 | 10/10 (%100) |
| Bushehr 2022 | 868 MHz, Liman | 15 | 2.50 vs 2.94 | %82.4 | 18.78 | -17.71 | %77.8 | 15/15 (%100) |
| Castelldefels 2025 | 868 MHz, Kampüs | 11 | 3.04 vs 3.31 | %91.1 | 14.47 | -12.73 | %87.9 | 11/11 (%100) |
| Fatec Pompeia 2026 | 915 MHz*, Tarım | 33 | 2.94 vs 2.68 | %91.8 | 10.59 | -3.91 | %88.7 | 33/33 (%100) |
| IoT4Cows 2021 | 904.7 MHz*, İnek Tasması Sınır Testi | 15 | — | — | — | — | — | Hayvan gövdesi soğurması (10–18 dB) nedeniyle sabit direk kapsam sınırı doğrulaması |

4 sabit düğümlü testte ortalama %91.3 n uyumu, %87.2 RSSI doğruluğu ve 69/69 (%100) bağlantı kararı (*868→915 MHz analitik FSPL farkı +0.46 dB).

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
streamlit run app.py --server.port 8502
```

## Test ve Doğrulama

```bash
python test_platform.py
```

## Depo Yapısı

```text
lora_cit_planlayici/
├── app.py                  # 6 sekmeli Streamlit arayüzü, profil & harita yönetimi
├── rf_engine.py            # 868 MHz RF, Fresnel, Monte Carlo, ETSI, BOM & Doğrulama motoru
├── geo_services.py         # 3 katmanlı DEM, Overpass, Sentinel-2 NDVI, Hava & FX servisleri
├── coverage_map.py         # Radyal 868 MHz kapsama haritası üreticisi
├── export_ieee.py          # 300 DPI IEEE grafik ve CSV tablo dışa aktarıcısı
├── profile_manager.py      # JSON tabanlı saha profili yöneticisi
├── test_platform.py        # Otomatik RF, veri hattı, UI, d2a2ada kalibrasyon ve hat koridoru regresyon testleri
├── profiles/               # Hazır ve kullanıcı tanımlı saha profilleri (*.json)
├── requirements.txt        # Python bağımlılıkları
└── LICENSE                 # MIT Lisansı
```

## Faz 2 Yol Haritası

- Çoklu bant seçici (868/915/433 MHz)
- Kıyı/su yüzeyi yayılım modu
- BAP saha ölçümü ve yerel kalibrasyon
- Ek özel kayıp (dB) ve hazır senaryo ön ayarları (araç içi, bina içi, hayvan tasması)

## Lisans

Bu proje MIT Lisansı ile paylaşılmıştır (bkz. `LICENSE`).
