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
├── test_platform.py        # Otomatik RF, veri hattı, UI ve Makale v10 regresyon testleri
├── profiles/               # Hazır ve kullanıcı tanımlı saha profilleri (*.json)
├── requirements.txt        # Python bağımlılıkları
└── LICENSE                 # MIT Lisansı
```

## Lisans

Bu proje MIT Lisansı ile paylaşılmıştır (bkz. `LICENSE`).
