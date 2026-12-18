# Kırsal Tarım Arazilerinde Elektrikli Çit İzleme İçin LoRa Tabanlı Kablosuz Sensör Ağı – RF Saha Planlayıcı

**Geliştiriciler:** Emre Konçe ve Alperen Hoçur  
**Kurum / Ders:** Tekirdağ Namık Kemal Üniversitesi, Çorlu Mühendislik Fakültesi – EEMS413

Bu depo, kırsal tarım arazilerinde elektrikli çit izleme senaryosu için **868 MHz LoRa kablosuz bağlantı planlaması ve RF simülasyonu** yapan bir Streamlit uygulamasını içerir. Kullanıcı; ana ağ geçidi konumunu, tarla düğümlerini, anten ve radyo profillerini tanımlayabilir, arazi ve bitki örtüsü etkilerini modele dahil edebilir ve bağlantı performansını harita ile mühendislik grafikleri üzerinden inceleyebilir.

> **Kapsam:** Depodaki uygulama bir saha planlama ve simülasyon aracıdır. Gerçek LoRa modüllerine bağlanan bir firmware, sensör haberleşme sürücüsü veya elektrikli çit donanımını çalıştıran bir kontrol yazılımı değildir. RF sonuçları model tahminleridir; sahada yapılmış ölçüm veya garanti edilmiş kapsama sonucu olarak değerlendirilmemelidir. Proje, elektrikli çit donanımının fiziksel kurulumu, kablolaması veya elektriksel güvenlik tasarımına yönelik talimat sağlamaz.

## İçindekiler

- [Özellikler](#özellikler)
- [Teknik yapı](#teknik-yapı)
- [Gereksinimler](#gereksinimler)
- [Kurulum](#kurulum)
- [Uygulamayı çalıştırma](#uygulamayı-çalıştırma)
- [Kullanım akışı](#kullanım-akışı)
- [Dış servisler ve internet bağlantısı](#dış-servisler-ve-internet-bağlantısı)
- [Çıktılar](#çıktılar)
- [Testler](#testler)
- [Depo yapısı](#depo-yapısı)
- [Bilinen sınırlamalar ve notlar](#bilinen-sınırlamalar-ve-notlar)

## Özellikler

### Saha ve senaryo oluşturma

- Nominatim / OpenStreetMap üzerinden köy, ilçe veya şehir arama.
- Boş saha, referans saha ve rastgele tarla senaryosu oluşturma.
- Rastgele senaryoda 1–10 arası tarla düğümü seçebilme.
- Haritaya tıklayarak tarla düğümü ekleme.
- Ana ev / ağ geçidi ve tarla düğümü işaretçilerini harita üzerinde sürükleyerek konumlandırma.
- Düğümleri röle olarak işaretleme, adlandırma ve kaldırma.
- Saha profillerini JSON dosyaları olarak oluşturma, seçme, kaydetme ve silme.
- Tam saha senaryosunu JSON olarak dışa aktarma ve daha sonra yeniden içe aktarma.
- TKGM parsel verisi olarak kullanılan KML veya GeoJSON dosyalarını haritaya ekleme.

İlk çalıştırmada `profiles/` klasörü ve bulunmuyorsa iki varsayılan profil otomatik oluşturulur: **Kendi Arazim** ve **Hoca Sunum / Demo Profili**.

### RF bağlantı ve kapsama analizi

RF hesaplama motoru 868 MHz çalışma frekansı için yapılandırılmıştır. Kodda aşağıdaki analizler yer alır:

- RF bağlantı bütçesi ve alınan sinyal seviyesi (RSSI) hesaplamaları.
- Birinci Fresnel bölgesi ve arazi profili analizi.
- ITU-R P.526 kırınım yaklaşımı.
- Bitki örtüsü zayıflaması için ITU-R P.833 / Weissberger temelli modelleme.
- Gölgeleme etkisini incelemek için sabit tohumlu, 1.000 denemeli Monte Carlo analizi.
- LoRa yayılım faktörü (SF) seviyelerine göre bağlantı değerlendirmesi.
- Tek atlama ve çoklu atlama (multi-hop) rota karşılaştırması.
- Röle arızası / alternatif rota (failover) senaryosu.
- Arazi ve bağlantı sonuçlarına dayalı kapsama haritası.

Kapsama haritasında ev, tarla veya birleşik kapsama görünümü seçilebilir. Harita altlığı olarak Esri uydu ve OpenStreetMap sokak görünümü seçenekleri bulunur.

### Arazi, bitki örtüsü ve hava etkileri

- Open-Meteo rakım verileri kullanılarak bağlantı hattı boyunca yükseklik profilinin oluşturulması.
- OpenStreetMap Overpass verileriyle çevredeki yapı ve arazi unsurlarının yoğunluğunun kestirilmesi.
- Sentinel-2 L2A uydu görüntüsü ve NDVI verisi üzerinden bitki örtüsünün incelenmesi.
- Analiz tarihi ve bölgesel ürün profiline göre ürün gelişimi / mevsim etkisinin hesaba katılması.
- İlkbahar / boş tarla, yaz dönemi ve özel manuel ürün boyu senaryolarının karşılaştırılması.
- Canlı hava verilerinin RF modeline etkisini kullanabilme.
- Çevrimdışı / manuel kot farkı modu.

### Enerji, süre ve donanım maliyet analizi

- Semtech SX1276 için Time-on-Air (ToA) hesaplaması.
- LoRa yayılım faktörlerine göre günlük enerji tüketimi karşılaştırması.
- Modül profiline ve saha sonuçlarına göre mühendislik önerileri.
- Dört alternatifli (A/B/C/D) öneri karşılaştırması.
- Düzenlenebilir malzeme listesi (BOM) ve tahmini maliyet tablosu.
- USD/TRY kurunu çevrimiçi güncelleme veya kayıtlı / varsayılan kurla devam etme.

BOM tablosundaki varsayılan birim fiyatlar `rf_engine.py` içinde tanımlıdır. **Canlı kur düğmesi ürün fiyatlarını tedarikçilerden tek tek sorgulamaz; USD/TRY kurunu günceller ve maliyet hesabında kullanır.** Tablodaki tutarlar bu nedenle teklif veya kesin satın alma maliyeti değildir.

## Teknik yapı

Uygulama Python ve Streamlit ile geliştirilmiştir. Başlıca bileşenler:

| Dosya | Görevi |
|---|---|
| `app.py` | Streamlit arayüzü, kullanıcı girdileri, harita ve analiz sekmeleri |
| `rf_engine.py` | LoRa RF bağlantı, Fresnel, Monte Carlo, multi-hop, failover, ToA, enerji ve BOM hesaplamaları |
| `coverage_map.py` | Radyal kapsama hesabı ve haritada kullanılacak kapsama katmanlarının hazırlanması |
| `geo_services.py` | Konum, rakım, hava, arazi, uydu/NDVI, parsel ve döviz servisi işlemleri |
| `profile_manager.py` | `profiles/*.json` saha profillerinin oluşturulması ve yönetimi |
| `export_ieee.py` | IEEE tek sütunlu makale kullanımına yönelik 300 DPI grafik ve CSV üretimi |
| `test_platform.py` | Hesaplama, profil, çevrimiçi servis ve dışa aktarma kontrolleri |
| `requirements.txt` | Python bağımlılıkları |
| `LoRa_Baslat.bat` | Geliştiricinin yerel Windows ortamı için hazırlanmış başlatma betiği |

## Gereksinimler

- Python kurulumu.
- Depoyu indirmek için Git veya GitHub üzerinden ZIP indirme yöntemi.
- Python paketlerini yüklemek için `pip`.
- Uygulamayı tarayıcıda görüntülemek için güncel bir web tarayıcısı.
- Konum, rakım, hava, uydu, arazi ve döviz verilerinin çevrimiçi alınması için internet bağlantısı.

Depoda Python sürümünü sabitleyen bir dosya veya `requirements.txt` içinde paket sürüm sabitlemeleri bulunmuyor. Windows başlatma betiği Python 3.12 kurulum yolunu kullandığından **Python 3.12 kullanılması uygun bir başlangıç tercihidir**.

### `requirements.txt` paketleri

Depoda listelenen doğrudan bağımlılıklar:

- `streamlit`
- `folium`
- `streamlit-folium`
- `branca`
- `numpy`
- `matplotlib`
- `plotly`
- `pandas`
- `pillow`
- `requests`
- `shapely`

## Kurulum

### 1. Depoyu bilgisayara alın

Git kullanarak:

```bash
git clone https://github.com/MrKonce/lora-elektrikli-cit-planlayici.git
cd lora-elektrikli-cit-planlayici
```

Git kullanmıyorsanız GitHub deposundaki **Code → Download ZIP** seçeneğiyle arşivi indirip çıkartın; ardından terminali proje klasöründe açın.

### 2. Sanal ortam oluşturun

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Komut İstemi / CMD):**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Paketleri yükleyin

Sanal ortam etkin durumdayken proje kök dizininde çalıştırın:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Uygulamayı çalıştırma

Proje ana klasöründeyken:

```bash
python -m streamlit run app.py --server.port 8502
```

Başarılı başlatmanın ardından tarayıcıdan şu adresi açın:

```text
http://localhost:8502
```

`8502` portu kullanımda ise komuttaki port numarasını boş olan başka bir portla değiştirebilirsiniz. Örneğin:

```bash
python -m streamlit run app.py --server.port 8503
```

Uygulamayı durdurmak için Streamlit'in çalıştığı terminal penceresinde `Ctrl+C` kullanın.

### Windows başlatma betiği hakkında

Depoda bulunan `LoRa_Baslat.bat`, genel kullanıma hazır taşınabilir bir başlatıcı değildir. Dosyanın içinde geliştiricinin bilgisayarına ait sabit proje klasörü ve Python 3.12 çalıştırılabilir dosya yolu bulunur. Ayrıca başlatmadan önce `8502` portunu dinleyen işlemi PID üzerinden zorla kapatır. Bu nedenle betiği kullanmadan önce içindeki yolların kendi bilgisayarınıza uygun olduğundan emin olun; aksi durumda yukarıdaki Streamlit komutunu kullanın.

## Kullanım akışı

1. Uygulamayı başlatın ve sol menüdeki **Saha Profili** bölümünden bir profil seçin. İlk açılışta varsayılan profiller oluşturulur.
2. Üst bölümde köy, ilçe veya şehir araması yaparak haritayı istediğiniz bölgeye taşıyın. Alternatif olarak rastgele veya referans senaryo oluşturun.
3. Boş saha ile başlıyorsanız haritaya tıklayarak tarla düğümleri ekleyin. Ana ev / ağ geçidi ve tarla işaretçileri harita üzerinde sürüklenebilir.
4. Sol menüde LoRa modül profilini, ağ geçidi ve tarla antenlerinin yükseklik / kazanç değerlerini, bitki/ağaç/bina yoğunluğunu ve ürün boyunu ayarlayın. Düğümler için ayrı anten değerleri de tanımlanabilir.
5. Gerekli olduğunda KML veya GeoJSON parsel dosyası yükleyin. Dosya haritada görüntülenir.
6. Analiz tarihini ve bölgesel ürün profilini seçin. Çevrimiçi uydu/NDVI ve Overpass verilerini almak için ilgili veri çekme düğmesini kullanın.
7. Beş ana sekmeden sonuçları inceleyin:
   - **Kapsama Haritası:** Harita katmanları, düğüm konumları ve kapsama görünümü.
   - **Fresnel Profili:** Seçilen düğüm ile ağ geçidi arasındaki arazi kesiti ve birinci Fresnel bölgesi.
   - **Atlama Analizi:** Tek atlama, çoklu atlama ve röle senaryolarının karşılaştırması.
   - **Enerji & ToA:** Yayılım faktörüne göre paket yayın süresi ve enerji tüketimi.
   - **Donanım & Maliyet:** Öneriler, düzenlenebilir BOM ve tahmini maliyet.
8. Çalışmayı sol menüden profil olarak kaydedin veya JSON senaryosu halinde dışa aktarın. Makale çıktısı gerekiyorsa 300 DPI grafik ve CSV dışa aktarma işlemini başlatın.

## Dış servisler ve internet bağlantısı

Kod, aşağıdaki servislerden veri alır:

| Servis | Uygulamadaki kullanım |
|---|---|
| OpenStreetMap Nominatim | Köy / ilçe / şehir adından koordinat arama |
| OpenStreetMap Overpass API | Çevredeki arazi ve yapı unsurlarını sorgulama |
| Open-Meteo | Rakım profili ve hava verileri |
| Microsoft Planetary Computer STAC ve TiTiler | Sentinel-2 L2A görüntüsü ve NDVI verisi |
| open.er-api.com | USD/TRY döviz kuru |
| Esri / OpenStreetMap harita katmanları | Harita altlığı |

Bu servisler proje kodunun dışındadır. Servis kesintisi, bağlantı sorunu, istek sınırı veya veri bulunamaması bazı harita ve çevresel veri özelliklerinin sonuç vermemesine neden olabilir. Uygulamada rakım için çevrimdışı / manuel kot farkı seçeneği ve bazı servisler için varsayılan ya da önbelleğe alınmış değerler bulunur; bu durum tüm çevrimiçi özelliklerin çevrimdışı çalıştığı anlamına gelmez.

## Çıktılar

### Saha profili ve senaryo

- Profiller `profiles/` klasöründe JSON dosyaları olarak saklanır.
- Senaryo dışa aktarma dosyasının adı `lora_cit_senaryo.json` olarak belirlenmiştir.
- Dışa aktarılan JSON, uygulamadaki senaryo yükleme alanından tekrar içe alınabilir.

### Makale grafikleri ve tabloları

Arayüzdeki **Makale İçin Tüm 300 DPI Grafikleri ve CSV Tabloları Dışa Aktar** işlemi varsayılan olarak `cikti_makale/` klasörüne grafik ve tabloları üretir. Arayüz ayrıca tüm dosyaları `lora_cit_makale_300dpi.zip` adıyla indirme olanağı sunar.

Kaynak kodundaki dışa aktarma ve test kontrollerinde bulunan PNG dosyaları:

```text
fig0_uydu_topoloji.png
fig1_rssi_mesafe.png
fig2a_link_marji.png
fig2b_monte_carlo_pdr.png
fig3a_toa.png
fig3b_gunluk_enerji.png
fig4a_fresnel_t1_t2.png
fig4b_fresnel_t3_t4.png
fig5_kapsama_haritasi.png
```

CSV tabloları:

```text
tablo1_dugum_rf_ozet.csv
tablo2_tek_vs_coklu_atlama.csv
tablo3_toa_ve_enerji_sf7_sf12.csv
tablo4_onerilen_bom_maliyet.csv
```

Düzenlenen BOM tablosu ayrıca arayüzden `lora_cit_bom_listesi.csv` adıyla indirilebilir.

## Testler

Bağımlılıklar kurulduktan sonra proje ana klasöründe şu komutu çalıştırın:

```bash
python test_platform.py
```

Bu dosya; senaryo ve mesafe hesapları, mevsim / ürün fenolojisi, Monte Carlo tekrarlanabilirliği, yoğunluk sınırları, multi-hop ve failover, çevrimdışı yedek davranışı, KML / GeoJSON ayrıştırma, profil yönetimi ve 300 DPI PNG / CSV üretimi gibi kontroller içerir.

**Not:** Test dosyası ayrıca Overpass, Sentinel-2 ve canlı döviz kuru gibi çevrimiçi servisleri çağırır. Bu nedenle internet erişimi veya ilgili servislerden yanıt alınamaması bazı testlerin başarısız olmasına yol açabilir. Testlerin tamamının başarılı olması, fiziksel sahada RF performansının doğrulandığı anlamına gelmez.

## Depo yapısı

```text
lora-elektrikli-cit-planlayici/
├── .streamlit/             # Streamlit yapılandırma klasörü
├── cikti_makale/           # Makale grafikleri ve CSV çıktıları
├── makale_final_cikti/     # Depoda bulunan ek çıktı klasörü
├── profiles/               # Saha profili JSON dosyaları
├── .fx_cache.json          # Son kayıtlı USD/TRY kuru önbelleği
├── .gitignore
├── AGENTS.md               # Depoya özel geliştirme notu
├── app.py                 # Streamlit uygulaması
├── rf_engine.py           # RF ve enerji hesaplama motoru
├── coverage_map.py        # Kapsama haritası hesaplamaları
├── geo_services.py        # Coğrafi ve çevrimiçi veri servisleri
├── profile_manager.py     # JSON saha profilleri
├── export_ieee.py         # PNG / CSV dışa aktarma
├── test_platform.py       # Doğrulama testleri
├── requirements.txt       # Python bağımlılıkları
└── LoRa_Baslat.bat        # Geliştirici ortamına bağlı Windows betiği
```

## Bilinen sınırlamalar ve notlar

- RF hesapları 868 MHz için tanımlanmış model ve varsayımlara dayanır. Gerçek saha koşulları; arazi, bitki örtüsü, anten yerleşimi, çevresel etkenler ve kullanılan donanım nedeniyle farklı sonuç verebilir.
- Harita, rakım, uydu, arazi yoğunluğu ve hava verileri harici servislerden geldiği için veri kalitesi ve servis erişilebilirliği bu servislerin durumuna bağlıdır.
- BOM varsayılan fiyatları kaynak kodunda tanımlanmıştır. Canlı döviz kuru alınması, ürün fiyatlarının canlı tedarikçi fiyatları olduğu anlamına gelmez.
- `requirements.txt` paket sürümlerini sabitlemez. Farklı tarihlerde kurulan ortamlar farklı paket sürümleri edinebilir.
- `LoRa_Baslat.bat` kişisel Windows dosya yollarına bağlıdır ve `8502` portundaki mevcut dinleyici işlemi zorla kapatır. Genel kullanım için sanal ortam içinden Streamlit komutunu çalıştırmak daha uygundur.
- Depo kökünde bir `LICENSE` dosyası listelenmediğinden bu README herhangi bir açık kaynak lisansı beyan etmez.

---

**GitHub deposu:** https://github.com/MrKonce/lora-elektrikli-cit-planlayici
