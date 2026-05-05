# 🐢 Kaplumbağa Yüz Tanıma — Çoklu Ajan Sistemi

Derin öğrenme **kullanmadan**, klasik bilgisayarla görme yöntemleriyle
(OpenCV **SIFT** + **FLANN** + **Lowe oran testi**) deniz kaplumbağalarını
yüzünden (kafa bölgesinden) tanıyan, **SOLID** ilkelerine uygun olarak
tasarlanmış bir Çoklu Ajan (Multi-Agent) sistemidir.

---

## 🎯 Proje Amacı

- Bir COCO formatlı veri kümesindeki kaplumbağa görüntülerinden **kafa**
  bölgelerini kırpıp, yerel görsel özellikleri (anahtar nokta +
  betimleyici) çıkararak bir **bellek-içi galeri** (database) oluşturmak.
- Sorgu olarak verilen yeni bir kaplumbağa görüntüsünün hangi bireye ait
  olduğunu, betimleyici eşleştirmesi yoluyla **derin öğrenme olmadan**
  tahmin etmek.
- Tüm bu süreci, sorumlulukları net ayrılmış **dört bağımsız ajan**
  arasında orkestre etmek; sistemin esnek (matcher/extractor takılabilir),
  test edilebilir ve sürdürülebilir olmasını sağlamak.

---

## 🏗️ Mimari

Sistem, dört ajan ve bunların bağımlı olduğu soyut arayüzlerden oluşur.
Tasarım **SOLID**'in tüm prensiplerine uyar:

- **SRP — Tek Sorumluluk:** Her ajan tek bir işten sorumludur.
- **OCP — Açık/Kapalı:** Yeni bir özellik çıkarıcı (ORB, AKAZE) veya
  eşleştirici (BFMatcher, GMS) eklemek için mevcut ajan kodu
  değiştirilmez; yalnızca arayüzler uygulanır.
- **LSP — Liskov:** `IFeatureExtractor` ve `IMatcher` uygulamaları,
  ajanlar tarafından birbirinin yerine sorunsuz kullanılabilir.
- **ISP — Arayüz Ayrımı:** Arayüzler (`extract`, `match`) minimal ve
  odaklıdır.
- **DIP — Bağımlılığın Tersine Çevrilmesi:** Ajanlar somut sınıflara
  değil, `src/interfaces.py` içindeki soyutlamalara bağımlıdır.

### Ajanlar

| Ajan | Dosya | Sorumluluğu |
|------|-------|-------------|
| **DataAgent**       | `src/data_agent.py`     | COCO JSON ayrıştırma, kafa bbox'ı ile kırpma, gri tonlama, yeniden boyutlandırma |
| **FeatureAgent**    | `src/feature_agent.py`  | `IFeatureExtractor` (varsayılan: `SIFTExtractor`) ile anahtar nokta + betimleyici çıkarma |
| **MatcherAgent**    | `src/matcher_agent.py`  | `IMatcher` (varsayılan: `FLANNMatcher`) ile Lowe oran testi uygulayarak veri tabanı kaydı + tahmin |
| **CoordinatorAgent**| `src/coordinator.py`    | Cephe (Facade) deseni; tüm hattı orkestre eder, eğitim/test ayırımı yapar, raporu üretir |

### Arayüzler

`src/interfaces.py` modülünde merkezi olarak tanımlanmıştır:

- `IFeatureExtractor.extract(image) -> (keypoints, descriptors)`
- `IMatcher.match(query_descriptors, train_descriptors) -> int`

Somut uygulamalar:

- `SIFTExtractor` (OpenCV `cv2.SIFT_create`)
- `FLANNMatcher` (KDTree, SIFT için uygun) ve `BFMatcher` (NORM_L2 / NORM_HAMMING)

### Veri Akışı

```
DataAgent  ──►  FeatureAgent (SIFT)  ──►  MatcherAgent (FLANN + Lowe 0.75)
                                              │
                                              ▼
                                CoordinatorAgent  ──►  Değerlendirme Raporu
```

---

## 📁 Proje Yapısı

```
kaplumbaga_proje/
├── data/
│   ├── images/                  (tXXX/ alt klasörleri)
│   └── annotations.json         (COCO formatı)
├── src/
│   ├── interfaces.py            (IFeatureExtractor, IMatcher)
│   ├── data_agent.py            (DataAgent)
│   ├── feature_agent.py         (FeatureAgent + SIFTExtractor)
│   ├── matcher_agent.py         (MatcherAgent + FLANNMatcher / BFMatcher)
│   └── coordinator.py           (CoordinatorAgent)
├── main.py                      (Terminal değerlendirme — giriş noktası)
├── app.py                       (Streamlit web arayüzü)
├── requirements.txt
└── README.md
```

---

## 🔧 Kurulum

Python 3.9+ önerilir.

```powershell
# (önerilir) Sanal ortam
python -m venv .venv
.\.venv\Scripts\activate

# Bağımlılıklar
pip install -r requirements.txt
```

`requirements.txt` içeriği:

- `opencv-contrib-python` — SIFT + FLANN için
- `numpy` — dizi işlemleri
- `tqdm` — terminal ilerleme çubuğu
- `streamlit` — web arayüzü
- `Pillow` — yüklenen görüntülerin çözülmesi

> **Not:** SIFT'in patent kısıtlaması artık kalktığı için
> `opencv-contrib-python` paketi yeterlidir; ek bir lisans gerekmez.

---

## 🚀 Kullanım

### 1) Web Arayüzü (Streamlit)

```powershell
streamlit run app.py
```

- İlk açılışta DataAgent + FeatureAgent + MatcherAgent **yalnızca bir kez**
  kurulur ve veri tabanı `@st.cache_resource` ile önbelleğe alınır.
- Yüklediğiniz görüntünün **kafa sınırlayıcı kutusu** otomatik olarak
  `data/annotations.json`'dan okunup uygulanır; SIFT yalnızca kafa
  bölgesi üzerinde çalışır. Bu, **yüksek doğruluk** için kritik
  ön işleme adımıdır.
- Sonuçlar; tahmin edilen kaplumbağa kimliği, iyi eşleşme sayısı, güven
  düzeyi (HIGH / LOW / UNKNOWN) ve kaplumbağa başına eşleşme dağılım
  grafiği olarak sunulur.

### 2) Terminal Değerlendirme (Stres Testi)

```powershell
python main.py
```

- `main.py` veri kümesindeki `tXXX/` klasörlerini otomatik tarar,
  `MAX_TURTLES = 15` adetini seçer ve **dominant sınıf** olarak tespit
  edilen `t007` klasörünü sessizce hariç tutar.
- `CoordinatorAgent.run_evaluation_pipeline()` çağrılır:
  her kaplumbağanın örnekleri `train_ratio = 0.6` ile kayıt/test
  kümelerine bölünür, FLANN + Lowe 0.75 oran testi ile tahminler
  üretilir.
- `tqdm` ilerleme çubuğu canlı doğruluk yüzdesini gösterir.
- 15 kaplumbağa üzerindeki stres testinde **~%60 genel doğruluk**
  elde edilmiştir (dominant sınıf izolasyonu sonrası).

#### Örnek Çıktı (kısaltılmış)

```
==============================================================================
 KAPLUMBAĞA YÜZ TANIMA - DEĞERLENDİRME RAPORU
==============================================================================
 Çıkarıcı           : SIFT
 Eşleştirici       : FLANN
 Veri tabanı boyutu: 194
 Eğitim oranı      : 0.60
------------------------------------------------------------------------------
 Toplam test örneği : 129
 Doğru tahmin       : 77
 Genel doğruluk     : 59.69%
------------------------------------------------------------------------------
 Kaplumbağa Bazında Doğruluk:
   t001     6/9     66.67%
   t004    15/20    75.00%
   t014    14/16    87.50%
   t018    10/10   100.00%
   ...
==============================================================================
```

---

## ⚙️ Yapılandırma Sabitleri

| Konum | Anahtar | Varsayılan | Açıklama |
|-------|---------|------------|----------|
| `main.py`, `app.py` | `MAX_TURTLES` | 15 | Kaç kaplumbağa kullanılacak |
| `main.py`, `app.py` | `EXCLUDED_TURTLE_IDS` | `{"t007"}` | Hariç tutulan dominant sınıf(lar) |
| `main.py`, `app.py` | `TARGET_SIZE` | `(256, 256)` | Kafa kırpıntısının yeniden boyutu |
| `main.py`, `app.py` | `LOWE_RATIO` | `0.75` | Lowe oran testi eşiği |
| `main.py`, `app.py` | `CONFIDENCE_THRESHOLD` | `10` | HIGH güven için minimum iyi eşleşme |
| `main.py` | `TRAIN_RATIO` | `0.6` | Kayıt kümesi oranı (geri kalanı test) |

---

## 🧠 Tasarım Notları

- **Dominant sınıf anomalisi:** Belirli bir kaplumbağa (`t007`), SIFT
  betimleyici uzayında "yutucu" davrandığı için yanlış pozitif
  oranını ciddi şekilde artırıyordu. Bu, tipik bir klasik özellik tabanlı
  tanıma probleminin pratik bir örneğidir; çözüm olarak yapılandırma ile
  hariç tutuldu (`EXCLUDED_TURTLE_IDS`).
- **Sorgu / kayıt simetrisi:** Web arayüzünde sorgu görüntüsü, kayıt
  kümesiyle **aynı önişlemeden** geçer (kafa kırpma + gri tonlama +
  256×256). Bu simetri olmadan doğruluk dramatik biçimde düşer.
- **Test edilebilirlik:** Tüm ajanlar bağımlılıklarını kurucu üzerinden
  alır; sahte (mock) `IFeatureExtractor`/`IMatcher` ile birim test yazmak
  doğrudan mümkündür.

---


