# Kestirimci Bakım MLOps Projesi

AI4I 2020 Predictive Maintenance veri seti kullanılarak makine arızalarını
önceden tahmin eden uçtan uca bir MLOps projesi.

Teknolojiler: Python, Git, DVC, Pandas, Scikit-Learn, MLflow, FastAPI,
Streamlit, Docker

Proje, Operasyonel Yapay Zekâ dersinde adım adım geliştirildi. Sensör verisinden makinenin arızalanıp
arızalanmayacağını tahmin eden bir model eğitilir, deneyleri kaydedilir, en iyi model bir katalogda
saklanır, bir web servisiyle sunulur ve bütün sistem Docker ile tek komutla çalıştırılır.

---

## İçindekiler

1. [Proje hikâyesi](#1-proje-hikâyesi)
2. [MLOps yaklaşımı](#2-mlops-yaklaşımı)
3. [Sistem mimarisi](#3-sistem-mimarisi)
4. [Klasör yapısı](#4-klasör-yapısı)
5. [Veri seti](#5-veri-seti)
6. [Keşifçi veri analizi](#6-keşifçi-veri-analizi)
7. [Veri hazırlama ve feature engineering](#7-veri-hazırlama-ve-feature-engineering)
8. [Model eğitimi ve sonuçlar](#8-model-eğitimi-ve-sonuçlar)
9. [MLflow: deney takibi ve Model Registry](#9-mlflow-deney-takibi-ve-model-registry)
10. [Tahmin API'si (FastAPI)](#10-tahmin-apisi-fastapi)
11. [Web arayüzü (Streamlit)](#11-web-arayüzü-streamlit)
12. [Docker ve Docker Compose](#12-docker-ve-docker-compose)
13. [Kurulum ve çalıştırma](#13-kurulum-ve-çalıştırma)
14. [Testler](#14-testler)
15. [Commit geçmişi](#15-commit-geçmişi)
16. [Kaynaklar](#16-kaynaklar)

---

## 1. Proje hikâyesi

Bir fabrikada makineler bozulduğunda üretim durur, siparişler gecikir ve onarım masrafı oluşur.
**Kestirimci bakım** (predictive maintenance), makinelerin sensör verilerine bakarak arızayı
gerçekleşmeden önce tahmin etmeyi amaçlar. Böylece bakım tam ihtiyaç duyulduğu anda yapılır.

Bu projede bir operatör makinenin sensör değerlerini (sıcaklık, devir, tork, takım aşınması) girer;
sistem "bu makine arızalanacak mı?" sorusuna olasılıkla birlikte cevap verir.

## 2. MLOps yaklaşımı

Projenin temel fikri şu denklemdir:

```
Model = Kod + Veri + Parametreler
```

Üç bileşenden biri değişirse model de değişir. Bu yüzden üçü de versiyonlanır:

| Bileşen | Araç | Projede ne yapıyor? |
|---|---|---|
| Kod | **Git** | Her adım ayrı (atomik) bir commit ile kaydedildi. |
| Veri | **DVC** | CSV dosyası Git'e girmez; Git'te yalnızca verinin "fişi" (`ai4i2020.csv.dvc`, md5 parmak izi) durur. |
| Parametreler ve sonuçlar | **MLflow** | Her deneyin parametreleri, metrikleri, grafikleri ve hangi veriyle eğitildiği (`data_md5` etiketi) kaydedilir. |

Böylece geçmişteki her model; aynı kod, aynı veri ve aynı parametrelerle yeniden üretilebilir
(**tekrarlanabilirlik**, reproducibility).

## 3. Sistem mimarisi

```
Tarayıcı (localhost:8501)
   │
   ▼
┌─────────────────────────── Docker Compose ağı ───────────────────────────┐
│                                                                           │
│   pm-frontend   Streamlit arayüzü                 port 8501               │
│        │  http://api:8000/predict                                         │
│        ▼                                                                  │
│   pm-api        FastAPI + model                   port 8000               │
│        │  http://mlflow:5000  (@champion modeli açılışta bir kez iner)    │
│        ▼                                                                  │
│   pm-mlflow     MLflow sunucusu ve Registry       port 5000               │
│                                                                           │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │ volume (bind mount)
                                   ▼
              mlflow.db, mlartifacts/  (bilgisayarda kalır)
```

Bir tahmin isteğinin yolculuğu:

1. Operatör tarayıcıda `localhost:8501` adresini açar ve sensör değerlerini girer.
2. **Arayüz** (Streamlit) formu `http://api:8000/predict` adresine gönderir.
3. **API** (FastAPI) veriyi Pydantic ile doğrular, `power_w` ve `temp_diff_k` değerlerini hesaplar.
4. Model, API açılırken **MLflow**'dan `@champion` etiketiyle bir kez indirilmiştir; tahmin bu modelle yapılır.
5. Sonuç aynı yoldan geri döner ve arayüzde arıza olasılığı olarak görünür.

Başlama sırası healthcheck ile yönetilir: **MLflow sağlıklı → API sağlıklı → arayüz başlar.**

## 4. Klasör yapısı

```
predictive-maintenance-mlops/
├── .dvc/                     # DVC ayarları (uzak depo adresi .dvc/config içinde)
├── api/
│   ├── __init__.py           # "bu klasör bir Python paketi"
│   ├── schemas.py            # Pydantic şemaları (gelen ve giden veri)
│   ├── main.py               # FastAPI uygulaması, model yükleme, /health ve /predict
│   ├── requirements.txt      # API'nin 7 paketi
│   └── Dockerfile            # API imajının tarifi
├── data/
│   └── raw/
│       ├── ai4i2020.csv      # Veri (Git'e girmez, DVC takip eder)
│       ├── ai4i2020.csv.dvc  # Verinin fişi (Git'e girer)
│       └── .gitignore        # CSV'yi Git'ten gizler (DVC yazdı)
├── frontend/
│   ├── app.py                # Streamlit arayüzü
│   ├── requirements.txt      # Arayüzün 2 paketi
│   └── Dockerfile            # Arayüz imajının tarifi
├── mlflow_server/
│   └── Dockerfile            # MLflow sunucusu imajının tarifi
├── notebooks/
│   └── 01_eda.ipynb          # Veri analizi, model eğitimi, MLflow ve Registry
├── reports/
│   └── figures/              # Kaydedilen 7 grafik
├── src/                      # Python kaynak kodları (sonraki adımlar için)
├── .dockerignore             # Docker'a gönderilmeyecek dosyalar
├── .gitignore                # Git'in görmezden geleceği dosyalar
├── docker-compose.yml        # Üç servisin tarifi
├── requirements.txt          # Geliştirme ortamının tam paket listesi (pip freeze)
└── README.md
```

Git'e **girmeyen** dosyalar: `.venv/` (sanal ortam), `data/raw/ai4i2020.csv` (DVC'de),
`mlflow.db` ve `mlartifacts/` (MLflow kayıtları), `yedek/` (MLflow yedeği).

## 5. Veri seti

**AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository):
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

10.000 kayıt ve 14 sütundan oluşur; eksik değer yoktur.

| Sütun | Anlamı | Birim / Değerler |
|---|---|---|
| UDI | Kayıt numarası | 1–10.000 |
| Product ID | Ürün kimliği | Metin (ör. M14860) |
| Type | Ürün kalitesi | L (düşük), M (orta), H (yüksek) |
| Air temperature [K] | Ortam (hava) sıcaklığı | Kelvin |
| Process temperature [K] | İşlem sıcaklığı | Kelvin |
| Rotational speed [rpm] | Takımın dönüş hızı | Devir / dakika |
| Torque [Nm] | Tork | Newton metre |
| Tool wear [min] | Takımın aşınma süresi | Dakika |
| **Machine failure** | **Hedef: makine arızalandı mı?** | 0 = Hayır, 1 = Evet |
| TWF, HDF, PWF, OSF, RNF | Arıza türleri | 0 / 1 |

Veri versiyonu (DVC md5 parmak izi): `f0adaa9c5e25366c6df1cc2684479871`

## 6. Keşifçi veri analizi

`notebooks/01_eda.ipynb` içinde veri önce sayılarla, sonra her biri bir soruya cevap veren yedi grafikle
incelendi. Grafiklerde arıza her zaman kırmızı, sağlam durum gri gösterilir.

**Hedef çok dengesiz:** 10.000 kaydın yalnızca **339'unda (%3,39)** arıza var. Her makineye "arıza yok"
diyen ve hiçbir şey öğrenmeyen bir model bile %96,6 doğruluk (accuracy) alır ama tek bir arızayı
yakalayamaz. Bu yüzden modeller **recall, precision ve F1** ile değerlendirildi.

![Hedef değişkenin dağılımı](reports/figures/01_hedef_dagilimi.png)

**Arızalar düşük ve yüksek güç bölgelerinde toplanıyor:** Dönüş hızı ile tork arasında güçlü negatif
ilişki var (korelasyon −0,88). Arızalı makineler (kırmızı) bulutun iki ucunda yoğunlaşıyor. Fizikte
tork × açısal hız = güç olduğu için bu grafik, aşağıdaki `power_w` sütununun türetilmesine ilham verdi.

![Dönüş hızı ve tork](reports/figures/06_hiz_tork_ariza.png)

Diğer bulgular:

| Grafik | Soru | Bulgu |
|---|---|---|
| 02 | Ürün kalitesi arıza oranını etkiliyor mu? | Evet: L %3,9 > M %2,8 > H %2,1 |
| 03 | Sensör değerleri nasıl dağılıyor? | Sıcaklıklar ve tork çan eğrisine benzer, dönüş hızı sağa çarpık |
| 04 | Arızalı ve sağlam makinelerin sensörleri farklı mı? | En belirgin fark torkta ve takım aşınmasında |
| 05 | Sensörler birbiriyle ilişkili mi? | Hava–işlem sıcaklığı +0,88, dönüş hızı–tork −0,88 |
| 07 | Hangi arıza türü en sık? | HDF 115, OSF 98, PWF 95, TWF 46, RNF 19 |

## 7. Veri hazırlama ve feature engineering

| İşlem | Açıklama |
|---|---|
| Sızıntı temizliği | `TWF, HDF, PWF, OSF, RNF` çıkarıldı. Bu sütunlar arıza **olduktan sonra** belli olur; tahmin anında bilinemez (veri sızıntısı). |
| Kimlik sütunları | `UDI` ve `Product ID` çıkarıldı; genellenebilir bilgi taşımazlar. |
| Sütun adları | `snake_case` yapıldı (ör. `Air temperature [K]` → `air_temperature`); API şemasındaki adlarla birebir aynı. |
| `power_w` | Güç (W) = tork × devir × 2π / 60 |
| `temp_diff_k` | Sıcaklık farkı (K) = işlem sıcaklığı − ortam sıcaklığı |
| `type` | Sıralı kodlama: L = 0, M = 1, H = 2 |

Sonuçta modelin girdisi **8 sütun**: `type, air_temperature, process_temperature, rotational_speed,
torque, tool_wear, power_w, temp_diff_k`.

## 8. Model eğitimi ve sonuçlar

Veri `stratify` ile %80 eğitim / %20 test olarak bölündü (8.000 / 2.000 kayıt, iki parçada da arıza
oranı %3,4). Ölçekleyici (`StandardScaler`) **yalnızca eğitim verisiyle** fit edildi.

### İlk modeller (test seti: 2.000 makine, 68 arıza)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Dummy (her zaman "arıza yok") | 0,966 | 0,000 | 0,000 | 0,000 |
| Logistic Regression | 0,968 | 0,571 | 0,176 | 0,270 |
| **Random Forest (200 ağaç)** | **0,990** | **0,945** | **0,765** | **0,846** |

Random Forest'ın en çok güvendiği sütun, feature engineering ile türetilen `power_w` oldu
(önem sırası: power_w, rotational_speed, torque, tool_wear, temp_diff_k, ...).

### Hiperparametre optimizasyonu

Ölçekleyici ve model bir `Pipeline` içinde birleştirildi; `GridSearchCV` ile 18 aday,
5 katlı `StratifiedKFold` çapraz doğrulamayla denendi (90 eğitim). Test seti yalnızca en sonda kullanıldı.

| Arama | Kazanan parametreler | CV skoru |
|---|---|---|
| `scoring="f1"` | 200 ağaç, derinlik 20, `class_weight=None` | F1 = 0,813 |
| `scoring="recall"` | 200 ağaç, derinlik 10, `class_weight="balanced"` | Recall = 0,768 |

## 9. MLflow: deney takibi ve Model Registry

- Deney adı: **predictive-maintenance**
- Run'lar: `Dummy`, `LogReg`, `RandomForest`, `RF_GridSearch`, `RF_A_f1_registry`, `RF_B_Recall_registry`
- Her run'da parametreler, metrikler, karışıklık matrisi grafiği ve `data_md5` (veri versiyonu) etiketi var.
- Sunucu SQLite ile çalışır: `mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000`

### Model Registry: `predictive-maintenance-rf`

| | Aday A (v1) | Aday B (v2) |
|---|---|---|
| Seçilme ölçütü | F1 araması | Recall araması |
| Parametreler | 200 / 20 / None | 200 / 10 / "balanced" |
| Accuracy | 0,9905 | 0,9775 |
| Precision | 0,945 | 0,632 |
| Recall | 0,765 | 0,809 |
| F1 | 0,846 | 0,710 |
| Yakalanan arıza | 52 / 68 | 55 / 68 |
| Gereksiz alarm | 3 | 32 |
| **Etiket** | **@champion** | **@challenger** |

**Champion kararı:** B, A'ya göre yalnızca 3 arızayı daha fazla yakalıyor ama bunun bedeli 29 fazladan
gereksiz alarm. Dengeli performansı (F1 = 0,846) ve yüksek güvenilirliği (precision = 0,945) nedeniyle
A seçildi. Arıza kaçırmanın maliyeti çok yüksek olursa (ör. iş kazası riski) B de seçilebilir; bunun için
`@champion` etiketini v2'ye taşımak yeterli, API koduna dokunmak gerekmez.

Modeller güvenli **skops** formatında kaydedildi (`skops_trusted_types=["sklearn.tree._tree.Tree"]`).
Ölçekleyici ve model aynı Pipeline içinde kaydedildiği için API'ye ham veri göndermek yeterlidir.

## 10. Tahmin API'si (FastAPI)

API açılırken `models:/predictive-maintenance-rf@champion` modelini MLflow'dan **bir kez** yükler.
Ayarlar ortam değişkenlerinden okunur (`MLFLOW_TRACKING_URI`, `MODEL_ADI`, `MODEL_ALIAS`); böylece Docker'a
geçerken kod değişmedi.

| Uç nokta | Görevi |
|---|---|
| `GET /health` | Servis ayakta mı, hangi model ve versiyon yüklü? |
| `POST /predict` | Sensör değerlerinden arıza tahmini |
| `GET /docs` | Swagger test arayüzü (otomatik) |

Örnek istek ve cevap:

```json
POST /predict
{"type": "L", "air_temperature": 302.5, "process_temperature": 310.9,
 "rotational_speed": 1300, "torque": 70, "tool_wear": 210}

200 OK
{"ariza_tahmini": 1, "ariza_olasiligi": 0.99,
 "mesaj": "Arıza riski var, bakım planlayın.", "model_versiyonu": "1"}
```

**Pydantic doğrulama kuralları** (kötü veri model çalışmadan reddedilir, `422` döner):

| Alan | Kural |
|---|---|
| `type` | Yalnızca "L", "M", "H" |
| `air_temperature`, `process_temperature` | 250 < değer < 350 (K) |
| `rotational_speed` | 0 < değer < 5000 (rpm), tam sayı |
| `torque` | 0 ≤ değer < 200 (Nm) |
| `tool_wear` | 0 ≤ değer < 500 (dk), tam sayı |

**Eğitim ve servis aynı olmalı:** API'deki ön işleme (`girdiyi_hazirla`) notebook'taki formüllerin
aynısıdır; sütun sırası modelin `feature_names_in_` özelliğinden otomatik alınır. Formüllerin eşleştiği
notebook'taki kontrol hücresiyle doğrulandı (training-serving skew önlemi).

## 11. Web arayüzü (Streamlit)

Arayüz modeli bilmez; yalnızca API'ye istek gönderir (frontend / backend ayrımı).

- Kenar çubuğunda API'nin durumu ve canlıdaki model versiyonu görünür.
- Form, değerleri toplar ve yalnızca "Tahmin Et" düğmesine basılınca gönderir.
- Sonuç; mesaj, arıza olasılığı ve ilerleme çubuğu olarak gösterilir.
- API'ye ulaşılamazsa veya veri geçersizse arayüz çökmeden anlaşılır bir uyarı verir.

## 12. Docker ve Docker Compose

Her servis yalnızca kendi paketlerini taşıyan ayrı bir imajda çalışır (`python:3.11-slim` tabanlı):

| Servis | İmaj | Port | Paketler |
|---|---|---|---|
| mlflow | `pm-mlflow` | 5000 | mlflow |
| api | `pm-api` | 8000 | mlflow, scikit-learn, pandas, numpy, skops, fastapi, uvicorn |
| frontend | `pm-frontend` | 8501 | streamlit, requests |

Önemli kararlar:

- **`--host 0.0.0.0`:** Her konteynerin kendi `127.0.0.1` adresi vardır; dışarıdan gelen isteği kabul etmek için sunucular `0.0.0.0` ile başlatılır.
- **Servis adları:** Compose ağında servisler birbirini adıyla bulur (`http://api:8000`, `http://mlflow:5000`).
- **Healthcheck + `depends_on`:** Her servis bir öncekinin sağlıklı olmasını bekler.
- **Volume (bind mount):** `mlflow.db` ve `mlartifacts/` bilgisayarda durur; `docker compose down` sonrasında deneyler ve modeller kaybolmaz.
- **Sabit sürümler:** Eğitim ve servis aynı paket sürümlerini kullanır (scikit-learn 1.9.1, mlflow 3.18.2); aksi hâlde model açılmayabilir.
- **Katman önbelleği:** Dockerfile'larda önce paket listesi, sonra kod kopyalanır; kod değiştiğinde paket kurulumu tekrarlanmaz.

## 13. Kurulum ve çalıştırma

### Kullanılan sürümler

Python 3.11.9 · DVC 3.67.1 · pandas 3.1.2 · NumPy 2.4.6 · scikit-learn 1.9.1 · Matplotlib 3.11.2 ·
Seaborn 0.13.2 · MLflow 3.18.2 · FastAPI 0.168.3 · Uvicorn 0.58.0 · Pydantic 2.14.4 · skops 0.16.0 ·
Streamlit 1.68.0 · requests 2.34.2

### A) Docker ile (tek komut)

Gereken: Docker Desktop. Proje kök klasöründe:

```bash
docker compose up -d --build
```

| Adres | Ne var? |
|---|---|
| http://localhost:8501 | Arayüz |
| http://127.0.0.1:8000/docs | API (Swagger) |
| http://localhost:5000 | MLflow |

Durdurmak için: `docker compose down`

> **Not:** `mlflow.db` ve `mlartifacts/` Git'e girmediği için depoyu yeni klonlayan birinde Registry boştur
> ve API `@champion` modelini bulamadığı için açılmaz. Önce aşağıdaki B adımlarıyla notebook çalıştırılıp
> model Registry'ye kaydedilmelidir. Eğitimi bir script'e taşıyıp bunu otomatik hâle getirmek, projenin
> sıradaki adımıdır.

### B) Geliştirme ortamı (Windows PowerShell)

```powershell
# 1. Sanal ortam (Python 3.11)
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Veri: DVC uzak deposu bu projede yerel bir klasördür (C:\dvc-storage).
#    Başka bir bilgisayarda veriyi UCI'den indirip data/raw/ klasörüne koyun;
#    içerik aynı olduğu için md5 parmak izi de aynıdır. Kontrol:
dvc status

# 3. Üç ayrı terminalde (her birinde sanal ortam aktif):
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000   # Terminal 1
uvicorn api.main:app --reload --reload-dir api --port 8000           # Terminal 2
streamlit run frontend/app.py                                        # Terminal 3
```

Notebook'u VS Code'da açarken sağ üstteki **Select Kernel** düğmesinden projedeki `.venv` ortamı seçilmelidir.
Registry'ye kayıt yapan hücreler (Hücre A ve B) yalnızca **bir kez** çalıştırılmalıdır; tekrar
çalıştırılırsa yeni versiyonlar (v3, v4) oluşur.

## 14. Testler

### API (Swagger)

| Test | Gönderilen | Sonuç |
|---|---|---|
| 1. Sağlık | `GET /health` | `"versiyon": "1"` |
| 2. Normal makine | M, 298.1, 308.6, 1551, 42.8, 0 | `ariza_tahmini: 0`, olasılık 0 |
| 3. Arıza senaryosu | L, 302.5, 310.9, 1300, 70, 210 | `ariza_tahmini: 1`, olasılık 0,99 |
| 4. Hatalı veri | `"type": "X"`, `"torque": -5` | `422`, iki hata birlikte bildirildi |
| 5. Uçtan uca | Notebook'un doğru bildiği gerçek bir arıza (L, 303.7, 312.1, 1363, 51.8, 90) | `ariza_tahmini: 1` |

### Arayüz

| Test | Sonuç |
|---|---|
| Kenar çubuğu | "API çalışıyor", v1 |
| Varsayılan değerler | %0,0, makine normal çalışıyor |
| Arıza senaryosu | %99, arıza riski var |
| API kapalı | Çökmeden "API'ye ulaşılamıyor" uyarısı |

### Docker

| Test | Sonuç |
|---|---|
| `docker compose up -d --build` | pm-mlflow ve pm-api `healthy`, ardından pm-frontend başladı |
| `docker compose logs api` | `Model yüklendi: models:/predictive-maintenance-rf@champion (v1)` |
| Ağ testi: `docker compose exec frontend python -c "import requests; print(requests.get('http://api:8000/health').json())"` | `{'durum': 'ok', ..., 'versiyon': '1'}` |
| Kalıcılık: `docker compose down` ardından `up -d` | 6 run ve v1 @champion / v2 @challenger yerinde |

## 15. Commit geçmişi

| Aşama | Commit'ler |
|---|---|
| 1.1–1.3 Ortam, Git, DVC | Proje iskeleti, README ve gitignore olusturuldu · DVC baslatildi · Ham veri seti DVC'ye eklendi · DVC remote depo tanimlandi |
| 2.1 Veri analizi ve hazırlama | requirements.txt dosyasina seaborn eklendi · EDA notebook'u ve grafikler eklendi · Veri hazirlama ve feature engineering eklendi |
| 2.2–2.4 Model, MLflow, GridSearch | Train/test ayrimi, olceklendirme ve ilk modeller eklendi · MLflow dosyalari gitignore'a eklendi · MLflow deney takibi eklendi · Pipeline ve GridSearchCV ile hiperparametre aramasi eklendi |
| Registry, API, arayüz | requirements.txt dosyasina FastAPI, Uvicorn ve Streamlit eklendi · Model Registry: A ve B modelleri kaydedildi, champion secildi · FastAPI ile tahmin servisi eklendi · Streamlit arayuzu eklendi |
| 5.1–5.2 Docker | API icin Dockerfile ve .dockerignore eklendi · Streamlit icin Dockerfile eklendi · Docker Compose ile API ve arayuz servisleri eklendi · MLflow sunucusu Compose servisi olarak eklendi |

Commit'ler Claude (Anthropic) yardımıyla hazırlandı; her commit mesajında `Co-Authored-By: Claude` satırı bulunur.

## 16. Kaynaklar

- Veri seti: S. Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository.
  https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Operasyonel Yapay Zekâ dersi materyalleri: Kitapçık 1 (Ortam, Versiyonlama, EDA), Kitapçık 2 (Model Eğitimi,
  MLflow), Ders Notu (Model Registry, FastAPI, Streamlit), Kitapçık 4 (Docker).
