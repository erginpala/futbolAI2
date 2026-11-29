# ⚽ Futbol AI Quant Engine v10

22 Avrupa liginde son 7 sezonun maç verilerini kullanarak maç öncesi olasılık dağılımları (`1X2` + kalibreli `2.5 Alt/Üst`), gol beklentisi (`xG / λ`), Sinkhorn IPF uyumlu kesin skor & İY/MS matrisi, **Betfair Borsası (`BFE`)** şüpheli oran / tuzak filtresi ve gerçek geçmiş sezon **`Walk-Forward ROI`** kasa kanıtı üreten kantitatif futbol tahmin motoru.

---

## 🚀 Temel Mimari Özellikler

* **Zaman Ağırlıklı Dixon–Coles MLE (`models.py`):** Düşük skorlu beraberlik korelasyonunu (`ρ`) ve iç saha avantajını vektörize maksimum olabilirlik tahminiyle optimize eder; iki yönlü ve üç yönlü **Shin (1993)** marj arındırması ile 16 adımlı **Sinkhorn IPF** skor matrisi dengelemesini yürütür.
* **%100 Saf Futbol & Gol Temposu Özellik Mühendisliği (`feature_engineering.py`):** Bahis oranı sızıntısı olmadan; `span=8` ve `span=20` üstel hareketli ortalamalar (**EWMA**), rakip Elo gücüne göre düzeltilmiş hücum/savunma endeksleri, saha bazlı `2.5 Üst` / `KG` eğilimleri, gerçek/proxy `xG`, bitiricilik ortalamaya dönüş sinyali ve sezon geçişi regresyonlu dinamik Elo özelliklerini tek geçişte (`O(N)`) üretir.
* **Kronolojik Kalibrasyonlu 1X2 & 2.5 Alt/Üst ML Toplulukları (`ml_models.py`):**
  * **1X2 Sınıflandırma:** `XGBoost + LightGBM + CatBoost` (`TimeSeriesSplit` Platt kalibrasyonlu).
  * **2.5 Alt/Üst Modeli:** 48 gol-temposu özelliği üzerinde `L2 Lojistik Regresyon + Sığ Platt-Kalibreli GBDT` hibriti.
  * **Gol & Kesin Skor:** Poisson GBDT gol beklentisi regresyonu ve 17 sınıflı doğru-skor topluluğu.
* **Likidite Korumalı Betfair (`BFE`) Referansı & Tuzak Filtresi (`models.py`, `prediction_service.py`):** Gerçek piyasa olasılığını likit Betfair borsasından (`spread <= %4.5`) okur; saf model ile borsa arasında aşırı uçurum (`+11p+` kadro/sakatlık şüphesi), borsada ters para girişi veya yüksek büro marjı yakalandığında otomatik **Şüpheli Oran Uyarısı** üretir ve Kelly payını `%0`'a kilitler.
* **Gerçek Geçmiş Sezon `Walk-Forward ROI` Simülatörü (`evaluation.py`, `backtest_runner.py`):** Dokunulmamış sezon maçlarında kör favori stratejisi ile tuzak-filtreli `1X2 + 2.5 Alt/Üst` `+EV` portföyünün gerçek kâr/zarar (`ROI`) ve maksimum düşüş (`Drawdown`) performansını ölçer.
* **Lig Kilitli DataMB Opta/Wyscout Entegrasyonu (`datamb_loader.py`):** Desteklenen 7 büyük ligde (`E0, SP1, D1, I1, F1, N1, P1`) `xG/90`, `PPDA` pres şiddeti ve ceza sahası aksiyonlarını sönümlü `xG` çarpanı olarak uygular.
* **Otomatik Veri & Canlı Bülten Güncelleyici (`update_data.py`):** `football-data.co.uk` ve `DataMB` üzerinden güncel sezon maç sonuçlarını ve haftanın canlı oranlı fikstür bültenini indirir.

---

## 📦 Kurulum ve Çalıştırma

```powershell
# Sanal ortam oluşturma ve bağımlılıkları yükleme
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Ana terminal arayüzü (1-22: Lig Analizi | 77: ROI Raporu | 88: +EV Tarama | 99: Güncelleme)
.\.venv\Scripts\python.exe main.py

# Sadece veri setini ve canlı fikstür bültenini güncelleme
.\.venv\Scripts\python.exe update_data.py

# Birim testleri (15/15 test)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Çoklu lig ve çoklu sezon walk-forward doğruluk + gerçek kasa ROI backtesti
.\.venv\Scripts\python.exe backtest_runner.py
```

---

## ⚠️ Yasal ve Kantitatif Uyarı

Bu yazılım akademik/istatistiksel modelleme ve olasılık analizi amacıyla geliştirilmiş bir **karar destek aracıdır**; kesin kazanç vaat etmez. Maç önü kadro/sakatlık haberleri istatistiksel geçmişte yer almadığından tüm çıktılar sorumlu analiz çerçevesinde değerlendirilmelidir.
