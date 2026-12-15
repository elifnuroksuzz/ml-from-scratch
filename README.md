# ml-from-scratch

Klasik makine öğrenmesi algoritmalarının yalnızca **NumPy** ile, sıfırdan yazılmış uygulamaları. Her algoritma okunabilir tek bir dosyada; her biri scikit-learn ile karşılaştırılarak ya da sayısal gradyan kontrolüyle test ediliyor.

Amaç kütüphane yazmak değil, her yöntemin içinde ne olduğunu görünür kılmak: kayıp fonksiyonu, gradyan, bölünme kriteri, güncelleme kuralı.

![Sıfırdan yazılmış sınıflandırıcıların karar sınırları](docs/decision_boundaries.png)

Yukarıdaki görsel, her sınıflandırıcının iki yapay veri setinde çizdiği karar sınırını gösteriyor (başlıktaki değer eğitim doğruluğu). Doğrusal modeller iç içe halkaları ayıramazken ağaç, kNN ve MLP ayırabiliyor; ağaç tabanlı modellerin sınırları eksenlere paralel basamaklar halinde. Yeniden üretmek için: `python examples/plot_decision_boundaries.py`.

## Algoritmalar

| Dosya | Algoritma | Notlar |
| :--- | :--- | :--- |
| `linear_model.py` | Doğrusal regresyon | En küçük kareler (`lstsq`) ve gradyan inişi |
| `linear_model.py` | Ridge regresyon | Kapalı form, kesişim terimi cezalandırılmaz |
| `linear_model.py` | Lojistik regresyon | İkili (sigmoid) ve çok sınıflı (softmax), L2 düzenlileştirme |
| `neighbors.py` | k-en yakın komşu | Vektörize uzaklık, uniform veya uzaklık ağırlıklı oy |
| `naive_bayes.py` | Gauss naive Bayes | Log-olabilirlik uzayında, sayısal olarak kararlı |
| `tree.py` | Karar ağacı (CART) | Gini / entropi, özellik önemleri, tek geçişte en iyi eşik |
| `ensemble.py` | Rastgele orman | Bootstrap + bölünme başına özellik örnekleme, OOB skoru |
| `svm.py` | Doğrusal SVM | Pegasos (hinge kaybında stokastik alt-gradyan) |
| `neural_network.py` | Çok katmanlı algılayıcı | Elle yazılmış geri yayılım, ReLU, softmax, Adam |
| `cluster.py` | k-means | k-means++ başlatma, çoklu yeniden başlatma |
| `decomposition.py` | PCA | Merkezlenmiş verinin SVD'si, deterministik işaretler |
| `model_selection.py` | Yardımcılar | Tabakalı train/test bölme, k-katlı çapraz doğrulama |

## Doğruluk karşılaştırması

`python examples/benchmark.py` çıktısı (Breast Cancer Wisconsin, 398 eğitim / 171 test, standartlaştırılmış):

| Model | mlscratch | scikit-learn |
| :--- | ---: | ---: |
| Lojistik regresyon | 0.977 | 0.977 |
| k-NN (k=5) | 0.971 | 0.971 |
| Gauss naive Bayes | 0.901 | 0.901 |
| Karar ağacı (derinlik 5) | 0.971 | 0.971 |
| Rastgele orman (100 ağaç) | 0.982 | 0.971 |
| Doğrusal SVM | 0.988 | 0.965 |
| MLP (32 nöron) | 0.977 | 0.994 |

Tek bir bölmeden alınan sonuçlardır; aradaki küçük farklar istatistiksel olarak anlamlı değildir. Asıl gösterdikleri, uygulamaların referans kütüphaneyle aynı seviyede çalıştığıdır.

## Testler neyi doğruluyor?

- **Birebir eşleşme:** Doğrusal regresyon, ridge ve Gauss naive Bayes scikit-learn ile sayısal hassasiyette aynı sonucu veriyor. PCA aynı varyansları ve (işaret dışında) aynı bileşenleri buluyor.
- **Gradyan kontrolü:** Lojistik regresyonun ve MLP'nin geri yayılımla hesaplanan gradyanları sonlu farklarla karşılaştırılıyor.
- **Davranış:** Ağaç derinlik sınırına uyuyor ve kökte bilgi kazancı sıfır olan XOR'u çözüyor; k-means inertisi küme sayısıyla azalıyor; PCA tam rankta veriyi kayıpsız geri kuruyor; tabakalı bölme sınıf oranını koruyor.

## Kurulum ve kullanım

```bash
git clone https://github.com/elifnuroksuzz/ml-from-scratch.git
cd ml-from-scratch
pip install -e ".[dev]"
pytest
```

```python
from mlscratch import RandomForestClassifier
from mlscratch.model_selection import train_test_split

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(Xtr, ytr)
print(rf.oob_score_, rf.feature_importances_)
```

API scikit-learn'e benzer: `fit`, `predict`, uygun olanlarda `predict_proba`. Çalışma zamanında tek bağımlılık NumPy; scikit-learn yalnızca testlerde karşılaştırma için kullanılıyor.
