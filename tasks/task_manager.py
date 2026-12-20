"""
DS-32 — Pima Indians Diabetes Diagnosis (KNN + Threshold Tuning)

Bir sağlık merkezinde data scientist olarak çalışıyorsun. Hastalardan
toplanmış medikal ölçümlere bakarak diyabet riski tahmin eden bir model
kuracaksın. Yanlış negatif (hasta olduğu halde "sağlıklı" demek) çok
tehlikeli — bu yüzden sadece accuracy değil **recall** de kritik.

Her fonksiyonun pass kısmını doldur. Testleri çalıştır, hepsi geçene kadar
iterate et: `python watch.py` veya `pytest tests/test_question.py -v`
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 1. Veri setini yükle
def load_diabetes_data(path='data/diabetes.csv'):
    """
    data/diabetes.csv dosyasını pandas DataFrame olarak yükle.

    Args:
        path: csv dosyasının yolu (default: 'data/diabetes.csv')

    Returns:
        pd.DataFrame: 768 satır × 9 sütun
            Sütunlar: Pregnancies, Glucose, BloodPressure, SkinThickness,
                      Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome

    İpucu: pd.read_csv(path) yeterli.
    """
    return pd.read_csv(path)


# 2. Veriyi keşfet
def explore_data(df):
    """
    Veri seti hakkında özet istatistikler hesapla.

    Args:
        df: load_diabetes_data'dan dönen DataFrame

    Returns:
        dict: {
            'shape': (768, 9),
            'class_distribution': {0: 500, 1: 268},
            'diabetes_rate': float (0.349... gibi — pozitif sınıf oranı),
            'zero_counts': {
                'Glucose': int,
                'BloodPressure': int,
                'SkinThickness': int,
                'Insulin': int,
                'BMI': int,
            }
        }

    İpucu:
    - df['Outcome'].value_counts().to_dict() → sınıf dağılımı
    - (df[col] == 0).sum() → her sütundaki sıfır sayısı
    - diabetes_rate = pozitif / toplam
    """
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    class_distribution = {
        int(k): int(v) for k, v in df['Outcome'].value_counts().to_dict().items()
    }
    diabetes_rate = float(class_distribution.get(1, 0) / len(df))
    zero_counts = {col: int((df[col] == 0).sum()) for col in zero_cols}

    return {
        'shape': df.shape,
        'class_distribution': class_distribution,
        'diabetes_rate': diabetes_rate,
        'zero_counts': zero_counts,
    }


# 3. Sentinel 0'ları NaN'a çevir
def clean_sentinel_zeros(df):
    """
    Glucose, BloodPressure, SkinThickness, Insulin, BMI sütunlarında
    0 değerleri biyolojik olarak imkansızdır — bunlar aslında EKSİK
    veridir. 0'ları NaN'a çevir.

    Pregnancies = 0 doğal olabilir (hiç hamile kalmamış kadın),
    DOKUNMA. Outcome = 0 hedef sınıf (sağlıklı), DOKUNMA.

    Args:
        df: orijinal DataFrame

    Returns:
        pd.DataFrame: 0'ları NaN'a çevrilmiş yeni bir DataFrame
                     (orijinali değiştirme — df.copy() kullan!)

    İpucu:
    - df_clean = df.copy()
    - sentinel_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    - df_clean[sentinel_cols] = df_clean[sentinel_cols].replace(0, np.nan)
    """
    sentinel_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df_clean = df.copy()
    df_clean[sentinel_cols] = df_clean[sentinel_cols].replace(0, np.nan)
    return df_clean


# 4. Eksik değerleri median ile doldur
def impute_missing(df):
    """
    DataFrame'deki NaN değerleri o sütunun median değeri ile doldur.

    Median'ı seçmenin sebebi: medikal veride outlier'lar olabilir
    (örn. çok yüksek Insulin) ve mean bunlardan etkilenir, median
    etkilenmez (robust).

    Args:
        df: clean_sentinel_zeros'tan dönen NaN'lı DataFrame

    Returns:
        pd.DataFrame: NaN içermeyen DataFrame

    İpucu: df.fillna(df.median()) — her sütunun kendi median'ı kullanılır.
    """
    return df.fillna(df.median(numeric_only=True))


# 5. Train / test böl
def split_data(df):
    """
    DataFrame'i feature (X) ve target (y) olarak ayır, sonra train/test
    böl.

    - y = df['Outcome']
    - X = diğer 8 sütun
    - test_size = 0.2 (≈154 örnek test'e gider)
    - stratify = y (sınıf oranı korunsun)
    - random_state = 42

    Args:
        df: temizlenmiş + impute edilmiş DataFrame

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=['Outcome'])
    y = df['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    return X_train, X_test, y_train, y_test


# 6. KNN Pipeline kur
def build_knn_pipeline(k=5):
    """
    StandardScaler + KNeighborsClassifier'ı tek bir Pipeline içinde birleştir.

    KNN mesafe tabanlı olduğu için scaling ZORUNLU. Pipeline kullanmamız,
    fit/transform sırasında data leakage olmamasını otomatik garanti eder.

    Args:
        k: komşu sayısı (default 5)

    Returns:
        sklearn.pipeline.Pipeline: adımlar
            [('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k))]
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=k)),
    ])


# 7. Modeli eğit
def train_model(pipeline, X_train, y_train):
    """
    Pipeline'ı train datasıyla fit et.

    Returns:
        sklearn.pipeline.Pipeline: eğitilmiş pipeline
    """
    pipeline.fit(X_train, y_train)
    return pipeline


# 8. Modeli değerlendir (default threshold = 0.5)
def evaluate_model(pipeline, X_test, y_test):
    """
    Test seti üzerinde tahmin yap ve metrikleri hesapla.

    Returns:
        dict: {
            'accuracy': float,
            'precision': float,
            'recall': float,
            'f1': float,
            'confusion_matrix': np.array (shape (2, 2)),
        }

    İpucu:
    - from sklearn.metrics import accuracy_score, precision_score,
      recall_score, f1_score, confusion_matrix
    - y_pred = pipeline.predict(X_test)
    """
    y_pred = pipeline.predict(X_test)
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
    }


# 9. Cross-validation ile en iyi k'yı bul
def find_best_k(X_train, y_train, k_values=[3, 5, 7, 9, 11, 15, 21], cv=5):
    """
    Her k değeri için yeni bir pipeline kur, cross_val_score ile
    accuracy'sini ölç, en iyi k'yı dön.

    NOT: Pipeline kullandığımız için scaling CV içinde otomatik doğru
    şekilde yapılır (her fold'da scaler'ı sadece train kısmıyla fit eder).

    Args:
        X_train, y_train: training verileri
        k_values: denenecek k listesi
        cv: kaç fold (default 5)

    Returns:
        dict: {
            'best_k': int,
            'best_cv_score': float (en iyi k'nın ortalama CV skoru),
            'all_scores': {k: cv_mean_score, ...}
        }

    İpucu:
    - from sklearn.model_selection import cross_val_score
    - cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy').mean()
    """
    all_scores = {}
    for k in k_values:
        pipeline = build_knn_pipeline(k=k)
        cv_score = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring='accuracy'
        ).mean()
        all_scores[k] = float(cv_score)

    best_k = max(all_scores, key=all_scores.get)
    return {
        'best_k': int(best_k),
        'best_cv_score': float(all_scores[best_k]),
        'all_scores': all_scores,
    }


# 10. Hedef recall'a ulaşan threshold'u bul
def find_threshold_for_recall(pipeline, X_test, y_test, target_recall=0.85):
    """
    Modelin predict_proba çıktısı üzerinden, en az `target_recall` değerini
    sağlayan AMA mümkün olduğunca yüksek precision'a sahip threshold'u bul.

    Args:
        pipeline: eğitilmiş pipeline
        X_test, y_test: test seti
        target_recall: hedef minimum recall (default 0.85)

    Returns:
        dict: {
            'threshold': float (seçilen eşik),
            'recall_achieved': float (>= target_recall),
            'precision_at_threshold': float
        }

    İpucu:
    - from sklearn.metrics import precision_recall_curve
    - y_scores = pipeline.predict_proba(X_test)[:, 1]
    - precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
    - Önemli: precision_recall_curve, recall artan threshold ile DÜŞER
      şeklinde sırasız döner. recall >= target_recall şartını sağlayan
      indeksler arasından precision'ı en yüksek olanı seç.
    - thresholds dizisi precision/recall'dan 1 eleman kısa olur (son
      eleman threshold=∞ için, recall=0, precision=1) — dikkat et.
    """
    y_scores = pipeline.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_scores)

    precisions = precision[:-1]
    recalls = recall[:-1]

    valid_indices = np.where(recalls >= target_recall)[0]
    if len(valid_indices) > 0:
        best_idx = valid_indices[np.argmax(precisions[valid_indices])]
    else:
        best_idx = int(np.argmax(recalls))

    return {
        'threshold': float(thresholds[best_idx]),
        'recall_achieved': float(recalls[best_idx]),
        'precision_at_threshold': float(precisions[best_idx]),
    }


# 11. Özel threshold'da değerlendirme
def evaluate_at_threshold(pipeline, X_test, y_test, threshold):
    """
    Default 0.5 yerine kendi seçtiğin threshold ile metrikleri hesapla.

    Args:
        pipeline: eğitilmiş pipeline
        X_test, y_test: test seti
        threshold: kullanılacak karar eşiği

    Returns:
        dict: {
            'accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'
        }

    İpucu:
    - y_proba = pipeline.predict_proba(X_test)[:, 1]
    - y_pred = (y_proba >= threshold).astype(int)
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
    }


# 12. Farklı threshold'ları karşılaştır
def compare_thresholds(pipeline, X_test, y_test, thresholds=[0.3, 0.4, 0.5, 0.6, 0.7]):
    """
    Verilen her threshold için precision/recall/f1 hesapla.

    Returns:
        list of dict: her eleman:
            {
                'threshold': float,
                'precision': float,
                'recall': float,
                'f1': float,
            }
        Sıralama: thresholds parametresindeki sırada.

    İpucu: evaluate_at_threshold'u her threshold için çağırabilirsin.
    """
    results = []
    for threshold in thresholds:
        metrics = evaluate_at_threshold(pipeline, X_test, y_test, threshold)
        results.append({
            'threshold': float(threshold),
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
        })
    return results


# 13. Tek hasta için tahmin + risk seviyesi
def predict_patient(pipeline, patient_features, threshold=0.5):
    """
    Tek bir hasta için tahmin yap ve risk seviyesini sınıflandır.

    Args:
        pipeline: eğitilmiş pipeline
        patient_features: tek hasta verisi (dict {col: val} VEYA 1D array/list,
                          8 feature — Outcome dışındaki sütunlar sıralı)
        threshold: karar eşiği (default 0.5)

    Returns:
        dict: {
            'predicted': 0 veya 1 (int),
            'probability': float (pozitif sınıf olasılığı),
            'risk_level': str ('low' / 'medium' / 'high')
        }
        Risk seviyeleri:
            - probability < 0.3 → 'low'
            - 0.3 <= probability < 0.6 → 'medium'
            - probability >= 0.6 → 'high'

    İpucu:
    - patient_features dict ise → pd.DataFrame([patient_features])
    - list/array ise → np.array(patient_features).reshape(1, -1)
    - proba = pipeline.predict_proba(X_new)[0, 1]
    """
    if isinstance(patient_features, dict):
        X_new = pd.DataFrame([patient_features])
    else:
        X_new = np.array(patient_features).reshape(1, -1)

    proba = float(pipeline.predict_proba(X_new)[0, 1])
    predicted = int(proba >= threshold)

    if proba < 0.3:
        risk_level = 'low'
    elif proba < 0.6:
        risk_level = 'medium'
    else:
        risk_level = 'high'

    return {
        'predicted': predicted,
        'probability': proba,
        'risk_level': risk_level,
    }


# 14. Cross-validation — recall odaklı
def cross_validate_model(pipeline, X, y, cv=5):
    """
    Pipeline'ı cross-validation ile değerlendir — accuracy değil, RECALL
    kullan (medikal problem için kritik metrik).

    Returns:
        dict: {
            'mean_recall': float,
            'std_recall': float,
            'scores': list (her fold'un recall skoru)
        }

    İpucu:
    - from sklearn.model_selection import cross_val_score
    - scores = cross_val_score(pipeline, X, y, cv=cv, scoring='recall')
    - mean = scores.mean(), std = scores.std()
    - scores.tolist() ile listeye çevir
    """
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='recall')
    return {
        'mean_recall': float(scores.mean()),
        'std_recall': float(scores.std()),
        'scores': scores.tolist(),
    }


# 15. Tüm pipeline'ı uçtan uca çalıştır
def run_pipeline():
    """
    Yukarıdaki fonksiyonları birleştirip tam akışı çalıştır:
    1. Veri yükle
    2. Sentinel 0'ları temizle + median ile doldur
    3. Train/test böl
    4. find_best_k ile en iyi k'yı bul
    5. En iyi k ile pipeline kur, eğit
    6. Default threshold'da değerlendir
    7. find_threshold_for_recall ile recall=0.85 için eşik bul
    8. O eşikte yeniden değerlendir
    9. Örnek bir hasta için predict_patient çağır

    Returns:
        dict: {
            'best_k': int,
            'test_accuracy_default': float (threshold=0.5'te),
            'test_recall_default': float (threshold=0.5'te),
            'test_recall_optimized': float (yeni threshold'da, >= 0.85),
            'optimized_threshold': float,
            'sample_prediction': dict (predict_patient çıktısı),
        }
    """
    df = load_diabetes_data()
    df_clean = impute_missing(clean_sentinel_zeros(df))
    X_train, X_test, y_train, y_test = split_data(df_clean)

    best_k = find_best_k(X_train, y_train)['best_k']
    pipeline = build_knn_pipeline(k=best_k)
    pipeline = train_model(pipeline, X_train, y_train)

    default_metrics = evaluate_model(pipeline, X_test, y_test)
    optimized_threshold = find_threshold_for_recall(
        pipeline, X_test, y_test, target_recall=0.85
    )['threshold']
    optimized_metrics = evaluate_at_threshold(
        pipeline, X_test, y_test, optimized_threshold
    )

    sample_patient = {
        'Pregnancies': 2,
        'Glucose': 148,
        'BloodPressure': 72,
        'SkinThickness': 35,
        'Insulin': 125,
        'BMI': 33.6,
        'DiabetesPedigreeFunction': 0.627,
        'Age': 50,
    }
    sample_prediction = predict_patient(
        pipeline, sample_patient, threshold=optimized_threshold
    )

    return {
        'best_k': int(best_k),
        'test_accuracy_default': default_metrics['accuracy'],
        'test_recall_default': default_metrics['recall'],
        'test_recall_optimized': optimized_metrics['recall'],
        'optimized_threshold': optimized_threshold,
        'sample_prediction': sample_prediction,
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("📊 Pipeline Sonuçları:")
    print(f"  Best k             : {result['best_k']}")
    print(f"  Accuracy (default) : {result['test_accuracy_default']:.2%}")
    print(f"  Recall (default)   : {result['test_recall_default']:.2%}")
    print(f"  Recall (optimized) : {result['test_recall_optimized']:.2%}")
    print(f"  Threshold          : {result['optimized_threshold']:.3f}")
    print(f"  Sample prediction  : {result['sample_prediction']}")
    