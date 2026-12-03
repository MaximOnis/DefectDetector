"""Навчання: чи має фігура дірки. Запуск:  python train_model.py
Потрібен Data_loader.py поруч. Модель зберігається у model.joblib.
"""
import joblib
import numpy as np
import json
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import Data_loader as dl

X, y, img_id = dl.load_dataset()
print(f"\nФігур усього: {len(y)}  (з дірками: {int(y.sum())}, чистих: {int((1 - y).sum())})")

def new_model():
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(16,), activation="logistic",
                                       solver="lbfgs", max_iter=2000, random_state=0))

# Оцінка без витоку даних: фігури одного зображення ніколи не потрапляють і в навчання, і в тест
n_img = len(np.unique(img_id))
folds = min(5, n_img)
pred = cross_val_predict(new_model(), X, y, groups=img_id, cv=GroupKFold(n_splits=folds))

model_name = "fourth_model.joblib"

metrics = {
    "accuracy": accuracy_score(y, pred),
    "precision": precision_score(y, pred, zero_division=0),
    "recall": recall_score(y, pred, zero_division=0),
    "f1": f1_score(y, pred, zero_division=0)
}

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
metrics_name = os.path.splitext(model_name)[0] + "_metrics.json"
metrics_path = os.path.join(base_dir, metrics_name)

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("Метрики збережено")

print(f"\nПеревірка на зображеннях, яких мережа не бачила ({folds} частин за зображеннями):")
print(confusion_matrix(y, pred), " # [[TN FP] [FN TP]]")
print(classification_report(y, pred, digits=3, zero_division=0))

model = new_model().fit(X, y)     # фінальна модель - на всіх даних

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), model_name)
joblib.dump(model, MODEL_PATH)
print(MODEL_PATH)
print(f"модель збережено: {model_name}")
