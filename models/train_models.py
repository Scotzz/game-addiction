import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


# Папка, где лежит этот скрипт (models)
script_dir = os.path.dirname(os.path.abspath(__file__))

# Путь к обработанным данным
data_path = os.path.join(script_dir, '..', 'data', 'gaming_addiction_processed.csv')


# 1. Загрузка
df = pd.read_csv(data_path)

# 2. Признаки и target
# X — все признаки (возраст, часы игры, сон, стресс и т.д.)
# y — целевая переменная (0 = нет зависимости, 1 = есть)

X = df.drop(columns=['addiction_binary'])
y = df['addiction_binary']

# 3. Разделение на train и test
# test_size=0.2 — 80% данных идёт на обучение, 20% на проверку
# random_state=42 — фиксирует случайность
# stratify=y — сохраняет пропорцию классов (208 против 42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Масштабирование
# Приводим все числа к одному масштабу
# fit_transform — обучаем scaler на train
# transform — применяем тот же scaler к test

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Модели
# Logistic Regression — линейная модель, базовая точка отсчёта
# Decision Tree — дерево решений, правила "если... то..."
# Random Forest — ансамбль деревьев, устойчив к переобучению
# Gradient Boosting — последовательно исправляет ошибки предыдущих деревьев
# class_weight='balanced' — учитывает дисбаланс классов

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
}

# 6. Обучение и оценка
# Для каждой модели:
#   fit — обучение на train
#   predict — предсказание классов (0 или 1)
#   predict_proba — вероятность класса 1, берём вторую колонку [:, 1]

results = []
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    probs = model.predict_proba(X_test_scaled)[:, 1]

    # Accuracy — доля правильных ответов (обманчива при дисбалансе)
    # F1 — баланс между точностью и полнотой (главная метрика при дисбалансе)
    # ROC-AUC — насколько хорошо модель разделяет два класса

    results.append({
        'Model': name,
        'Accuracy': round(accuracy_score(y_test, preds), 3),
        'F1': round(f1_score(y_test, preds), 3),
        'ROC-AUC': round(roc_auc_score(y_test, probs), 3),
    })

results_df = pd.DataFrame(results).sort_values('F1', ascending=False).reset_index(drop=True)
print(results_df)

# 7. Сохранение лучшей модели
# Автоматически выбираем лучшую по F1

best_name = results_df.iloc[0]['Model']
print(f"\nЛучшая модель по F1: {best_name}")

best_model = models[best_name]
best_model.fit(X_train_scaled, y_train)

# Сохраняем два объекта:
# Модель — чтобы делать предсказания без переобучения
# Scaler — чтобы масштабировать новые данные так же, как обучающие

artifacts_dir = os.path.join(script_dir, '..', 'artifacts')
os.makedirs(artifacts_dir, exist_ok=True)

joblib.dump(best_model, os.path.join(artifacts_dir, 'gaming_addiction_model.pkl'))
joblib.dump(scaler, os.path.join(artifacts_dir, 'scaler.pkl'))

print("Модель и scaler сохранены в artifacts/")