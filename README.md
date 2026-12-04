# Gaming Addiction Predictor

Streamlit-приложение для анализа игровых привычек и предсказания риска игровой зависимости.

## Локальный запуск

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Приложение откроется по адресу http://localhost:8501

Альтернатива (запуск напрямую):
```bash
streamlit run app/main.py
```

## Структура

```
app/main.py                         — код Streamlit-приложения
streamlit_app.py                    — точка входа для деплоя
data/gaming_addiction_processed.csv — обработанные данные
artifacts/*.pkl                     — обученная модель и scaler
models/train_models.py              — скрипт обучения модели
notebooks/analysis.ipynb            — EDA и предобработка
requirements.txt                    — зависимости
.streamlit/config.toml              — конфигурация сервера и темы
```

## Деплой на Streamlit Community Cloud

1. Залейте репозиторий на GitHub (все файлы проекта, включая `data/` и `artifacts/`).
2. Зайдите на https://share.streamlit.io и авторизуйтесь через GitHub.
3. **New app** → выберите репозиторий, ветку `main`, Main file path: `streamlit_app.py`.
4. Нажмите **Deploy**.

> `requirements.txt` и `.streamlit/config.toml` подхватятся автоматически.
> Убедитесь, что папки `data/` и `artifacts/` попали в репозиторий — без них приложение не запустится.
