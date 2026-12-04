"""Точка входа для Streamlit Cloud / локального запуска.

Запуск: streamlit run streamlit_app.py
"""

import os
import sys

# Добавляем папку app в путь импорта, чтобы main.py мог использовать Relative imports
app_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
sys.path.insert(0, app_dir)

# Sam app module; main.py использует __file__ для путей к data/ и artifacts/,
# поэтому он работает и при запуске отсюда
import main  # noqa: E402,F401
