import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

app_dir = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(app_dir, '..', 'artifacts', 'gaming_addiction_model.pkl'))
scaler = joblib.load(os.path.join(app_dir, '..', 'artifacts', 'scaler.pkl'))
df = pd.read_csv(os.path.join(app_dir, '..', 'data', 'gaming_addiction_processed.csv'))

model_columns = df.drop(columns=['addiction_binary']).columns.tolist()

st.set_page_config(page_title="Gaming Addiction Predictor", layout="wide")
st.title("Gaming Addiction Predictor")
st.write("Анализ игровых привычек и предсказание риска зависимости.")

tab1, tab2 = st.tabs(["Обзор данных", "Предсказание"])


# Вкладка 1: обзор данных
with tab1:

    # Метрики
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Всего игроков", len(df))
    col2.metric("Средний возраст", f"{df['age'].mean():.0f}")
    col3.metric("Среднее часов игры", f"{df['daily_playtime_hours'].mean():.1f}")
    col4.metric("Доля зависимых", f"{df['addiction_binary'].mean():.1%}")

    st.divider()

    # Первый ряд: круговая и box plot
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Доля зависимых и независимых")
        st.caption("Показывает соотношение игроков с зависимостью и без неё.")

        counts = df['addiction_binary'].value_counts().reset_index()
        counts.columns = ['Зависимость', 'Количество']
        counts['Зависимость'] = counts['Зависимость'].map({0: 'Нет', 1: 'Есть'})

        fig1 = px.pie(counts, values='Количество', names='Зависимость',
                      color='Зависимость',
                      color_discrete_map={'Нет': '#4CAF50', 'Есть': '#E53935'},
                      hole=0.4)
        st.plotly_chart(fig1, width='stretch')

        st.info(
            f"**Вывод:** Из {len(df)} игроков зависимость выявлена у "
            f"{df['addiction_binary'].sum()} человек, что составляет "
            f"{df['addiction_binary'].mean():.1%}. Данные несбалансированы — "
            f"зависимых в 5 раз меньше, чем независимых."
        )

    with col_b:
        st.subheader("Часы игры: зависимые vs независимые")
        st.caption("Сравнивает распределение часов игры в двух группах.")

        fig2 = px.box(df, x='addiction_binary', y='daily_playtime_hours',
                      color='addiction_binary',
                      labels={'addiction_binary': 'Зависимость', 'daily_playtime_hours': 'Часов в день'},
                      color_discrete_map={0: '#4CAF50', 1: '#E53935'})
        fig2.update_xaxes(tickvals=[0, 1], ticktext=['Нет', 'Есть'])
        st.plotly_chart(fig2, width='stretch')

        mean_no = df[df['addiction_binary'] == 0]['daily_playtime_hours'].mean()
        mean_yes = df[df['addiction_binary'] == 1]['daily_playtime_hours'].mean()
        st.info(
            f"**Вывод:** Зависимые игроки проводят за играми в среднем "
            f"{mean_yes:.1f} часов в день, независимые — {mean_no:.1f} часов. "
            f"Разница почти в 2 раза. Это один из главных факторов зависимости."
        )

    # Второй ряд: сон и стресс
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("Сон и зависимость")
        st.caption("Зависимые игроки в среднем спят меньше.")

        fig3 = px.violin(df, x='addiction_binary', y='sleep_hours',
                         color='addiction_binary', box=True,
                         labels={'addiction_binary': 'Зависимость', 'sleep_hours': 'Часов сна'},
                         color_discrete_map={0: '#4CAF50', 1: '#E53935'})
        fig3.update_xaxes(tickvals=[0, 1], ticktext=['Нет', 'Есть'])
        st.plotly_chart(fig3, width='stretch')

        sleep_no = df[df['addiction_binary'] == 0]['sleep_hours'].mean()
        sleep_yes = df[df['addiction_binary'] == 1]['sleep_hours'].mean()
        st.info(
            f"**Вывод:** Зависимые игроки спят в среднем {sleep_yes:.1f} часов, "
            f"независимые — {sleep_no:.1f}. Недостаток сна — типичный признак "
            f"игровой зависимости."
        )

    with col_d:
        st.subheader("Стресс и зависимость")
        st.caption("Связь уровня стресса с наличием зависимости.")

        fig4 = px.histogram(df, x='stress_score', color='addiction_binary',
                            barmode='overlay', nbins=20,
                            labels={'stress_score': 'Уровень стресса', 'addiction_binary': 'Зависимость'},
                            color_discrete_map={0: '#4CAF50', 1: '#E53935'})
        st.plotly_chart(fig4, width='stretch')

        stress_no = df[df['addiction_binary'] == 0]['stress_score'].mean()
        stress_yes = df[df['addiction_binary'] == 1]['stress_score'].mean()
        st.info(
            f"**Вывод:** Средний уровень стресса у зависимых — {stress_yes:.1f}, "
            f"у независимых — {stress_no:.1f}. Стресс связан с игровой "
            f"зависимостью, но связь слабее, чем у часов игры и сна."
        )

    # Матрица корреляции
    st.subheader("Матрица корреляции")
    st.caption(
        "Показывает, какие признаки связаны между собой и с целевой переменной. "
        "Красный цвет — положительная связь, синий — отрицательная."
    )

    key_features = [
        'addiction_binary', 'daily_playtime_hours', 'sleep_hours',
        'stress_score', 'self_control_score', 'loneliness_score',
        'dopamine_dependency_index', 'impulsiveness_score',
        'anxiety_level', 'depression_indicator', 'social_interaction_hours',
        'screen_time_total_hours'
    ]
    corr = df[key_features].corr()

    fig5 = px.imshow(corr, text_auto='.2f', aspect='auto',
                     color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    fig5.update_layout(height=700)
    st.plotly_chart(fig5, width='stretch')

    st.info(
        "**Вывод:** Сильнее всего с зависимостью связаны часы игры (0.52) "
        "и дофаминовая зависимость (0.49). Обратная связь со сном (-0.37) "
        "и самоконтролем (-0.31): чем меньше сна и самоконтроля, тем выше риск."
    )


# Вкладка 2: предсказание
with tab2:

    st.subheader("Основные параметры")

    # Основные признаки
    age = st.number_input("Возраст", 10, 80, 25, step=1)
    daily_playtime = st.number_input("Часов игры в день", 0.0, 24.0, 4.0, step=0.5)
    sleep_hours = st.number_input("Часов сна", 0.0, 12.0, 7.0, step=0.5)
    stress_score = st.slider("Уровень стресса", 0.0, 10.0, 5.0, step=0.5)
    self_control = st.slider("Самоконтроль", 0.0, 10.0, 5.0, step=0.5)

    # Дополнительные параметры
    with st.expander("Дополнительные параметры"):
        years_gaming = st.number_input("Сколько лет играет", 0, 50, 5, step=1)
        weekly_sessions = st.number_input("Игровых сессий в неделю", 0, 50, 10, step=1)
        loneliness = st.slider("Уровень одиночества", 0.0, 10.0, 5.0, step=0.5)
        dopamine = st.slider("Дофаминовая зависимость", 0.0, 10.0, 5.0, step=0.5)
        impulsiveness = st.slider("Импульсивность", 0.0, 10.0, 5.0, step=0.5)
        anxiety = st.slider("Тревожность", 0.0, 10.0, 5.0, step=0.5)
        depression = st.slider("Индикатор депрессии", 0.0, 10.0, 5.0, step=0.5)
        emotional_stability = st.slider("Эмоциональная стабильность", 0.0, 10.0, 5.0, step=0.5)
        social_hours = st.number_input("Часов живого общения в день", 0.0, 24.0, 3.0, step=0.5)

        # Категориальные признаки
        gender = st.selectbox("Пол", ['Male', 'Female', 'Non-binary', 'Prefer not to say'])
        occupation = st.selectbox("Род занятий", ['Employed', 'Student', 'Freelancer', 'Unemployed', 'Streamer/Content Creator'])
        income_level = st.selectbox("Уровень дохода", ['Low', 'Lower-Middle', 'Middle', 'Upper-Middle', 'High'])
        preferred_genre = st.selectbox("Любимый жанр", ['Sandbox', 'RPG', 'Strategy', 'Horror', 'MOBA', 'Other'])
        platform = st.selectbox("Платформа", ['PC', 'Mobile', 'PC+Mobile', 'Console', 'PC+Console'])
        device_type = st.selectbox("Устройство", ['Laptop', 'Mixed', 'High-end PC', 'Mobile', 'Console', 'Mid-range PC'])

    # Кнопка предсказания
    if st.button("Предсказать"):

        # Заполняем все колонки средними значениями
        input_row = {
            col: (df[col].mean() if df[col].dtype != 'object' else df[col].mode()[0])
            for col in model_columns
        }

        # Основные признаки
        input_row['age'] = age
        input_row['daily_playtime_hours'] = daily_playtime
        input_row['sleep_hours'] = sleep_hours
        input_row['stress_score'] = stress_score
        input_row['self_control_score'] = self_control

        # Дополнительные признаки
        input_row['years_gaming'] = years_gaming
        input_row['weekly_play_sessions'] = weekly_sessions
        input_row['loneliness_score'] = loneliness
        input_row['dopamine_dependency_index'] = dopamine
        input_row['impulsiveness_score'] = impulsiveness
        input_row['anxiety_level'] = anxiety
        input_row['depression_indicator'] = depression
        input_row['emotional_stability'] = emotional_stability
        input_row['social_interaction_hours'] = social_hours

        # Сбрасываем One-Hot в 0
        for col in model_columns:
            if any(col.startswith(prefix) for prefix in [
                'gender_', 'occupation_', 'income_level_',
                'preferred_genre_', 'platform_', 'device_type_', 'relationship_status_'
            ]):
                input_row[col] = 0

        # Ставим 1 в нужные One-Hot
        if f'gender_{gender}' in input_row:
            input_row[f'gender_{gender}'] = 1
        if f'occupation_{occupation}' in input_row:
            input_row[f'occupation_{occupation}'] = 1
        if f'preferred_genre_{preferred_genre}' in input_row:
            input_row[f'preferred_genre_{preferred_genre}'] = 1
        if f'platform_{platform}' in input_row:
            input_row[f'platform_{platform}'] = 1
        if f'device_type_{device_type}' in input_row:
            input_row[f'device_type_{device_type}'] = 1

        # Порядковые признаки
        income_map = {'Low': 0, 'Lower-Middle': 1, 'Middle': 2, 'Upper-Middle': 3, 'High': 4}
        input_row['income_level'] = income_map[income_level]

        # Собираем DataFrame
        input_df = pd.DataFrame([input_row])[model_columns]

        # Масштабируем и предсказываем
        input_scaled = scaler.transform(input_df)
        prob = model.predict_proba(input_scaled)[0, 1]

        # Вывод
        st.subheader("Результат")
        st.write(f"Вероятность игровой зависимости: **{prob:.2%}**")
        st.progress(float(prob))

        if prob > 0.7:
            st.error("Высокий риск зависимости. Стоит обратить внимание на режим игры.")
        elif prob > 0.4:
            st.warning("Средний риск. Есть повод задуматься.")
        else:
            st.success("Низкий риск. Всё в порядке.")