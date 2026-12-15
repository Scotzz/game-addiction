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

        dependent_count = int(df['addiction_binary'].sum())
        independent_count = len(df) - dependent_count
        st.info(
            f"**Что видно:** из {len(df)} игроков зависимость есть у "
            f"{dependent_count} человек ({df['addiction_binary'].mean():.1%}). "
            f"Остальные {independent_count} игроков зависимости не имеют."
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
            f"**Что видно:** в среднем зависимые игроки проводят за играми "
            f"{mean_yes:.1f} ч в день, а независимые — {mean_no:.1f} ч."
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
            f"**Что видно:** зависимые игроки спят в среднем {sleep_yes:.1f} ч, "
            f"а независимые — {sleep_no:.1f} ч."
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
            f"**Что видно:** средний уровень стресса у зависимых — {stress_yes:.1f}, "
            f"у независимых — {stress_no:.1f}."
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

    feature_names_ru = {
        'daily_playtime_hours': 'часы игры',
        'sleep_hours': 'сон',
        'stress_score': 'стресс',
        'self_control_score': 'самоконтроль',
        'loneliness_score': 'одиночество',
        'dopamine_dependency_index': 'влечение к игре',
        'impulsiveness_score': 'импульсивность',
        'anxiety_level': 'тревожность',
        'depression_indicator': 'подавленность',
        'social_interaction_hours': 'живое общение',
        'screen_time_total_hours': 'время у экрана',
    }
    target_corr = corr['addiction_binary'].drop('addiction_binary')
    top_corr = target_corr.reindex(target_corr.abs().sort_values(ascending=False).index).head(4)
    top_text = ', '.join(
        f"{feature_names_ru.get(name, name)} ({value:.2f})"
        for name, value in top_corr.items()
    )
    st.info(
        f"**Что видно:** сильнее всего с зависимостью связаны: {top_text}."
    )


# Вкладка 2: предсказание
with tab2:

    st.subheader("Основные вопросы")
    st.caption("Ответьте на пять простых вопросов. Дополнительные вопросы можно не заполнять.")

    # Основные признаки
    age = st.number_input("Сколько вам лет?", 10, 80, 25, step=1)
    daily_playtime = st.number_input("Сколько часов в день вы играете?", 0.0, 24.0, 4.0, step=0.5)
    sleep_hours = st.number_input("Сколько часов в день вы спите?", 0.0, 12.0, 7.0, step=0.5)
    stress_score = st.slider(
        "Насколько сильный у вас стресс?", 0.0, 10.0, 5.0, step=0.5,
        help="0 — стресса нет, 10 — очень сильный стресс",
    )
    self_control = st.slider(
        "Насколько хорошо вы себя контролируете?", 0.0, 10.0, 5.0, step=0.5,
        help="0 — совсем не контролирую, 10 — полностью контролирую",
    )

    # Дополнительные параметры
    with st.expander("Дополнительные вопросы (можно не заполнять)"):
        st.caption("Если не знаете, что выбрать, оставьте значения по умолчанию.")
        years_gaming = st.number_input("Сколько лет вы уже играете?", 0, 50, 5, step=1)
        weekly_sessions = st.number_input("Сколько раз в неделю вы играете?", 0, 50, 10, step=1)
        loneliness = st.slider(
            "Насколько вы чувствуете себя одиноко?", 0.0, 10.0, 5.0, step=0.5,
            help="0 — не чувствую себя одиноко, 10 — чувствую себя очень одиноко",
        )
        dopamine = st.slider(
            "Трудно ли вам остановиться, когда вы начинаете играть?", 0.0, 10.0, 5.0, step=0.5,
            help="0 — легко остановиться, 10 — очень трудно остановиться",
        )
        impulsiveness = st.slider(
            "Часто ли вы действуете не подумав?", 0.0, 10.0, 5.0, step=0.5,
            help="0 — сначала думаю, потом делаю, 10 — почти всегда действую не подумав",
        )
        anxiety = st.slider(
            "Как часто вы чувствуете тревогу?", 0.0, 10.0, 5.0, step=0.5,
            help="0 — почти никогда, 10 — почти постоянно",
        )
        depression = st.slider(
            "Как часто вы чувствуете подавленность?", 0.0, 10.0, 5.0, step=0.5,
            help="0 — почти никогда, 10 — почти постоянно",
        )
        emotional_stability = st.slider(
            "Насколько вы спокойны и устойчивы эмоционально?", 0.0, 10.0, 5.0, step=0.5,
            help="0 — легко выхожу из себя, 10 — сохраняю спокойствие",
        )
        social_hours = st.number_input("Сколько часов в день вы общаетесь с людьми вживую?", 0.0, 24.0, 3.0, step=0.5)

        # Категориальные признаки
        gender_options = {
            'Male': 'Мужской',
            'Female': 'Женский',
            'Non-binary': 'Небинарный',
            'Prefer not to say': 'Не хочу указывать',
        }
        occupation_options = {
            'Employed': 'Работаю',
            'Student': 'Учусь',
            'Freelancer': 'Фрилансер',
            'Unemployed': 'Не работаю',
            'Streamer/Content Creator': 'Стример или автор контента',
        }
        income_options = {
            'Low': 'Низкий',
            'Lower-Middle': 'Ниже среднего',
            'Middle': 'Средний',
            'Upper-Middle': 'Выше среднего',
            'High': 'Высокий',
        }
        genre_options = {
            'Sandbox': 'Песочница',
            'RPG': 'Ролевые игры',
            'Strategy': 'Стратегии',
            'Horror': 'Хоррор',
            'MOBA': 'MOBA',
            'Other': 'Другой',
        }
        platform_options = {
            'PC': 'Компьютер',
            'Mobile': 'Телефон',
            'PC+Mobile': 'Компьютер и телефон',
            'Console': 'Консоль',
            'PC+Console': 'Компьютер и консоль',
        }
        device_options = {
            'Laptop': 'Ноутбук',
            'Mixed': 'Разные устройства',
            'High-end PC': 'Мощный компьютер',
            'Mobile': 'Телефон',
            'Console': 'Консоль',
            'Mid-range PC': 'Компьютер средней мощности',
        }

        gender = st.selectbox("Ваш пол", list(gender_options), format_func=gender_options.get)
        occupation = st.selectbox("Чем вы занимаетесь?", list(occupation_options), format_func=occupation_options.get)
        income_level = st.selectbox("Какой у вас уровень дохода?", list(income_options), format_func=income_options.get)
        preferred_genre = st.selectbox("Какой жанр игр вам нравится больше всего?", list(genre_options), format_func=genre_options.get)
        platform = st.selectbox("На чём вы играете?", list(platform_options), format_func=platform_options.get)
        device_type = st.selectbox("Какое у вас устройство?", list(device_options), format_func=device_options.get)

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