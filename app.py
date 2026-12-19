
import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Airbnb Prediction Monitor",
    page_icon="🏠",
    layout="wide"
)

st.title("Анализ предсказаний стоимости Airbnb")
st.write(
    "Загрузка и сравнение результатов прогнозирования стоимости жилья."
)

PREDICTION_COLUMNS = [
    "predictions",
    "prediction",
    "predicted_price",
    "price_prediction",
    "y_pred"
]


def load_csv(uploaded_file):
    """Загружает CSV-файл."""
    try:
        return pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Ошибка чтения файла: {error}")
        return None


def find_prediction_column(df):
    """Ищет стандартное название столбца с предсказаниями."""
    for column in PREDICTION_COLUMNS:
        if column in df.columns:
            return column
    return None


def prepare_predictions(df, column):
    """Оставляет только корректные числовые предсказания."""
    predictions = pd.to_numeric(df[column], errors="coerce")
    predictions = predictions.dropna()

    return predictions


def calculate_statistics(predictions):
    """Рассчитывает статистики предсказаний."""
    return {
        "Количество объектов": predictions.count(),
        "Среднее": predictions.mean(),
        "Медиана": predictions.median(),
        "Стандартное отклонение": predictions.std(),
        "Минимум": predictions.min(),
        "Максимум": predictions.max(),
        "25-й процентиль": predictions.quantile(0.25),
        "75-й процентиль": predictions.quantile(0.75)
    }


def show_statistics(name, predictions):
    """Отображает основные показатели."""
    st.subheader(name)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Количество объектов", f"{len(predictions):,}")
    col2.metric("Среднее", f"{predictions.mean():,.2f}")
    col3.metric("Медиана", f"{predictions.median():,.2f}")
    col4.metric("Стандартное отклонение", f"{predictions.std():,.2f}")

    stats = pd.DataFrame(
        calculate_statistics(predictions).items(),
        columns=["Показатель", "Значение"]
    )

    st.dataframe(stats, use_container_width=True, hide_index=True)


def show_histogram(baseline, new):
    """Строит гистограмму распределения предсказаний."""
    fig, ax = plt.subplots(figsize=(10, 5))

    if baseline is not None:
        ax.hist(
            baseline,
            bins=30,
            alpha=0.55,
            label="Базовая выборка"
        )

    if new is not None:
        ax.hist(
            new,
            bins=30,
            alpha=0.55,
            label="Новая выборка"
        )

    ax.set_title("Распределение предсказанной стоимости")
    ax.set_xlabel("Предсказанная стоимость")
    ax.set_ylabel("Количество объектов")
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)


def show_boxplot(baseline, new):
    """Сравнивает распределения с помощью boxplot."""
    fig, ax = plt.subplots(figsize=(9, 5))

    data = []
    labels = []

    if baseline is not None:
        data.append(baseline)
        labels.append("Базовая выборка")

    if new is not None:
        data.append(new)
        labels.append("Новая выборка")

    ax.boxplot(data, tick_labels=labels)

    ax.set_title("Сравнение распределений предсказаний")
    ax.set_ylabel("Предсказанная стоимость")
    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)



st.header("1. Загрузка данных")

col1, col2 = st.columns(2)

with col1:
    baseline_file = st.file_uploader(
        "Базовая выборка CSV",
        type=["csv"],
        key="baseline"
    )

with col2:
    new_file = st.file_uploader(
        "Новая выборка CSV",
        type=["csv"],
        key="new"
    )


baseline_predictions = None
new_predictions = None


# Обработка базовой выборки
if baseline_file is not None:
    baseline_df = load_csv(baseline_file)

    if baseline_df is not None:
        st.subheader("Базовая выборка")
        st.dataframe(baseline_df.head(), use_container_width=True)

        column = find_prediction_column(baseline_df)

        if column is None:
            st.warning(
                "Не найден стандартный столбец предсказаний. "
                "Выберите его вручную."
            )
            column = st.selectbox(
                "Столбец с предсказаниями (базовая выборка)",
                baseline_df.columns,
                key="baseline_column"
            )

        baseline_predictions = prepare_predictions(
            baseline_df,
            column
        )

        if baseline_predictions.empty:
            st.error("В базовой выборке нет корректных числовых предсказаний.")
            baseline_predictions = None


# Обработка новой выборки
if new_file is not None:
    new_df = load_csv(new_file)

    if new_df is not None:
        st.subheader("Новая выборка")
        st.dataframe(new_df.head(), use_container_width=True)

        column = find_prediction_column(new_df)

        if column is None:
            st.warning(
                "Не найден стандартный столбец предсказаний. "
                "Выберите его вручную."
            )
            column = st.selectbox(
                "Столбец с предсказаниями (новая выборка)",
                new_df.columns,
                key="new_column"
            )

        new_predictions = prepare_predictions(
            new_df,
            column
        )

        if new_predictions.empty:
            st.error("В новой выборке нет корректных числовых предсказаний.")
            new_predictions = None


# Статистика
if baseline_predictions is not None or new_predictions is not None:

    st.header("2. Статистика предсказаний")

    if baseline_predictions is not None:
        show_statistics("Базовая выборка", baseline_predictions)

    if new_predictions is not None:
        show_statistics("Новая выборка", new_predictions)


# Визуализации
if baseline_predictions is not None or new_predictions is not None:

    st.header("3. Визуализация")

    show_histogram(
        baseline_predictions,
        new_predictions
    )

    show_boxplot(
        baseline_predictions,
        new_predictions
    )


# Сравнение выборок
if baseline_predictions is not None and new_predictions is not None:

    st.header("4. Сравнение базовой и новой выборок")

    baseline_mean = baseline_predictions.mean()
    new_mean = new_predictions.mean()

    mean_difference = new_mean - baseline_mean

    if baseline_mean != 0:
        relative_difference = (
            mean_difference / abs(baseline_mean)
        ) * 100
    else:
        relative_difference = None

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Среднее базовой выборки",
        f"{baseline_mean:,.2f}"
    )

    col2.metric(
        "Среднее новой выборки",
        f"{new_mean:,.2f}",
        delta=f"{mean_difference:+,.2f}"
    )

    if relative_difference is not None:
        col3.metric(
            "Изменение среднего",
            f"{relative_difference:+.2f}%"
        )
    else:
        col3.metric(
            "Изменение среднего",
            "Н/Д"
        )

    comparison = pd.DataFrame({
        "Показатель": [
            "Количество объектов",
            "Среднее",
            "Медиана",
            "Стандартное отклонение",
            "Минимум",
            "Максимум"
        ],
        "Базовая выборка": [
            len(baseline_predictions),
            baseline_predictions.mean(),
            baseline_predictions.median(),
            baseline_predictions.std(),
            baseline_predictions.min(),
            baseline_predictions.max()
        ],
        "Новая выборка": [
            len(new_predictions),
            new_predictions.mean(),
            new_predictions.median(),
            new_predictions.std(),
            new_predictions.min(),
            new_predictions.max()
        ]
    })

    st.subheader("Сводная таблица сравнения")
    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


st.divider()

st.caption(
    "Airbnb ML Project | Streamlit Prediction Analysis"
)
