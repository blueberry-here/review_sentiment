"""Веб-интерфейс (Streamlit). Не содержит модели: все предсказания идут через HTTP-API.

Запуск:  API_URL=http://localhost:8000 streamlit run ui/app.py
"""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
ICONS = {"negative": "😠", "neutral": "😐", "positive": "😊"}

st.set_page_config(page_title="Тональность отзывов", page_icon="🛍️")
st.title("🛍️ Тональность отзывов")
st.caption(f"Интерфейс обращается к API: {API_URL}")

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    st.sidebar.success(f"API доступен\n\nМодель: `{health.get('model_version')}`")
except (requests.RequestException, ValueError):
    st.sidebar.error("API недоступен. Запустите сервис (docker compose up --build).")

text = st.text_area(
    "Текст отзыва",
    height=150,
    placeholder="Платье село идеально, ткань приятная!",
)
if st.button("Определить тональность", type="primary"):
    try:
        response = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=10)
    except requests.RequestException as exc:
        st.error(f"Не удалось связаться с API: {exc}")
    else:
        body = response.json()
        if response.status_code == 200:
            st.subheader(f"{ICONS.get(body['label'], '')} {body['label']}")

            df = pd.DataFrame(
                {
                    "Класс": list(body["probabilities"].keys()),
                    "Вероятность": list(body["probabilities"].values()),
                }
            )

            max_prob = float(df["Вероятность"].max())
            # Верхняя граница с запасом под подпись, но не более 1.0
            y_max = min(1.0, max_prob + 0.05)

            bars = (
                alt.Chart(df)
                .mark_bar(color="#7cc4fa")
                .encode(
                    x=alt.X(
                        "Класс:N",
                        axis=alt.Axis(
                            labelAngle=0,
                            title=None,
                        ),
                        sort=["negative", "neutral", "positive"],
                    ),
                    y=alt.Y(
                        "Вероятность:Q",
                        scale=alt.Scale(domain=[0, y_max], nice=False),
                        axis=alt.Axis(
                            format=".2f",
                            title=None,
                            labelPadding=8,
                            grid=True,
                            tickCount=6,  # примерно 6 делений, шаг подберётся сам (например 0.05/0.1)
                        ),
                    ),
                    tooltip=[
                        "Класс",
                        alt.Tooltip("Вероятность:Q", format=".3f"),
                    ],
                )
            )

            text_labels = bars.mark_text(
                align="center",
                baseline="bottom",
                dy=-5,
                color="white",
                fontSize=14,
            ).encode(text=alt.Text("Вероятность:Q", format=".2f"))

            chart = (bars + text_labels).properties(
                height=350,
                padding={"left": 10, "right": 10, "top": 10, "bottom": 10},
            )

            st.altair_chart(chart, use_container_width=True)
            st.caption(f"Версия модели: {body['model_version']}")
        elif response.status_code == 422:
            st.warning(
                "Некорректный ввод: "
                + "; ".join(d["message"] for d in body["detail"])
            )
        else:
            st.error(f"Ошибка сервиса ({response.status_code}): {body}")