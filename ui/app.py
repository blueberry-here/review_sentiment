"""Веб-интерфейс (Streamlit). Не содержит модели: все предсказания идут через HTTP-API.

Запуск:  API_URL=http://localhost:8000 streamlit run ui/app.py
"""

from __future__ import annotations

import os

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

text = st.text_area("Текст отзыва", height=150, placeholder="Платье село идеально, ткань приятная!")
if st.button("Определить тональность", type="primary"):
    try:
        response = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=10)
    except requests.RequestException as exc:
        st.error(f"Не удалось связаться с API: {exc}")
    else:
        body = response.json()
        if response.status_code == 200:
            st.subheader(f"{ICONS.get(body['label'], '')} {body['label']}")
            st.bar_chart(body["probabilities"])
            st.caption(f"Версия модели: {body['model_version']}")
        elif response.status_code == 422:
            st.warning("Некорректный ввод: " + "; ".join(d["message"] for d in body["detail"]))
        else:
            st.error(f"Ошибка сервиса ({response.status_code}): {body}")
