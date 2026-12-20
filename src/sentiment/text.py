"""Нормализация текста отзывов.

Модуль намеренно не зависит от pandas и mlflow: он используется и при обучении,
и внутри инференс-сервиса (в составе сохранённого sklearn-пайплайна), поэтому
препроцессинг при обучении и при обслуживании запросов один и тот же.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from sklearn.base import BaseEstimator, TransformerMixin

# В исходных данных встречаются «буквальные» последовательности \r\n (обратный слэш + буква),
# а не настоящие переводы строк.
_LITERAL_BREAKS = re.compile(r"(?:\\r|\\n|\\t)+")
_WHITESPACE = re.compile(r"\s+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")
_REPEATS_3PLUS = re.compile(r"(.)\1{2,}")
_REPEATS_2PLUS = re.compile(r"(.)\1+")
_NON_WORD = re.compile(r"[^\w]+")


def light_clean(text: str) -> str:
    """Версия данных v1: только техническая чистка (переводы строк и пробелы)."""
    text = _LITERAL_BREAKS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Версия данных v2: расширенная нормализация.

    Шаги: техническая чистка, нижний регистр, ё->е, ссылки -> ``url``, числа -> ``num``,
    схлопывание повторов символов (``оооочень`` -> ``оочень``, ``!!!!`` -> ``!!``).
    Функция идемпотентна: ``normalize_text(normalize_text(x)) == normalize_text(x)``.
    """
    text = light_clean(text).lower().replace("ё", "е")
    text = _URL.sub(" url ", text)
    text = _DIGITS.sub(" num ", text)
    text = _REPEATS_3PLUS.sub(r"\1\1", text)
    return _WHITESPACE.sub(" ", text).strip()


def dedup_key(text: str) -> str:
    """Ключ для поиска дубликатов и для детерминированного разбиения на выборки.

    Не зависит от версии данных: пунктуация, регистр и повторы символов игнорируются.
    """
    text = normalize_text(text)
    text = _REPEATS_2PLUS.sub(r"\1", text)
    return _WHITESPACE.sub(" ", _NON_WORD.sub(" ", text)).strip()


NORMALIZERS: dict[str, Callable[[str], str]] = {
    "v1": light_clean,
    "v2": normalize_text,
}


def get_normalizer(version: str) -> Callable[[str], str]:
    try:
        return NORMALIZERS[version]
    except KeyError:
        known = ", ".join(sorted(NORMALIZERS))
        raise ValueError(
            f"Неизвестная версия препроцессинга {version!r}. Доступны: {known}"
        ) from None


class TextNormalizer(BaseEstimator, TransformerMixin):
    """Первый шаг итогового пайплайна: сырой текст -> нормализованный текст."""

    def __init__(self, version: str = "v2"):
        self.version = version

    def fit(self, X: Iterable[str], y=None):  # noqa: N803 (соглашение sklearn)
        get_normalizer(self.version)
        return self

    def transform(self, X: Iterable[str]) -> list[str]:  # noqa: N803
        func = get_normalizer(self.version)
        return [func(str(item)) for item in X]
