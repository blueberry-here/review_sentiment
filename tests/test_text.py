import pytest

from sentiment.text import TextNormalizer, dedup_key, get_normalizer, light_clean, normalize_text


def test_light_clean_removes_literal_breaks_and_extra_spaces():
    assert light_clean("плохо\\r\\nочень   плохо ") == "плохо очень плохо"


def test_light_clean_keeps_case_and_punctuation():
    assert light_clean("УЖАС!!!") == "УЖАС!!!"


def test_normalize_text_main_rules():
    raw = "ОООЧЕНЬ хорошее!!!! Заказ 28.05, ссылка http://a.b/c ёлка"
    assert normalize_text(raw) == "оочень хорошее!! заказ num . num , ссылка url елка"


@pytest.mark.parametrize(
    "text", ["Ужассс!!!!!", "5 штук за 1000р", "ЁЁЁЖИК www.site.ru", "  ", "ok"]
)
def test_normalize_text_is_idempotent(text):
    assert normalize_text(normalize_text(text)) == normalize_text(text)


def test_dedup_key_ignores_case_punctuation_and_repeats():
    assert dedup_key("Хорошо!!!") == dedup_key("хорошо")
    assert dedup_key("  очень   ХОРОШО... ") == dedup_key("очень хорошо")


def test_dedup_key_is_empty_for_non_text():
    assert dedup_key("!!! ??? ...") == ""


def test_text_normalizer_transform_and_version_switch():
    texts = ["Ужас!!!!", "Класс"]
    assert TextNormalizer("v1").fit(texts).transform(texts) == ["Ужас!!!!", "Класс"]
    assert TextNormalizer("v2").fit(texts).transform(texts) == ["ужас!!", "класс"]


def test_unknown_version_raises_clear_error():
    with pytest.raises(ValueError, match="Неизвестная версия"):
        get_normalizer("v99")
