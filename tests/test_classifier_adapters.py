import pytest

from basa_evals.downstream.base import ClassifierAdapter
from basa_evals.downstream.mock import MockSentimentClassifier
from basa_evals.downstream.registry import ClassifierRegistry


def test_mock_sentiment_classifier_behavior() -> None:
    clf = MockSentimentClassifier()
    assert isinstance(clf, ClassifierAdapter)
    assert clf.classifier_id == "mock-sentiment"
    assert clf.task == "sentiment"
    assert clf.classes == ["positive", "neutral", "negative"]

    # Raw slang/elongated vs normalized
    assert clf.predict("pelayanan sangat ramah dan memuaskan") == "positive"
    assert clf.predict("produk jelek dan rusak parah") == "negative"
    assert clf.predict("hari ini saya pergi ke kantor") == "neutral"

    # Batch prediction
    preds = clf.predict_batch(["bagus sekali", "jelek", "biasa saja"])
    assert preds == ["positive", "negative", "neutral"]


def test_hf_sentiment_classifier_import_guard() -> None:
    from basa_evals.downstream.hf import HuggingFaceSentimentClassifier

    try:
        import transformers  # type: ignore[import-not-found]  # noqa: F401

        has_hf = True
    except ImportError:
        has_hf = False

    if not has_hf:
        with pytest.raises(ImportError) as exc_info:
            HuggingFaceSentimentClassifier(
                "indobert-smsa",
                model_name="ayameRushia/bert-base-indonesian-1.5G-sentiment-analysis-smsa",
            )
        assert "pip install" in str(exc_info.value) or "downstream" in str(exc_info.value)


def test_classifier_registry() -> None:
    registry = ClassifierRegistry()
    registry.register_defaults()
    available = registry.list_available()
    assert "mock-sentiment" in available
    assert "indobert-smsa" in available
    assert "roberta-smsa" in available

    clf = registry.get("mock-sentiment")
    assert clf.classifier_id == "mock-sentiment"


def test_classifier_registry_models(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, str]] = []

    class DummyHF:
        classes = ["positive", "neutral", "negative"]
        task = "sentiment"

        def __init__(self, classifier_id: str, model_name: str, **_: object) -> None:
            self.classifier_id = classifier_id
            captured.append((classifier_id, model_name))

        def predict(self, text: str) -> str:
            return "neutral"

        def predict_batch(self, texts: list[str]) -> list[str]:
            return ["neutral" for _ in texts]

    import basa_evals.downstream.hf as hf_mod

    monkeypatch.setattr(hf_mod, "HuggingFaceSentimentClassifier", DummyHF)
    registry = ClassifierRegistry()
    registry.register_defaults()

    assert set(registry.list_available()) >= {
        "mock-sentiment",
        "indobert-smsa",
        "hf-smsa",
        "roberta-smsa",
    }
    registry.get("indobert-smsa")
    registry.get("hf-smsa")
    registry.get("roberta-smsa")
    assert captured == [
        ("indobert-smsa", "ayameRushia/bert-base-indonesian-1.5G-sentiment-analysis-smsa"),
        ("indobert-smsa", "ayameRushia/bert-base-indonesian-1.5G-sentiment-analysis-smsa"),
        ("roberta-smsa", "w11wo/indonesian-roberta-base-sentiment-classifier"),
    ]
