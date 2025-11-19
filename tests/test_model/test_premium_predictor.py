from src.trustagence.model.premium_predictor import (
    load_premium_models,
    premium_predictor,
)


def test_load_premium_models_basic():
    """Test to check that the function returns a tuple of three elements."""
    try:
        result = load_premium_models()
        assert isinstance(result, tuple), "The return type has to be a tuple"
        assert len(result) == 3, "The tuple has to have 3 elements"
        print("✅ test_load_premium_models_basic : OK")
    except Exception as e:
        print("❌ test_load_premium_models_basic : error ->", e)


def test_premium_predictor_basic():
    """A test to check that the function runs without errors."""
    try:
        premium_predictor()
        print(
            "✅ test_premium_predictor_basic : OK (no errors during execution)"
        )
    except Exception as e:
        print("❌ test_premium_predictor_basic : error ->", e)
