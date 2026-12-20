"""Guest-policy checks that do not require saved model artifacts."""

import ast
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.unified_predictor import UnifiedPredictor


class GuestValidationTests(unittest.TestCase):
    def setUp(self):
        self.backend = UnifiedPredictor()
        self.booking = json.loads(
            (ROOT / "gui/shared/example_input.json").read_text(encoding="utf-8-sig")
        )

    def test_children_only_rejected_before_loading_any_model(self):
        for children, babies in [(2, 0), (0, 1), (2, 1)]:
            booking = dict(self.booking, Adults=0, Children=children, Babies=babies)
            for method in [
                "predict_classification", "predict_regression", "predict_clustering", "predict_all"
            ]:
                with self.subTest(children=children, babies=babies, method=method):
                    with patch.object(self.backend, "_get_model") as load_model:
                        with self.assertRaisesRegex(ValueError, "At least one adult is required"):
                            getattr(self.backend, method)(booking)
                        load_model.assert_not_called()
        self.assertEqual(self.backend.loaded_models(), [])

    def test_adult_bookings_are_accepted_for_each_task(self):
        for children, babies in [(0, 0), (2, 0), (0, 1), (2, 1)]:
            booking = dict(self.booking, Adults=1, Children=children, Babies=babies)
            for task in [None, "classification", "regression", "clustering"]:
                with self.subTest(children=children, babies=babies, task=task):
                    clean = self.backend._validate(booking, task)
                    self.assertEqual(clean["Adults"], 1)
                    self.assertEqual(clean["Children"], children)
                    self.assertEqual(clean["Babies"], babies)

    def test_numeric_string_cannot_bypass_adult_requirement(self):
        booking = dict(self.booking, Adults="0", Children=2)
        with self.assertRaisesRegex(ValueError, "At least one adult is required"):
            self.backend._validate(booking)
        clean = self.backend._validate(dict(booking, Adults="1"))
        self.assertEqual(clean["Adults"], 1)

    def test_zero_guests_preserves_existing_validation(self):
        booking = dict(self.booking, Adults=0, Children=0, Babies=0)
        with self.assertRaisesRegex(ValueError, "at least one guest"):
            self.backend._validate(booking)

    def test_zero_nights_preserves_existing_validation(self):
        booking = dict(self.booking, StaysInWeekendNights=0, StaysInWeekNights=0)
        with self.assertRaisesRegex(ValueError, "at least one night"):
            self.backend._validate(booking)

    def test_invalid_guest_counts_remain_rejected(self):
        for field, value in [("Adults", -1), ("Adults", 0.5), ("Adults", True),
                             ("Children", -1), ("Babies", 0.5)]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    self.backend._validate(dict(self.booking, **{field: value}))


class FormHarness:
    """Exercise the real form function without launching the full application."""
    def __init__(self):
        self.numeric_inputs = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def form(self, *args, **kwargs):
        return self

    def columns(self, count):
        return [self] * count

    def markdown(self, *args, **kwargs):
        pass

    def number_input(self, label, minimum, maximum, value, **kwargs):
        if not minimum <= value <= maximum:
            raise ValueError(f"Default out of range: {label}")
        self.numeric_inputs[label] = (minimum, maximum, value)
        return value

    def form_submit_button(self, *args, **kwargs):
        return True


class BookingFormTests(unittest.TestCase):
    def test_form_requires_adult_and_supports_zero_children(self):
        source_text = (ROOT / "gui/streamlit_app.py").read_text(encoding="utf-8-sig")
        # Isolate this function; other GUI code uses Python 3.12 f-string syntax.
        start = source_text.index("def booking_form(")
        end = source_text.index("\n\ndef ", start)
        source = ast.parse(source_text[start:end])
        form_function = next(
            node for node in source.body
            if isinstance(node, ast.FunctionDef) and node.name == "booking_form"
        )
        module = ast.Module(body=[form_function], type_ignores=[])
        schema = json.loads((ROOT / "gui/shared/input_schema.json").read_text())
        example = json.loads((ROOT / "gui/shared/example_input.json").read_text())
        for adult_default in [0, 1, 3]:
            with self.subTest(adult_default=adult_default):
                interface = FormHarness()
                namespace = {
                    "st": interface,
                    "MONTHS": schema["accepted_categories"]["ArrivalDateMonth"],
                    "category": lambda label, name, accepted, default: default,
                    "optional_id": lambda label, name, default, help_text: default,
                }
                exec(compile(module, "booking_form", "exec"), namespace)
                defaults = dict(example, Adults=adult_default)
                booking, submitted = namespace["booking_form"](schema, defaults)
                self.assertTrue(submitted)
                self.assertEqual(interface.numeric_inputs["Adults"][0], 1)
                self.assertEqual(booking["Adults"], max(1, adult_default))
                self.assertEqual(interface.numeric_inputs["Children"][0], 0)
                self.assertEqual(interface.numeric_inputs["Babies"][0], 0)


if __name__ == "__main__":
    unittest.main()
