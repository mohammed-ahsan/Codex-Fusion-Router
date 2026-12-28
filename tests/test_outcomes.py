import tempfile
import unittest
from pathlib import Path

from fusion_router.outcomes import add_outcome, load_outcomes, save_outcomes


class OutcomeTests(unittest.TestCase):
    def test_outcomes_are_bounded_aggregate_and_prompt_free(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = {}
            key = '["critique","deep","completed"]'
            add_outcome(metrics, key, status="completed", retries=1,
                        input_tokens=100, output_tokens=40, cached_tokens=80,
                        latency_ms=125.5, estimated_cost=None)
            add_outcome(metrics, key, status="failed", retries=0,
                        input_tokens=20, output_tokens=10, cached_tokens=0,
                        latency_ms=50, estimated_cost=None)
            save_outcomes(root, metrics)
            saved = (root / ".fusion" / "routing-outcomes.json").read_text(encoding="utf-8")
            loaded = load_outcomes(root)
            self.assertNotIn("private prompt", saved)
            self.assertEqual(loaded[key]["completed"], 1)
            self.assertEqual(loaded[key]["failed"], 1)


if __name__ == "__main__":
    unittest.main()
