import unittest

from fusion_router.routing_policy import plan
from fusion_router.turn_analysis import inspect_turn


class RoutingPolicyTests(unittest.TestCase):
    def test_auto_policy_selects_workflow_from_signals(self):
        simple = plan(inspect_turn("What is a decorator?"))
        complex_task = plan(inspect_turn("Plan a schema migration with rollback while writes continue."))
        self.assertEqual(simple.workflow, "single")
        self.assertEqual(simple.reasoning_effort, "low")
        self.assertEqual(complex_task.workflow, "critique")
        self.assertEqual(complex_task.reasoning_effort, "high")

    def test_explicit_workflows_fall_back_on_unsupported_adapter(self):
        signals = inspect_turn("Fix the concurrent update bug and run tests.")
        cascade = plan(signals, workflow="cascade", supports_critique=False, adapter="gateway")
        critique = plan(signals, workflow="critique", supports_critique=False, adapter="gateway")
        self.assertEqual(cascade.workflow, "single")
        self.assertEqual(critique.workflow, "single")
        self.assertTrue(cascade.fallback_reasons)
        self.assertTrue(critique.fallback_reasons)

    def test_disabled_fusion_falls_back_and_keeps_explicit_single(self):
        signals = inspect_turn("Design a zero-downtime migration.")
        critique = plan(signals, workflow="critique", fusion_enabled=False)
        single = plan(signals, workflow="single", fusion_enabled=False)
        self.assertEqual(critique.workflow, "single")
        self.assertEqual(single.workflow, "single")
        self.assertTrue(critique.fallback_reasons)


if __name__ == "__main__":
    unittest.main()
