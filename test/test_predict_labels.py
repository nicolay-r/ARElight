import unittest

from arelight.run.infer import attitude_task_kwargs


class TestPredictLabels(unittest.TestCase):

    def test_attitude_prompt_asks_for_label_id(self):
        task = attitude_task_kwargs()
        self.assertNotIn("classify_func", task)
        self.assertNotIn("labels_fmt", task)
        prompt = task["schema"][0]["prompt"]
        self.assertIn("{text_a}", prompt)
        self.assertIn("0 for neutral, 1 for positive, 2 for negative", prompt)
        self.assertEqual(task["schema"][0]["out"], "response")


if __name__ == "__main__":
    unittest.main()
