import tempfile
import unittest
from os.path import join

from arekit.common.data import const

from arelight.predict.provider import IntPredictProvider
from arelight.predict.writer_sqlite3 import SQLite3PredictWriter
from arelight.readers.sqlite import SQliteReader
from arelight.run.infer import attitude_task_kwargs


class TestPredictLabels(unittest.TestCase):

    def test_label_is_a_single_uint(self):
        rows = list(IntPredictProvider.handle_iter(
            data_it=[(7, 1), (8, 2), (9, 0)]))
        self.assertEqual(rows[0], [7, 1])
        self.assertEqual(rows[1], [8, 2])
        self.assertEqual(rows[2], [9, 0])

    def test_raw_out_is_cast_to_uint(self):
        rows = list(IntPredictProvider.handle_iter(
            data_it=[(7, " 1 "), (8, '"2"'), (9, "'0'")]))
        self.assertEqual(rows[0], [7, 1])
        self.assertEqual(rows[1], [8, 2])
        self.assertEqual(rows[2], [9, 0])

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
