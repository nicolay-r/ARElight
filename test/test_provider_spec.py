import os
import tempfile
import unittest
from os.path import join

from arelight.api import _iter_saved_opinions
from arelight.arekit.api.data_type import DataType
from arelight.arekit.samples_io import CustomSamplesIO
from arelight.pipelines.demo.labels.scalers import CustomLabelScaler
from arelight.pipelines.items.inference_bulkchain import InferenceBulkChainPipelineItem
from arelight.pipelines.result import PipelineResult
from arelight.readers.sqlite import SQliteReader
from arelight.utils import init_provider, resolve_provider


DATA_DIR = join(os.path.dirname(os.path.realpath(__file__)), "data")

_PROBE = (
    "class Probe:\n"
    "    def __init__(self, model=None, api_token=None, model_name=None):\n"
    "        self.model = model\n"
    "        self.api_token = api_token\n"
    "        self.model_name = model_name\n"
)


class TestProviderSpec(unittest.TestCase):

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.probe = join(self._dir.name, "probe.py")
        with open(self.probe, "w") as handle:
            handle.write(_PROBE)

    def tearDown(self):
        self._dir.cleanup()

    def test_string_tuple_and_instance(self):
        plain = init_provider(self.probe)
        self.assertIsNone(plain.model)

        named = init_provider((self.probe, {"model": "ner_ontonotes_bert_mult"}))
        self.assertEqual(named.model, "ner_ontonotes_bert_mult")

        ready = plain
        self.assertIs(init_provider(ready), ready)

    def test_resolve_provider_builds_and_keeps_instances(self):
        os.environ["API_TOKEN"] = "token-1"
        resolved = resolve_provider(
            {"provider": (self.probe, {"model_name": "from-tuple"}), "chunk_limit": 128},
            api_token=os.environ.get("API_TOKEN"))
        self.assertEqual(resolved["provider"].model_name, "from-tuple")
        self.assertEqual(resolved["provider"].api_token, "token-1")
        self.assertEqual(resolved["chunk_limit"], 128)

        ready = resolved["provider"]
        item = InferenceBulkChainPipelineItem(
            provider=ready,
            task_kwargs={"schema": [{"out": "response"}]})
        self.assertIs(item._InferenceBulkChainPipelineItem__model, ready)


class TestSavedOpinions(unittest.TestCase):

    def test_reads_joined_samples_and_labels(self):
        stem = join(DATA_DIR, "samples_and_predict-test")
        samples_io = CustomSamplesIO(
            create_target_func=lambda data_type: stem,
            reader=SQliteReader(table_name="contents"))
        ctx = PipelineResult({
            "labels_scaler": CustomLabelScaler(u=0, p=1, n=2),
            "predict_filepath": stem + ".sqlite",
            "predict_reader": SQliteReader(table_name="open_nre_bert"),
            "samples_io": samples_io,
        })

        opinions = {str(item["id"]): item for item in _iter_saved_opinions(ctx)}
        self.assertEqual(len(opinions), 18)
        self.assertEqual(opinions["0"]["source"], "соединенный штат")
        self.assertEqual(opinions["0"]["target"], "а келлер")
        self.assertEqual(opinions["0"]["source_type"], "GPE")
        self.assertEqual(opinions["0"]["target_type"], "PERSON")
        self.assertEqual(opinions["0"]["label"], 0)
        self.assertIn("Осада", opinions["0"]["text"])
        self.assertEqual(opinions["2"]["label"], 1)
        self.assertEqual(opinions["3"]["label"], 2)
        self.assertEqual(samples_io.create_target(DataType.Test), stem + ".sqlite")


if __name__ == "__main__":
    unittest.main()
