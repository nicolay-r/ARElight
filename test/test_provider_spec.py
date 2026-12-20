import os
import tempfile
import unittest
from os.path import join

from arelight.pipelines.items.inference_bulkchain import InferenceBulkChainPipelineItem
from arelight.utils import init_provider, resolve_provider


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


if __name__ == "__main__":
    unittest.main()
