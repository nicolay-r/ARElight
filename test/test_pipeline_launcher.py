import unittest
from unittest.mock import patch

from arekit.common.data import const
from arekit.common.data.input.providers.rows.base import BaseRowProvider
from arekit.common.pipeline.base import BasePipelineLauncher
from arekit.common.pipeline.context import PipelineContext
from arekit.common.pipeline.items.base import BasePipelineItem
from arekit.contrib.utils.data.storages.row_cache import RowCacheStorage

from arelight.const import BULK_CHAIN
from arelight.pipelines.factory import build_pipeline
from arelight.pipelines.items.inference_bulkchain import InferenceBulkChainPipelineItem
from arelight.pipelines.items.sample_rows import SampleRowsPipelineItem
from arelight.pipelines.launcher import LAUNCHERS, InDepthPipelineLauncher
from arelight.pipelines.opinions import opinion_from_row


class _TraceItem(BasePipelineItem):

    def __init__(self, name, trace, src_key="result"):
        super(_TraceItem, self).__init__(src_key=src_key)
        self.__name = name
        self.__trace = trace

    @property
    def SupportBatching(self):
        return True

    def apply_core(self, input_data, pipeline_ctx):
        values = list(input_data)
        self.__trace.append((self.__name, values))
        if self.__name == "a":
            return [value + 1 for value in values]
        return values


class _DocIdsItem(BasePipelineItem):

    def __init__(self):
        super(_DocIdsItem, self).__init__(src_key="doc_ids")

    @property
    def SupportBatching(self):
        return True

    def apply_core(self, input_data, pipeline_ctx):
        return [{"id": value} for value in input_data]


class _Rows(BaseRowProvider):
    pass


class TestInDepthPipelineLauncher(unittest.TestCase):

    def test_registered_next_to_arekit_launcher(self):
        self.assertIs(LAUNCHERS["iter"], InDepthPipelineLauncher)
        self.assertIs(LAUNCHERS["base"], BasePipelineLauncher)

    def test_batch_goes_through_every_item_before_the_next_batch(self):
        trace = []
        ctx = PipelineContext({"result": [1, 2, 3]})
        opinions = list(InDepthPipelineLauncher.run(
            pipeline=[_TraceItem("a", trace), _TraceItem("b", trace)],
            pipeline_ctx=ctx,
            batch_size=2))

        self.assertEqual(trace, [
            ("a", [1, 2]),
            ("b", [2, 3]),
            ("a", [3]),
            ("b", [4]),
        ])
        self.assertEqual(opinions, [2, 3, 4])
        self.assertEqual(ctx.provide("result"), [1, 2, 3])

    def test_top_source_key_is_restored(self):
        doc_ids = ["a", "b", "c"]
        ctx = PipelineContext({"doc_ids": doc_ids})
        opinions = list(InDepthPipelineLauncher.run(
            pipeline=[_DocIdsItem()],
            pipeline_ctx=ctx,
            src_key="doc_ids",
            batch_size=2))

        self.assertEqual(opinions, [{"id": "a"}, {"id": "b"}, {"id": "c"}])
        self.assertEqual(ctx.provide("doc_ids"), doc_ids)


class TestOpinionRows(unittest.TestCase):

    def test_opinion_from_row(self):
        row = {
            const.ID: 7,
            const.DOC_ID: "request:0",
            const.TEXT: "Barack Obama met Angela Merkel",
            const.S_IND: 0,
            const.T_IND: 1,
            const.ENTITIES: "0,1",
            const.ENTITY_VALUES: "Barack Obama,Angela Merkel",
            const.ENTITY_TYPES: "PERSON,PERSON",
        }
        opinion = opinion_from_row(row, 1)
        self.assertEqual(opinion["id"], 7)
        self.assertEqual(opinion["doc_id"], "request:0")
        self.assertEqual(opinion["source"], "Barack Obama")
        self.assertEqual(opinion["target"], "Angela Merkel")
        self.assertEqual(opinion["source_type"], "PERSON")
        self.assertEqual(opinion["target_type"], "PERSON")
        self.assertEqual(opinion["label"], 1)
        self.assertIn("Obama", opinion["text"])


class TestStreamPipeline(unittest.TestCase):

    def test_stream_pipeline_keeps_rows_in_memory(self):
        pipeline = build_pipeline(
            sampling_engines={"arekit": {
                "rows_provider": _Rows(),
                "storage": RowCacheStorage(),
            }},
            infer_engines={BULK_CHAIN: {
                "provider": object(),
                "task_kwargs": {"schema": [{"out": "response"}], "default_id_column": const.ID},
            }})

        self.assertEqual(len(pipeline), 2)
        self.assertIsInstance(pipeline[0], SampleRowsPipelineItem)
        self.assertIsInstance(pipeline[1], InferenceBulkChainPipelineItem)
        self.assertTrue(pipeline[0].SupportBatching)
        self.assertTrue(pipeline[1].SupportBatching)

    def test_classify_batch_returns_opinions(self):
        row = {
            const.ID: 3,
            const.DOC_ID: "request:0",
            const.TEXT: "Barack Obama met Angela Merkel",
            const.S_IND: 0,
            const.T_IND: 1,
            const.ENTITIES: "0,1",
            const.ENTITY_VALUES: "Barack Obama,Angela Merkel",
            const.ENTITY_TYPES: "PERSON,PERSON",
        }
        item = InferenceBulkChainPipelineItem(
            provider=object(),
            task_kwargs={"schema": [{"out": "response"}], "default_id_column": const.ID})

        def fake_infer(**kwargs):
            for sample in kwargs["input_dicts_it"]:
                yield {const.ID: sample[const.ID], "response": "2"}

        with patch("arelight.pipelines.items.inference_bulkchain.infer_async_batch_it", fake_infer):
            opinions = item.apply(input_data=[row], pipeline_ctx=PipelineContext({}))

        self.assertEqual(len(opinions), 1)
        self.assertEqual(opinions[0]["id"], 3)
        self.assertEqual(opinions[0]["label"], "2")
        self.assertEqual(opinions[0]["source"], "Barack Obama")
        self.assertEqual(opinions[0]["target"], "Angela Merkel")


if __name__ == "__main__":
    unittest.main()
