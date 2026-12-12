from arekit.common.pipeline.base import BasePipelineLauncher
from arekit.common.pipeline.context import PipelineContext
from arekit.common.pipeline.items.base import BasePipelineItem
from arekit.common.pipeline.utils import BatchIterator


def _stage_name(item):
    name = getattr(item, "stage", None)
    if isinstance(name, str) and name:
        return name
    return item.__class__.__name__


def _skip_item_progress(done, total, stage, index, batch_count):
    return


class InDepthPipelineLauncher:

    @staticmethod
    def _apply_item(item, pipeline_ctx, force_key):
        """ From BatchingPipelineLauncher """
        content = item.get_source(pipeline_ctx, call_func=False, force_key=force_key)
        handled_batch = [item._src_func(i) if item._src_func is not None else i for i in content]

        if item.SupportBatching:
            return list(item.apply(input_data=handled_batch, pipeline_ctx=pipeline_ctx))

        return [item.apply(input_data=input_data, pipeline_ctx=pipeline_ctx)
                for input_data in handled_batch]

    @staticmethod
    def run(pipeline, pipeline_ctx, src_key=None, batch_size=1, item_progress=_skip_item_progress):
        assert(isinstance(pipeline, list))
        assert(isinstance(pipeline_ctx, PipelineContext))
        assert(isinstance(src_key, str) or src_key is None)
        assert(isinstance(batch_size, int) and batch_size > 0)

        items = [item for item in pipeline if item is not None]
        assert(len(items) > 0)
        for item in items:
            assert(isinstance(item, BasePipelineItem))

        # ``result`` is the default source key of a pipeline item.
        top_key = "result" if src_key is None else src_key
        source = list(items[0].get_source(pipeline_ctx, call_func=False, force_key=src_key))
        original = pipeline_ctx.provide(top_key)

        batch_count = (len(source) + batch_size - 1) // batch_size
        position = {"stage": None, "index": 0}

        def report(done, total):
            item_progress(done, total, position["stage"], position["index"], batch_count)

        pipeline_ctx.update("item_progress", report, is_new_key="item_progress" not in pipeline_ctx)
        try:
            batches = BatchIterator(data_iter=iter(source), batch_size=batch_size)
            for batch_index, batch in enumerate(batches):
                # The first item reads this batch. Later items read the previous result.
                pipeline_ctx.update(param=top_key, value=batch, is_new_key=False)
                for ind, item in enumerate(items):
                    position["stage"] = _stage_name(item)
                    position["index"] = batch_index
                    report(0, 1)
                    batch_result = InDepthPipelineLauncher._apply_item(
                        item, pipeline_ctx, src_key if ind == 0 else None)
                    pipeline_ctx.update(param=item.ResultKey, value=batch_result, is_new_key=False)
                    report(1, 1)
                yield from pipeline_ctx.provide(items[-1].ResultKey)
        finally:
            pipeline_ctx.update(param=top_key, value=original, is_new_key=False)



# Launchers registered for this project. Each one follows the Arekit launcher API.
LAUNCHERS = {
    "base": BasePipelineLauncher,
    "iter": InDepthPipelineLauncher,
}
