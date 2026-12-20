from arekit.common.data import const
from arekit.common.data.input.providers.rows.base import BaseRowProvider
from arekit.common.pipeline.items.base import BasePipelineItem
from arekit.contrib.utils.data.contents.opinions import InputTextOpinionProvider
from arekit.contrib.utils.data.storages.row_cache import RowCacheStorage

from arelight.arekit.api.base_samples_io import BaseSamplesIO
from arelight.data.serializer_helper import InputDataSerializationHelper


class SampleRowsPipelineItem(BasePipelineItem):
    """ Sample one batch of documents into row dicts.

    The source key is ``doc_ids``. Rows stay in memory.
    When `samples_io` has a writer, the same rows are also committed there.
    """

    stage = "sampling"

    def __init__(self, rows_provider, storage, samples_io=None, **kwargs):
        assert(isinstance(rows_provider, BaseRowProvider))
        assert(isinstance(storage, RowCacheStorage))
        assert(isinstance(samples_io, BaseSamplesIO) or samples_io is None)
        super(SampleRowsPipelineItem, self).__init__(src_key="doc_ids", **kwargs)
        self._rows_provider = rows_provider
        self._storage = storage
        self._samples_io = samples_io
        self.__row_id = 0

    @property
    def SupportBatching(self):
        return True

    def apply_core(self, input_data, pipeline_ctx):
        doc_ids = list(input_data)
        pipeline = pipeline_ctx.provide("pipelines")
        report = pipeline_ctx.provide_or_none("item_progress")
        repo = InputDataSerializationHelper.create_samples_repo(
            keep_labels=False,
            rows_provider=self._rows_provider,
            storage=self._storage)
        rows = []
        total = len(doc_ids)
        writer = None if self._samples_io is None else self._samples_io.Writer
        if writer is not None:
            writer.open_target(self._samples_io.create_target())

        try:
            for index, doc_id in enumerate(doc_ids):
                if report is not None:
                    report(index, total)
                captured = []

                def on_row(captured=captured, writer=writer):
                    self._storage.RowCache[const.ID] = self.__row_id
                    self.__row_id += 1
                    captured.append(dict(self._storage.RowCache))
                    if writer is not None:
                        writer.commit_line(self._storage)

                repo.populate(
                    contents_provider=InputTextOpinionProvider(pipeline),
                    doc_ids=[doc_id],
                    desc="sample",
                    on_row=on_row)

                rows.extend(captured)
        finally:
            if writer is not None:
                writer.close_target()

        # Notify final progress.
        if report is not None and total:
            report(total, total)

        return rows
