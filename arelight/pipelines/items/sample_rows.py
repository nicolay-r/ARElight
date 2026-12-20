from arekit.common.data import const
from arekit.common.data.input.providers.columns.sample import SampleColumnsProvider
from arekit.common.data.input.providers.rows.base import BaseRowProvider
from arekit.common.pipeline.items.base import BasePipelineItem
from arekit.contrib.utils.data.contents.opinions import InputTextOpinionProvider
from arekit.contrib.utils.data.storages.row_cache import RowCacheStorage

from arelight.arekit.api.base_samples_io import BaseSamplesIO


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
        columns_provider = SampleColumnsProvider(store_labels=False)
        columns_provider.set_text_column_names(
            list(self._rows_provider.TextProvider.iter_columns()))
        self._rows_provider.set_store_labels(False)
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

                self._storage.init_empty(columns_provider=columns_provider)
                self._storage.fill(
                    lambda idle_mode, doc_id=doc_id: self._rows_provider.iter_by_rows(
                        contents_provider=InputTextOpinionProvider(pipeline),
                        doc_ids_iter=[doc_id],
                        idle_mode=idle_mode),
                    columns_provider=columns_provider,
                    row_handler=on_row,
                    desc="sample")

                rows.extend(captured)
        finally:
            if writer is not None:
                writer.close_target()

        # Notify final progress.
        if report is not None and total:
            report(total, total)

        return rows
