from arekit.common.data import const
from arekit.common.data.input.providers.rows.base import BaseRowProvider
from arekit.common.pipeline.items.base import BasePipelineItem
from arekit.contrib.utils.data.contents.opinions import InputTextOpinionProvider
from arekit.contrib.utils.data.storages.row_cache import RowCacheStorage

from arelight.arekit.api.data_type import DataType
from arelight.data.serializer_helper import InputDataSerializationHelper


class SampleRowsPipelineItem(BasePipelineItem):
    """ Sample one batch of documents into row dicts.

    The source key is ``doc_ids``. Rows stay in memory.
    """

    stage = "sampling"

    def __init__(self, rows_provider, storage, **kwargs):
        assert(isinstance(rows_provider, BaseRowProvider))
        assert(isinstance(storage, RowCacheStorage))
        super(SampleRowsPipelineItem, self).__init__(src_key="doc_ids", **kwargs)
        self._rows_provider = rows_provider
        self._storage = storage
        self.__row_id = 0

    @property
    def SupportBatching(self):
        return True

    def apply_core(self, input_data, pipeline_ctx):
        doc_ids = list(input_data)
        pipeline = pipeline_ctx.provide("data_type_pipelines")[DataType.Test]
        report = pipeline_ctx.provide_or_none("item_progress")
        repo = InputDataSerializationHelper.create_samples_repo(
            keep_labels=False,
            rows_provider=self._rows_provider,
            storage=self._storage)
        rows = []
        total = len(doc_ids)

        for index, doc_id in enumerate(doc_ids):
            if report is not None:
                report(index, total)
            captured = []

            repo.populate(
                contents_provider=InputTextOpinionProvider(pipeline),
                doc_ids=[doc_id],
                desc="sample [{0}]".format(DataType.Test),
                on_row=lambda: captured.append(dict(self._storage.RowCache)))

            # Workaround for ids.
            for row in captured:
                row[const.ID] = self.__row_id
                self.__row_id += 1
                rows.append(row)

        # Notify final progress.
        if report is not None and total:
            report(total, total)

        return rows
