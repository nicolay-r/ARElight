import logging

from arekit.common.data import const
from arekit.common.pipeline.items.base import BasePipelineItem

from arelight.arekit.api.data_type import DataType
from arelight.pipelines.opinions import opinion_from_row
from arelight.utils import infer_async_batch_it


class InferenceBulkChainPipelineItem(BasePipelineItem):

    def __init__(self, task_kwargs, provider, **kwargs):
        super(InferenceBulkChainPipelineItem, self).__init__(**kwargs)
        self.__model = provider
        self.__task_kwargs = task_kwargs

        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("httpcore.http11").setLevel(logging.WARNING)

    @property
    def SupportBatching(self):
        return True

    def __iter_infer(self, samples):
        data_it = infer_async_batch_it(
            llm=self.__model,
            input_dicts_it=(row for _, row in samples),
            **self.__task_kwargs)

        label_column = self.__task_kwargs["schema"][-1]["out"]
        for row in data_it:
            yield [
                row[self.__task_kwargs['default_id_column']],
                row[label_column],
            ]

    def __handle_data(self, rows):
        rows = list(rows)
        if not rows:
            return []

        labels_by_id = {}
        for sample_id, label in self.__iter_infer((None, row) for row in rows):
            labels_by_id[str(sample_id)] = label

        return [
            opinion_from_row(row, labels_by_id.get(str(row.get(const.ID))))
            for row in rows
        ]

    def apply_core(self, input_data, pipeline_ctx):
        assert(self.__model is not None)

        # A batch of sample rows is classified in memory and returned.
        if input_data is not None:
            return self.__handle_data(input_data)

        samples_io = pipeline_ctx.provide("samples_io")
        samples_filepath = pipeline_ctx.provide_or_none("bulkchain_samples_filepath")
        if samples_filepath is None:
            samples_filepath = samples_io.create_target(data_type=DataType.Test)

        pipeline_ctx.update("iter_infer", self.__iter_infer(samples_io.Reader.read(samples_filepath)))
