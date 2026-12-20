import logging

from arekit.common.data import const
from arekit.common.pipeline.items.base import BasePipelineItem

from arelight.arekit.api.data_type import DataType
from arelight.arelight.arelight.run.utils import iter_content
from arelight.pipelines.opinions import opinion_from_row


class InferenceBulkChainPipelineItem(BasePipelineItem):

    stage = "inference"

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
        data_it = iter_content(
            llm=self.__model,
            input_dicts_it=(row for _, row in samples),
            return_type="record",
            **self.__task_kwargs)

        label_column = self.__task_kwargs["schema"][-1]["out"]
        for row in data_it:
            yield [
                row[self.__task_kwargs['default_id_column']],
                row[label_column],
            ]

    def __handle_data(self, rows, notify_progress):
        rows = list(rows)
        total = len(rows)

        if notify_progress is not None:
            notify_progress(0, total if total else 1)

        if not rows:
            return []

        labels_by_id = {}
        data_it = self.__iter_infer((None, row) for row in rows)
        for ind, (sample_id, label) in enumerate(data_it):
            labels_by_id[str(sample_id)] = label
            if notify_progress is not None:
                notify_progress(ind, total)

        return [
            opinion_from_row(row, labels_by_id.get(str(row.get(const.ID))))
            for row in rows
        ]

    def apply_core(self, input_data, pipeline_ctx):
        assert(self.__model is not None)

        notify_progress = None if pipeline_ctx is None else pipeline_ctx.provide_or_none("item_progress")

        # A batch of sample rows is classified in memory and returned.
        if input_data is not None:
            return self.__handle_data(input_data, notify_progress)

        samples_io = pipeline_ctx.provide("samples_io")
        samples_filepath = pipeline_ctx.provide_or_none("bulkchain_samples_filepath")
        if samples_filepath is None:
            samples_filepath = samples_io.create_target(data_type=DataType.Test)

        pipeline_ctx.update("iter_infer", self.__iter_infer(samples_io.Reader.read(samples_filepath)))
