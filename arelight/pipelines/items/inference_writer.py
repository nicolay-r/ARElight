from arekit.common.pipeline.items.base import BasePipelineItem

from arelight.predict.writer import BasePredictWriter


class InferenceWriterPipelineItem(BasePipelineItem):

    def __init__(self, writer, provider, **kwargs):
        assert(isinstance(writer, BasePredictWriter))
        super(InferenceWriterPipelineItem, self).__init__(**kwargs)
        self.__writer = writer
        self.__provider = provider

    def apply_core(self, input_data, pipeline_ctx):

        # Setup predicted result writer.
        target = pipeline_ctx.provide("predict_filepath")

        self.__writer.set_target(target)

        contents_it = self.__provider.handle_iter(data_it=pipeline_ctx.provide("iter_infer"))

        with self.__writer:
            self.__writer.write(header=None, contents_it=contents_it, total=None)
