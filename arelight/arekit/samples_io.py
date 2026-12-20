from arekit.contrib.utils.data.writers.base import BaseWriter

from arelight.arekit.api.base_samples_io import BaseSamplesIO
from arelight.readers.base import BaseReader


class CustomSamplesIO(BaseSamplesIO):
    """ Samples default IO utils for samples.
            Sample is a text part which include pair of attitude participants.
            This class allows to provide saver and loader for such entries, bubbed as samples.
            Samples required for machine learning training/inferring.
    """

    def __init__(self, create_target_func=None, writer=None, reader=None, **kwargs):
        assert(isinstance(writer, BaseWriter) or writer is None)
        assert(isinstance(reader, BaseReader) or reader is None)
        assert(callable(create_target_func) or create_target_func is None)

        self.__writer = writer
        self.__reader = reader
        self.__create_target_func = create_target_func

        self.__target_extension = None
        if writer is not None:
            self.__target_extension = writer.extension()
        elif reader is not None:
            self.__target_extension = reader.extension()

    @property
    def Reader(self):
        return self.__reader

    @property
    def Writer(self):
        return self.__writer

    def create_target(self, **kwargs):
        if self.__create_target_func is None:
            return None
        target = self.__create_target_func()
        if not self.__target_extension:
            return target
        return target + self.__target_extension