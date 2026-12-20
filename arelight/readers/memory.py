from arelight.arekit.storages.memory import InMemoryRowsStorage
from arelight.readers.base import BaseReader


class InMemoryReader(BaseReader):
    """ Read sampled rows from an in-memory storage. """

    def __init__(self, storage):
        assert(isinstance(storage, InMemoryRowsStorage))
        self.__storage = storage

    def extension(self):
        return ""

    def read(self, target):
        return self.__storage
