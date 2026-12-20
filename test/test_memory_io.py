import unittest

from arekit.common.data import const
from arekit.contrib.utils.data.storages.row_cache import RowCacheStorage

from arelight.arekit.samples_io import CustomSamplesIO
from arelight.arekit.storages.memory import InMemoryRowsStorage
from arelight.data.writers.memory import InMemoryWriter
from arelight.readers.memory import InMemoryReader


class TestInMemorySamplesIO(unittest.TestCase):

    def test_writer_and_reader_share_rows(self):
        storage = InMemoryRowsStorage()
        samples_io = CustomSamplesIO(
            reader=InMemoryReader(storage),
            writer=InMemoryWriter(storage))
        cache = RowCacheStorage()
        cache.RowCache[const.ID] = 1
        cache.RowCache[const.TEXT] = "Barack Obama met Angela Merkel"

        writer = samples_io.Writer
        writer.open_target(samples_io.create_target())
        writer.commit_line(cache)
        writer.close_target()

        rows = list(samples_io.Reader.read(samples_io.create_target()))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1][const.TEXT], "Barack Obama met Angela Merkel")
        self.assertIsNone(samples_io.create_target())


if __name__ == "__main__":
    unittest.main()
