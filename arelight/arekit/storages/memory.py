from arekit.common.data.storages.base import BaseRowsStorage


class InMemoryRowsStorage(BaseRowsStorage):
    """ Rows kept in a list of dicts. """

    def __init__(self, rows=None, **kwargs):
        super(InMemoryRowsStorage, self).__init__(**kwargs)
        self.__rows = [] if rows is None else rows

    def append(self, row):
        self.__rows.append(dict(row))

    def clear(self):
        self.__rows.clear()

    def _iter_rows(self):
        for row_index, row in enumerate(self.__rows):
            yield row_index, row

    def _get_rows_count(self):
        return len(self.__rows)
