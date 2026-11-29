from collections.abc import Iterable

from arekit.common.data import const
from arekit.common.data.storages.base import BaseRowsStorage


class IntPredictProvider(object):
    """ Writes one integer label per sample, under `label_uint`. """

    @staticmethod
    def _to_uint(value):
        return int(str(value).strip().strip("\"'"))

    @staticmethod
    def handle_iter(data_it):
        assert(isinstance(data_it, Iterable))

        for sample_id, label in data_it:
            yield [sample_id, IntPredictProvider._to_uint(label)]

    @staticmethod
    def iter_from_storage(predict_data, keep_ind=True):
        assert(isinstance(predict_data, BaseRowsStorage))

        for res_ind, row in predict_data:
            label = IntPredictProvider._to_uint(row[const.LABEL_UINT])
            if keep_ind:
                yield res_ind, label
            else:
                yield label

    @staticmethod
    def labels_by_id(predict_data):
        assert(isinstance(predict_data, BaseRowsStorage))

        labels = {}
        for _, row in predict_data:
            labels[str(row[const.ID])] = IntPredictProvider._to_uint(row[const.LABEL_UINT])
        return labels
