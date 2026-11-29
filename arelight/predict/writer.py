from arekit.common.data import const


# Fixed schema once predictions are a single integer, not a one-hot row.
DEFAULT_PREDICT_HEADER = [const.ID, const.LABEL_UINT]


class BasePredictWriter(object):

    def __init__(self):
        self._target = None

    def set_target(self, target):
        self._target = target

    def write(self, header, contents_it, total=None):
        raise NotImplementedError()

    @staticmethod
    def resolve_header(header):
        return DEFAULT_PREDICT_HEADER if header is None else header
