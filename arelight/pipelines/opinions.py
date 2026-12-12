from arekit.common.data import const
from arekit.common.data.rows_fmt import create_base_column_fmt
from arekit.common.data.rows_parser import ParsedSampleRow

from arelight.arekit.parsed_row_service import ParsedSampleRowExtraService


_COLUMN_FMTS = [create_base_column_fmt(fmt_type="parser")]


def opinion_from_row(sample_row, label):
    """ One classified pair: the sampled row plus its label. """
    parsed_row = ParsedSampleRow(sample_row, columns_fmts=_COLUMN_FMTS, no_value_func=lambda: None)
    return {
        "id": sample_row.get(const.ID),
        "doc_id": sample_row.get(const.DOC_ID),
        "text": sample_row.get(const.TEXT),
        "source": ParsedSampleRowExtraService.calc("SourceValue", parsed_row=parsed_row),
        "target": ParsedSampleRowExtraService.calc("TargetValue", parsed_row=parsed_row),
        "source_type": ParsedSampleRowExtraService.calc("SourceType", parsed_row=parsed_row),
        "target_type": ParsedSampleRowExtraService.calc("TargetType", parsed_row=parsed_row),
        "label": label,
    }
