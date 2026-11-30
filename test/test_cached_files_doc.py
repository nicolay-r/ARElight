import unittest

from tqdm import tqdm
from arelight.doc_provider import CachedFilesDocProvider
from arelight.run.infer import create_sentence_parser
from arelight.run.utils import iter_content
from arelight.utils import init_provider


class TestCachedFiles(unittest.TestCase):

    def test(self):

        parser_args = create_sentence_parser(framework="nltk", language="english")
        sentence_parser = init_provider(parser_args["provider"]).parse
        doc_provider = CachedFilesDocProvider(
            filepaths=[
                "data/responses-d3js-backend-sample-data.csv",
                "data/rus_input_text_example.txt"
            ],
            content_provider=lambda filepath: iter_content(filepath=filepath, csv_column="text_a", csv_delimiter=","),
            content_to_sentences=sentence_parser)

        doc_ids = list(doc_provider.iter_doc_ids())
        for doc_id in tqdm(doc_ids):
            doc_provider.by_id(doc_id)


if __name__ == '__main__':
    unittest.main()
