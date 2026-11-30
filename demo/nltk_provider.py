import nltk


def import_tokenizer(name, resource_name):
    try:
        nltk.data.find(name)
    except LookupError:
        nltk.download(resource_name)
    return nltk.data.load(name)


class NltkSentenceParser(object):
    """ Split text into sentences with the NLTK Punkt tokenizer.

    ``language`` selects the Punkt model, for example ``english`` or ``russian``.
    """

    def __init__(self, language="english"):
        tokenizer = import_tokenizer(
            name="tokenizers/punkt/{0}.pickle".format(language),
            resource_name="punkt")
        self.__tokenize = tokenizer.tokenize

    def parse(self, text):
        return list(self.__tokenize(text))
