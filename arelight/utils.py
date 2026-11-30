import asyncio
import collections
import csv
import importlib

from bulk_chain.api import iter_content
from bulk_chain.core.utils import dynamic_init


def auto_import(name):
    """ Import from the external python packages.
    """
    def __get_module(comps_list):
        return importlib.import_module(".".join(comps_list))

    components = name.split('.')
    return getattr(__get_module(components[:-1]), components[-1])


def flatten(xss):
    l = []
    for xs in xss:
        if isinstance(xs, collections.abc.Iterable):
            for x in xs:
                l.append(x)
        else:
            l.append(xs)
    return l


def iter_csv_lines(csv_file, column_name, delimiter=","):

    with csv_file:
        csv_reader = csv.DictReader(csv_file, delimiter=delimiter)

        if column_name not in csv_reader.fieldnames:
            print(f"Error: {column_name} column not found.")

        for row in csv_reader:
            yield row[column_name]


def init_provider(spec, **defaults):
    """ Construct a provider from a path, a `(path, kwargs)` pair, or an instance.

    A path is loaded and called with `defaults`.
    A pair is loaded and called with `defaults` replaced by `kwargs`.
    """
    if isinstance(spec, str):
        return dynamic_init(spec)(**defaults)
    if isinstance(spec, tuple):
        path, params = spec
        merged = dict(defaults)
        if params:
            merged.update(params)
        return dynamic_init(path)(**merged)
    return spec


def resolve_provider(args, **defaults):
    """ `provider` may be a path, a `(path, kwargs)` pair, or a ready instance. """
    if not args or "provider" not in args:
        return args
    resolved = dict(args)
    resolved["provider"] = init_provider(resolved["provider"], **defaults)
    return resolved


def infer_async_batch_it(**kwargs):
    """ Yield one completed row per sample.

    bulk-chain selects the call style from ``async_mode`` and ``batch_size``.
    A batch is a list of rows. One sample comes back as a single row.
    This is a bulk-chain API limitation till version 1.3.1
    """
    settings = dict(kwargs)
    settings.pop("infer_mode", None)
    settings.setdefault("async_mode", True)
    for item in iter_content(**settings):
        if isinstance(item, list):
            yield from item
        else:
            yield item


def batch_iter(arr, block_size):
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    for i in range(0, len(arr), block_size):
        yield arr[i:i + block_size]


def get_event_loop():
    try:
        event_loop = asyncio.get_event_loop()
    except RuntimeError as e:
        if str(e).startswith('There is no current event loop in thread'):
            event_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(event_loop)
        else:
            raise

    return event_loop
