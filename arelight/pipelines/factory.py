from arelight.const import BULK_CHAIN


def build_pipeline(sampling_engines=None, infer_engines=None):
    """ Sample and classify one batch, and return the opinions in memory. """
    assert(isinstance(sampling_engines, dict) or sampling_engines is None)
    assert(isinstance(infer_engines, dict) or infer_engines is None)

    sampling_engines = {} if sampling_engines is None else sampling_engines
    infer_engines = {} if infer_engines is None else infer_engines

    pipeline = []
    if "arekit" in sampling_engines:
        from arelight.pipelines.items.sample_rows import SampleRowsPipelineItem
        engine = sampling_engines["arekit"]
        pipeline.append(SampleRowsPipelineItem(
            rows_provider=engine["rows_provider"],
            storage=engine["storage"],
            samples_io=engine.get("samples_io")))

    if BULK_CHAIN in infer_engines:
        from arelight.pipelines.items.inference_bulkchain import InferenceBulkChainPipelineItem
        engine = infer_engines[BULK_CHAIN]
        pipeline.append(InferenceBulkChainPipelineItem(
            provider=engine["provider"],
            task_kwargs=engine["task_kwargs"]))

    return pipeline
