# Python runtime API

Use the [Python guide](../python.md) for installation, request examples, and
cancellation behavior. The [evidence selection guide](../evidence-selection.md)
describes the inputs and limits for metrics and selectors.

::: barnardia.Reranker
    options:
      members:
        - __init__
        - rerank
        - arerank

## Metrics

::: barnardia.ndcg_at_k

::: barnardia.alpha_ndcg_at_k

::: barnardia.udcg_fixed

## Evidence selection

::: barnardia.select_mmr

::: barnardia.select_facility_location

::: barnardia.select_xquad

::: barnardia.select_required_coverage

::: barnardia.select_udcg_fixed

## Training encoders

::: barnardia.train.EncoderConfig

::: barnardia.train.TransformerEncoder
    options:
      members:
        - __init__
        - encode

## In-memory window ranking

::: barnardia.WindowReranker
    options:
      members:
        - __init__
        - rerank
