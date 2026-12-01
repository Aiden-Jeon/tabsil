"""Opt-in experiment: expose several support K/V heads to each row-ICL query.

The released backbone uses all attention heads for support self-attention, but query
heads share the first support K/V head. This variant groups the query heads over
`query_kv_heads` support heads. It changes no weight shape, target mask, output head
or feature preprocessing. More support views are a hypothesis, not an accuracy claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tabsil.models.column_row_transformer import ColumnRowTransformer, ColumnRowTransformerConfig


@dataclass
class GroupedKVColumnRowTransformerConfig(ColumnRowTransformerConfig):
    """Same sizes as v1; query heads share four support K/V heads instead of one."""

    query_kv_heads: int = 4

    def __post_init__(self) -> None:
        super().__post_init__()
        g = self.query_kv_heads
        if isinstance(g, bool) or not isinstance(g, int) or g < 1 or self.nhead % g:
            raise ValueError("query_kv_heads must be a positive integer dividing nhead")

    @classmethod
    def tiny(cls, **changes: Any) -> GroupedKVColumnRowTransformerConfig:
        return super().tiny(**({"query_kv_heads": 2} | changes))


class GroupedKVColumnRowTransformer(ColumnRowTransformer):
    """Experimental GQA for query rows; support rows still use all `nhead` heads.

    G=1 is the released computation, G=nhead is corresponding-head attention.
    Intermediate G assigns consecutive groups of nhead/G query heads to the first
    G support K/V heads. Training, cached inference and memory estimates use G.
    """

    model_type = "grouped_kv_column_row_transformer"
    config_class = GroupedKVColumnRowTransformerConfig

    def __init__(self, config: GroupedKVColumnRowTransformerConfig | None = None) -> None:
        super().__init__(config or self.config_class())
        for layer in self.icl_layers:
            layer.attention.query_kv_heads = self.config.query_kv_heads

    @classmethod
    def from_shared(
        cls, source: ColumnRowTransformer, *, query_kv_heads: int
    ) -> GroupedKVColumnRowTransformer:
        """Explicit weight-only transfer from the released model type, on CPU.

        Copy the complete source config and all weights strictly. No optimizer state
        transfers. G>1 changes the function immediately; continuing training is a new
        experiment. Ordinary training init/resume rejects crossing these model types.
        """
        if type(source) is not ColumnRowTransformer or any(
            layer.attention.query_kv_heads != 1 for layer in source.icl_layers
        ):
            raise ValueError("from_shared requires an unmodified ColumnRowTransformer")
        config = cls.config_class(**source.config.to_dict(), query_kv_heads=query_kv_heads)
        model = cls(config).to(dtype=next(source.parameters()).dtype)
        model.load_state_dict(source.state_dict(), strict=True)
        model.train(source.training)
        if hasattr(source, "inference_config"):
            model.inference_config = dict(source.inference_config)
        return model
