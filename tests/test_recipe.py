"""`tabsil.recipe`: the structure and the inference defaults (the curriculum: training/tests)."""

from tabsil import recipe


def test_structure_is_the_published_model():
    from tabsil.models.column_row_transformer import ColumnRowTransformerConfig

    sizes = {k: v for k, v in recipe.STRUCTURE.items() if k != "model_type"}
    # the model config defaults are the published structure
    assert ColumnRowTransformerConfig(**sizes) == ColumnRowTransformerConfig()
    assert recipe.STRUCTURE["model_type"] == recipe.MODEL_TYPE == "column_row_transformer"


def test_default_context_gives_each_member_its_own_rows_on_large_tables():
    class Model:
        inference_config = None

    model = Model()
    per_member = {"context_sampling": "per_member"}
    assert recipe.default_context(model, "classification") == {
        "max_context_rows": 200_000,
        **per_member,
    }
    assert recipe.default_context(model, "regression") == {"max_context_rows": 50_000, **per_member}
    # the estimators get them with the model's other settings
    kwargs = recipe.inference_kwargs(model, "regression", None, None)
    assert kwargs == {
        **recipe.default_inference(model, "regression"),
        "max_context_rows": 50_000,
        **per_member,
    }
    # settings saved with the weights come first: one number, a number per task, or no cap
    model.inference_config = {"max_context_rows": 1000, "context_sampling": "shared"}
    for task in ("classification", "regression"):
        assert recipe.default_context(model, task) == {
            "max_context_rows": 1000,
            "context_sampling": "shared",
        }
    model.inference_config = {"max_context_rows": {"regression": 2000}}
    assert recipe.default_context(model, "regression") == {"max_context_rows": 2000, **per_member}
    assert recipe.default_context(model, "classification")["max_context_rows"] is None
    model.inference_config = {"max_context_rows": None}
    assert recipe.default_context(model, "regression")["max_context_rows"] is None


def test_default_inference_prefers_the_saved_settings():
    class Model:
        inference_config = None

    model = Model()
    for task in ("classification", "regression"):
        assert recipe.default_inference(model, task) == {
            "n_estimators": 8,
            "member_kinds": recipe.NUMERIC_CYCLE,
            "max_features_per_member": 768,
            "feature_subsampling": "balanced",
            "categories": "counts",
            "softmax_temperature": 1.0,
        }
    model.inference_config = {"n_estimators": 4, "member_kinds": ["standard"]}
    assert recipe.default_inference(model, "classification") == {
        "n_estimators": 4,
        "member_kinds": ("standard",),
        "max_features_per_member": 768,
        "feature_subsampling": "balanced",
        "categories": "counts",
        "softmax_temperature": 1.0,
    }
    # the context settings on large tables are not among them (`default_context`)
    assert "max_context_rows" not in recipe.default_inference(model, "regression")
    assert recipe.resolve_member_kinds(recipe.NAME) == recipe.NUMERIC_CYCLE
    assert recipe.SUPPORTED_SIZE == {"max_train_rows": 1_000_000, "max_features": 6_000}
    # the one place that pins what this release downloads by default
    assert (recipe.HUB_REPO, recipe.HUB_REVISION) == ("aiden-jeon/tabsil-1-5", "v1.5")
    assert recipe.HUB_DEFAULT == "aiden-jeon/tabsil-1-5@v1.5"
    assert recipe.HUB_REPOS == {
        "classification": recipe.HUB_DEFAULT,
        "regression": recipe.HUB_DEFAULT,
        "forecast": "aiden-jeon/tabsil@v1.2",  # the forecaster's own default (recipe comment)
    }
