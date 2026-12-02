from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from knowledgator_mcp.tools.dataset_tools import start_dataset_generation, upload_dataset
from knowledgator_mcp.tools.finetuning_tools import start_training_job
from knowledgator_mcp.utils import add_url_to_object, add_urls_to_list_response, build_frontend_url


def test_build_frontend_url_datasets():
    url = build_frontend_url("datasets", "3a3c201a-3caa-4631-a727-3ee72f3cd8ef")
    assert url == "https://platform.knowledgator.com/datasets?dataset_id=3a3c201a-3caa-4631-a727-3ee72f3cd8ef"


def test_build_frontend_url_trainings():
    url = build_frontend_url("trainings", "bc597d552a684a52ad1839c94fc0e961")
    assert url == "https://platform.knowledgator.com/fine-tuning?training_id=bc597d552a684a52ad1839c94fc0e961"


def test_build_frontend_url_models():
    url = build_frontend_url("models", "model-123")
    assert url == "https://platform.knowledgator.com/models/model-123"


def test_build_frontend_url_data():
    url = build_frontend_url("data", "raw-123")
    assert url == "https://platform.knowledgator.com/datasets?tab=rawData&raw_data_id=raw-123"


def test_build_frontend_url_unknown():
    with pytest.raises(ValueError, match="Unknown resource type"):
        build_frontend_url("unknown", "123")


def test_add_url_to_object_with_id():
    obj = {"id": "3a3c201a-3caa-4631-a727-3ee72f3cd8ef"}
    res = add_url_to_object(obj, "datasets")
    assert res["url"] == "https://platform.knowledgator.com/datasets?dataset_id=3a3c201a-3caa-4631-a727-3ee72f3cd8ef"


def test_add_url_to_object_with_dataset_id_fallback():
    obj = {"dataset_id": "3a3c201a-3caa-4631-a727-3ee72f3cd8ef"}
    res = add_url_to_object(obj, "datasets")
    assert res["url"] == "https://platform.knowledgator.com/datasets?dataset_id=3a3c201a-3caa-4631-a727-3ee72f3cd8ef"


def test_add_url_to_object_with_training_id_fallback():
    obj = {"training_id": "bc597d552a684a52ad1839c94fc0e961"}
    res = add_url_to_object(obj, "trainings")
    assert res["url"] == "https://platform.knowledgator.com/fine-tuning?training_id=bc597d552a684a52ad1839c94fc0e961"


def test_add_urls_to_list_response():
    resp = {"datasets": [{"id": "ds-1"}, {"dataset_id": "ds-2"}]}
    res = add_urls_to_list_response(resp, "datasets", "datasets")
    assert res["datasets"][0]["url"] == "https://platform.knowledgator.com/datasets?dataset_id=ds-1"
    assert res["datasets"][1]["url"] == "https://platform.knowledgator.com/datasets?dataset_id=ds-2"


@pytest.mark.asyncio
async def test_start_dataset_generation_includes_url():
    mock_client = MagicMock()
    mock_client.datasets.generate_async = AsyncMock(
        return_value={"id": "3a3c201a-3caa-4631-a727-3ee72f3cd8ef", "status": "generating"}
    )

    with patch("knowledgator_mcp.tools.dataset_tools.get_client_context", return_value=(mock_client, "https://api.test", {})):
        res = await start_dataset_generation(
            name="test-ds",
            dataset_type="ner",
            plan_id="plan-1",
            prompt="Generate NER samples",
        )

    assert res["url"] == "https://platform.knowledgator.com/datasets?dataset_id=3a3c201a-3caa-4631-a727-3ee72f3cd8ef"
    assert res["plan_id"] == "plan-1"


@pytest.mark.asyncio
async def test_upload_dataset_includes_url():
    mock_client = MagicMock()
    mock_client.datasets.create_async = AsyncMock(
        return_value={"id": "3a3c201a-3caa-4631-a727-3ee72f3cd8ef", "status": "valid"}
    )

    with patch("knowledgator_mcp.tools.dataset_tools.get_client_context", return_value=(mock_client, "https://api.test", {})):
        res = await upload_dataset(
            name="test-ds",
            data=[{"text": "hello world", "label": "greeting"}],
            dataset_type="classification",
        )

    assert res["url"] == "https://platform.knowledgator.com/datasets?dataset_id=3a3c201a-3caa-4631-a727-3ee72f3cd8ef"


@pytest.mark.asyncio
async def test_start_training_job_includes_url():
    mock_client = MagicMock()
    mock_client.finetuning.start_training = MagicMock(
        return_value={"id": "bc597d552a684a52ad1839c94fc0e961", "status": "active"}
    )

    with patch("knowledgator_mcp.tools.finetuning_tools.get_client_context", return_value=(mock_client, "https://api.test", {})):
        res = await start_training_job(
            model_id="model-1",
            dataset_id="ds-1",
        )

    assert res["url"] == "https://platform.knowledgator.com/fine-tuning?training_id=bc597d552a684a52ad1839c94fc0e961"
