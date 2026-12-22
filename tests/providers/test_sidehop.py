import json

import httpx
from openai import AsyncOpenAI

from nanobot.config.schema import Config
from nanobot.providers.factory import make_provider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.webui.settings_models import provider_models_payload

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _provider(model: str) -> OpenAICompatProvider:
    config = Config.model_validate({
        "providers": {"sidehop": {"apiKey": "test-key"}},
        "agents": {"defaults": {"provider": "sidehop", "model": model}},
    })
    provider = make_provider(config)
    assert isinstance(provider, OpenAICompatProvider)
    return provider


async def test_chat_sends_bare_model_id_and_parses_tool_calls() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        assert body["model"] == "glm-5.3"
        assert body["tools"][0]["function"]["name"] == "get_weather"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": "glm-5.3",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Bangkok\"}"},
                }],
            }}],
        })

    provider = _provider("sidehop/glm-5.3")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        provider._client = AsyncOpenAI(api_key="test-key", base_url=provider._effective_base, http_client=http)
        result = await provider.chat([{"role": "user", "content": "Weather in Bangkok?"}], tools=[WEATHER_TOOL])
    assert str(requests[0].url) == "https://api.sidehop.com/v1/chat/completions"
    assert [call.name for call in result.tool_calls] == ["get_weather"]
    arguments = result.tool_calls[0].arguments
    assert (json.loads(arguments) if isinstance(arguments, str) else arguments) == {"city": "Bangkok"}


def test_catalog_keeps_chat_models_with_tool_calls() -> None:
    config = Config.model_validate({"providers": {"sidehop": {"apiKey": "test-key"}}})

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://api.sidehop.com/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "glm-5.3", "object": "model", "owned_by": "Z.ai", "context_length": 1048576,
             "endpoint": "/v1/chat/completions", "capabilities": {"tool_calls": True, "streaming": True}},
            {"id": "jev-1.14", "object": "model", "owned_by": "TypeSafe", "context_length": 65536,
             "endpoint": "/v1/decisions", "capabilities": {"tool_calls": False, "streaming": False}},
            {"id": "venice-uncensored-1.2", "object": "model", "owned_by": "Venice", "context_length": 128000,
             "endpoint": "/v1/chat/completions", "capabilities": {"tool_calls": False, "streaming": True}},
            {"id": "kimi-k3.1-pro-abliterated", "object": "model", "owned_by": "Moonshot AI",
             "context_length": 1048576, "endpoint": "/v1/chat/completions",
             "capabilities": {"tool_calls": True, "streaming": True}},
        ]}, request=httpx.Request("GET", url))

    payload = provider_models_payload(config, {"provider": ["sidehop"]}, http_get=get)
    assert payload["status"] == "available"
    assert [item["id"] for item in payload["models"]] == ["glm-5.3", "kimi-k3.1-pro-abliterated"]
    assert payload["models"][0]["context_window"] == 1048576
    assert payload["models"][0]["owned_by"] == "Z.ai"


def test_custom_endpoint_accepts_standard_openai_model_catalog() -> None:
    config = Config.model_validate({"providers": {"sidehop": {
        "apiKey": "test-key", "apiBase": "https://proxy.example/v1",
    }}})

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://proxy.example/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [{"id": "glm-5.3", "object": "model"}]},
                              request=httpx.Request("GET", url))

    payload = provider_models_payload(config, {"provider": ["sidehop"]}, http_get=get)
    assert [item["id"] for item in payload["models"]] == ["glm-5.3"]
