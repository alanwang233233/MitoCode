"""OpenAI Chat Completions implementation of the chat provider interface."""

from typing import Any, AsyncGenerator, AsyncIterator, Dict, List, Optional

from openai import AsyncOpenAI
from openai.pagination import AsyncPage
from openai.types import Model

from mitocode.core.exception.mitocode_exception import (
    MitoCodeChatProviderModelError,
)
from .sample_chat_provider import _SampleChatProvider


def normalize_reasoning_effort(raw: object) -> Optional[str]:
    """Normalize a reasoning effort setting to a lowercase tier or ``None``.

    Args:
        raw: Value from any configuration layer.

    Returns:
        The stripped, lowercased tier text, or ``None`` when blank or non-text.
    """
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    return None


class ChatProviderOpenAI(_SampleChatProvider):
    """Chat provider backed by the OpenAI Chat Completions API.

    Attributes:
        reasoning_effort: Lowercase reasoning effort tier sent with requests,
            or `None` to omit it. Seeded by `init` and mutable at runtime.
    """

    reasoning_effort: Optional[str] = None
    """Class-level default so instances built without ``init()`` stay valid."""

    @classmethod
    def get_settings_schema(cls) -> Dict[str, Any]:
        """Return a JSON Schema describing the required provider settings.

        The schema mandates ``api_key`` (string) as a required field,
        with optional ``base_url`` and ``timeout`` properties.
        """
        return {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "base_url": {"type": "string"},
                "timeout": {"type": "number", "minimum": 1},
                "reasoning_effort": {"type": "string"},
            },
            "required": ["api_key"],
            "additionalProperties": True,
        }

    @classmethod
    def check_settings_schema(cls, settings: Any) -> bool:
        """Validate that *settings* contains a non-empty ``api_key`` string.

        Returns ``True`` only when *settings* is a dict and its
        ``api_key`` value is a non-blank string; ``False`` otherwise.
        """
        if not isinstance(settings, dict):
            return False
        api_key = settings.get("api_key", "")
        return isinstance(api_key, str) and len(api_key.strip()) > 0

    async def init(self) -> None:
        """Initialise the ``AsyncOpenAI`` client from the current settings.

        Reads ``api_key``, ``base_url`` and ``timeout`` from
        ``self.settings``, stores the resulting client on ``self.client``,
        then refreshes ``model_list`` with the live model list fetched from
        the OpenAI API.
        """
        settings: Dict[str, Any] = self.settings or {}
        # noinspection PyAttributeOutsideInit
        self.client = AsyncOpenAI(
            api_key=settings.get("api_key", ""),
            base_url=settings.get("base_url", None),
            timeout=settings.get("timeout", 60),
        )
        self.reasoning_effort = normalize_reasoning_effort(
            settings.get("reasoning_effort")
        )
        self.model_list = await self.get_model_list()

    async def get_model_list(self) -> List[str]:
        """Fetch the available model ids from the OpenAI API.

        On success, ``self.model_list`` is replaced with the sorted ids
        reported by the API. On failure (e.g. network issues or an invalid
        key), a warning is logged and the built-in defaults returned by
        :meth:`get_model_list` are kept so the provider remains usable.
        """
        try:
            response: AsyncPage[Model] = await self.client.models.list()
        except Exception as e:
            if self.model_list is not None:
                # self.logger.warning(
                #   f"Failed to fetch model list from OpenAI API: {e}. "
                #   f"Using default model list: {self.model_list}"
                # )
                return self.model_list
            raise MitoCodeChatProviderModelError(
                "Failed to fetch OpenAI model list"
            ) from e
        model_ids = sorted([model.id async for model in response])
        if model_ids:
            self.model_list = model_ids
        return self.model_list

    @staticmethod
    async def _wrap_stream(stream: AsyncIterator[Any]) -> AsyncGenerator:
        """Yield each chunk from an OpenAI streaming response unchanged.

        Args:
            stream: The async iterator returned by the OpenAI SDK when
                the request is made with ``stream=True``.

        Yields:
            Each chunk object from *stream*, preserving the raw SDK types.
        """
        async for chunk in stream:
            yield chunk

    async def chat(
        self,
        model: str = "",
        tools: Optional[List[Dict]] = None,
        messages: Optional[List[Dict]] = None,
        stream: bool = True,
    ) -> AsyncGenerator | Dict:
        """Send a chat completion request.

        Args:
            model: Model name; defaults to `default_model` when empty.
            tools: OpenAI tool definitions; defaults to `default_tools` when
                `None`.
            messages: Full conversation history in OpenAI format.
            stream: Return an async chunk stream when true, otherwise a full
                completion dict.

        Returns:
            An `AsyncGenerator` of OpenAI chunks when `stream` is true, or the
            full completion as a dict.

        Raises:
            MitoCodeChatProviderModelError: If the model is unknown.
        """
        current_model = model or self.default_model
        if current_model not in self.model_list:
            raise MitoCodeChatProviderModelError(
                f"Model '{current_model}' not in available models: {self.model_list}"
            )

        current_messages: List[Dict[str, Any]] = messages or []

        req: Dict[str, Any] = {
            "model": current_model,
            "messages": current_messages,
        }
        effective_tools = tools if tools is not None else self.default_tools
        if effective_tools:
            req["tools"] = effective_tools
        if self.reasoning_effort:
            req["reasoning_effort"] = self.reasoning_effort

        if stream:
            req["stream"] = True
            api_stream = await self.client.chat.completions.create(**req)
            return self._wrap_stream(api_stream)

        completion = await self.client.chat.completions.create(**req)
        return completion.model_dump()
