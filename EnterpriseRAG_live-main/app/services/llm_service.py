import logging

from openai import OpenAI

from app.config import settings
from app.services.provider_retry import retry_rate_limited_call

logger = logging.getLogger(__name__)


def _client(api_key: str) -> OpenAI:
    """Create an OpenAI-compatible client configured for Groq.

    SDK retries are disabled because provider retries and model fallback are
    coordinated explicitly by this module.
    """
    return OpenAI(
        api_key=api_key,
        base_url=settings.groq_base_url,
        max_retries=0,
    )


def _is_transient_provider_error(exc: Exception) -> bool:
    """Return whether a provider error is eligible for model fallback.

    Rate limits and temporary server failures are treated as transient;
    authentication, request-validation, and other client errors are not.
    """
    status = getattr(exc, "status_code", None)
    return status == 429 or status in (500, 502, 503, 504)


def _generate_completion(
    system_prompt: str,
    user_message: str,
    model: str,
    temperature: float,
    json_mode: bool,
):
    """Request a chat completion, retrying transient failures before fallback.

    Args:
        system_prompt: Instructions that define the assistant's role and rules.
        user_message: User content to send with the system prompt.
        model: Primary Groq model identifier.
        temperature: Sampling temperature for the completion.
        json_mode: Request a JSON object response when true.

    Returns:
        The provider's chat-completion response.

    Raises:
        ValueError: If ``GROQ_API_KEY`` is not configured.
        Exception: If the provider request fails and fallback also fails, or
            if the original error is not eligible for fallback.

    """
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY must be configured to generate text")

    def request(client: OpenAI, requested_model: str):
        """Send one completion request through the bounded retry helper."""
        parameters = {
            "model": requested_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": temperature,
        }
        if json_mode:
            parameters["response_format"] = {"type": "json_object"}
        return retry_rate_limited_call(
            lambda: client.chat.completions.create(**parameters),
            "Groq text generation",
        )

    try:
        return request(_client(settings.groq_api_key), model)
    except Exception as exc:
        fallback_model = settings.llm_model_fallback
        if not _is_transient_provider_error(exc) or model == fallback_model:
            raise

        fallback_key = settings.groq_fallback_api_key or settings.groq_api_key
        logger.warning(
            "Groq model %s failed with a transient provider error; trying fallback %s",
            model,
            fallback_model,
        )
        return request(_client(fallback_key), fallback_model)


def generate(system_prompt: str, user_message: str, model: str | None = None, temperature: float = 0.0) -> dict:
    """Generate a regular text response with the configured answer model.

    Args:
        system_prompt: Instructions that define the assistant's role and rules.
        user_message: User content to answer.
        model: Optional model override; defaults to ``LLM_MODEL_ANSWER``.
        temperature: Sampling temperature passed to the selected model.

    Returns:
        A dictionary containing response ``text`` and token ``usage`` counts.
        Usage counts are zero when the provider omits usage metadata.

    """
    if model is None:
        model = settings.llm_model_answer

    response = _generate_completion(
        system_prompt,
        user_message,
        model,
        temperature,
        json_mode=False,
    )

    text = response.choices[0].message.content or ""

    usage = {
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
        "total_tokens": response.usage.total_tokens if response.usage else 0,
    }

    return {"text": text, "usage": usage}

def generate_with_json(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    temperature: float = 0.0,
) -> dict:
    """Generate a response requested in JSON object mode.

    Args:
        system_prompt: Instructions describing the required JSON content.
        user_message: Input data or question to process.
        model: Optional model override; defaults to ``LLM_MODEL_GRADER``.
        temperature: Sampling temperature passed to the selected model.

    Returns:
        A dictionary containing the JSON response as ``text`` and token
        ``usage`` counts. The caller remains responsible for parsing and
        validating the returned JSON.

    """
    if model is None:
        model = settings.llm_model_grader

    response = _generate_completion(
        system_prompt,
        user_message,
        model,
        temperature,
        json_mode=True,
    )
    text = response.choices[0].message.content or ""
    usage = {
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
        "total_tokens": response.usage.total_tokens if response.usage else 0,
    }
    return {"text": text, "usage": usage}
