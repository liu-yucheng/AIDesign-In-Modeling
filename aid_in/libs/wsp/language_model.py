"""OpenAI-compatible language model planner for weight-space programs."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import os
import typing
import urllib.error
import urllib.request

from aid_in.libs.wsp import defaults, operations


class LanguageModelConfiguration:
    """Connection settings of an OpenAI-compatible chat completion service."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout_seconds: float = defaults.DEFAULT_LANGUAGE_MODEL_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the language model configuration.

        Args:
            base_url (str): Service base URL.
            api_key (str): Service API key.
            model_name (str): Model name.
            timeout_seconds (float): Request timeout in seconds.
        """
        self.base_url = str(base_url).rstrip("/")
        """Service base URL."""
        self.api_key = str(api_key)
        """Service API key."""
        self.model_name = str(model_name)
        """Model name."""
        self.timeout_seconds = float(timeout_seconds)
        """Request timeout in seconds."""


def load_language_model_configuration(
    environment: typing.Union[dict, None] = None,
) -> LanguageModelConfiguration:
    """Load language model configuration from environment variables.

    Args:
        environment (dict | None): Optional environment mapping; defaults to `os.environ`.

    Returns:
        LanguageModelConfiguration: Loaded configuration.

    Raises:
        ValueError: If the API key is absent or the timeout is invalid.
    """
    source_environment = os.environ if environment is None else environment
    base_url = str(
        source_environment.get(
            defaults.LANGUAGE_MODEL_BASE_URL_ENVIRONMENT_NAME,
            defaults.DEFAULT_LANGUAGE_MODEL_BASE_URL,
        )
    ).strip()
    api_key = str(source_environment.get(defaults.LANGUAGE_MODEL_API_KEY_ENVIRONMENT_NAME, "")).strip()
    model_name = str(
        source_environment.get(
            defaults.LANGUAGE_MODEL_NAME_ENVIRONMENT_NAME,
            defaults.DEFAULT_LANGUAGE_MODEL_NAME,
        )
    ).strip()

    if len(api_key) <= 0:
        raise ValueError(
            "Language model API key is missing; set the environment variable "
            f"{defaults.LANGUAGE_MODEL_API_KEY_ENVIRONMENT_NAME}"
        )

    timeout_text = str(
        source_environment.get(
            defaults.LANGUAGE_MODEL_TIMEOUT_ENVIRONMENT_NAME,
            defaults.DEFAULT_LANGUAGE_MODEL_TIMEOUT_SECONDS,
        )
    ).strip()
    try:
        timeout_seconds = float(timeout_text)
    except ValueError as conversion_error:
        raise ValueError(
            f"{defaults.LANGUAGE_MODEL_TIMEOUT_ENVIRONMENT_NAME} must be a number: {timeout_text}"
        ) from conversion_error

    if timeout_seconds <= 0.0:
        raise ValueError(f"{defaults.LANGUAGE_MODEL_TIMEOUT_ENVIRONMENT_NAME} must be positive")

    result = LanguageModelConfiguration(base_url, api_key, model_name, timeout_seconds)
    return result


def _chat_completion_endpoint(base_url: str) -> str:
    """Build the chat completion endpoint URL from a base URL.

    Args:
        base_url (str): Service base URL.

    Returns:
        str: Chat completion endpoint URL.
    """
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        result = normalized
    else:
        result = normalized + "/chat/completions"
    return result


def chat_completion(
    messages: list[dict],
    configuration: LanguageModelConfiguration,
    complete_function: typing.Union[typing.Callable, None] = None,
    temperature: float = 0.0,
) -> str:
    """Request one chat completion and return the message text.

    Args:
        messages (list[dict]): Chat message dictionaries.
        configuration (LanguageModelConfiguration): Service configuration.
        complete_function (typing.Callable | None): Optional injected completion function.
        temperature (float): Sampling temperature.

    Returns:
        str: Assistant message text.

    Raises:
        RuntimeError: If the service request fails or returns no message text.
    """
    if complete_function is not None:
        result = str(complete_function(messages, configuration))
        return result

    endpoint = _chat_completion_endpoint(configuration.base_url)
    request_body = {
        "model": configuration.model_name,
        "messages": messages,
        "temperature": float(temperature),
    }
    request_data = json.dumps(request_body).encode("utf-8")
    request_headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {configuration.api_key}",
    }
    request = urllib.request.Request(endpoint, data=request_data, headers=request_headers, method="POST")

    try:
        with urllib.request.urlopen(request, timeout=configuration.timeout_seconds) as response:
            response_text = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as http_error:
        error_body = ""
        try:
            error_body = http_error.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        raise RuntimeError(f"Language model request failed with HTTP {http_error.code}: {error_body}") from http_error
    except urllib.error.URLError as url_error:
        raise RuntimeError(f"Language model request failed: {url_error}") from url_error
    except TimeoutError as timeout_error:
        raise RuntimeError(f"Language model request timed out: {timeout_error}") from timeout_error

    try:
        response_data = json.loads(response_text)
        content = response_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as response_error:
        raise RuntimeError(f"Language model response is not a valid chat completion: {response_text[:500]}") from (
            response_error
        )

    if not isinstance(content, str):
        raise RuntimeError("Language model response message content is not text")
    result = content
    return result


def extract_json_object(text: str) -> dict:
    """Extract the first JSON object from a language model response.

    Args:
        text (str): Response text that can contain code fences or surrounding prose.

    Returns:
        dict: Parsed JSON object.

    Raises:
        ValueError: If the response contains no JSON object.
    """
    if not isinstance(text, str):
        raise ValueError("Language model response is not text")

    candidate_text = text.strip()
    if "```" in candidate_text:
        fence_lines = candidate_text.splitlines()
        stripped_lines = [line for line in fence_lines if not line.strip().startswith("```")]
        candidate_text = "\n".join(stripped_lines).strip()

    decoder = json.JSONDecoder()
    search_start = 0

    while True:
        object_start = candidate_text.find("{", search_start)
        if object_start < 0:
            break
        try:
            parsed_value, _ = decoder.raw_decode(candidate_text, object_start)
        except json.JSONDecodeError:
            search_start = object_start + 1
            continue
        if isinstance(parsed_value, dict):
            return parsed_value
        search_start = object_start + 1

    raise ValueError(f"Language model response contains no JSON object: {candidate_text[:500]}")


def build_system_prompt() -> str:
    """Build the system prompt for the weight-space programming planner.

    Returns:
        str: System prompt text.
    """
    operation_reference = operations.format_operation_reference()
    example_program = json.dumps(operations.get_operation_schema()["example_program"], indent=2)
    prompt = (
        "You are a weight-space programming agent. "
        "You directly edit the weights of a pre-trained GAN, DDPM, DiT, or FM model without any gradient descent "
        "or training loop.\n\n"
        "Read the model summary and tensor catalog. "
        "Choose tensor names and operations that implement the user instruction. "
        "Prefer small, targeted edits and explain the intent in the description field. "
        "Use guards to preserve unrelated tensors and to bound the change size. "
        "All tensor patterns are regular expressions searched in tensor names.\n\n"
        f"{operation_reference}\n\n"
        f"Example program JSON:\n{example_program}\n\n"
        "Return only one JSON object. "
        "The object must be a weight-space program with an operations list. "
        "You may include a short analysis field. "
        "If the instruction needs no further edit, return "
        '{"done": true, "analysis": "reason", "operations": []}. '
        "Do not wrap the JSON in prose."
    )
    return prompt


def build_user_prompt(
    instruction: str,
    model_summary: dict,
    history: typing.Union[list, None] = None,
    feedback: typing.Union[dict, None] = None,
) -> str:
    """Build the user prompt for the weight-space programming planner.

    Args:
        instruction (str): Natural-language editing instruction.
        model_summary (dict): Model summary from `build_model_summary`.
        history (list | None): Previous iteration summaries.
        feedback (dict | None): Feedback from the previous iteration.

    Returns:
        str: User prompt text.
    """
    prompt_data = {
        "instruction": str(instruction),
        "model_summary": model_summary,
        "previous_iterations": history if history is not None else [],
        "feedback": feedback if feedback is not None else {},
    }
    result = json.dumps(prompt_data, indent=2, ensure_ascii=False, default=str)
    return result


class LanguageModelPlanner:
    """Planner that asks a chat completion model for a weight-space program."""

    def __init__(
        self,
        configuration: typing.Union[LanguageModelConfiguration, None] = None,
        complete_function: typing.Union[typing.Callable, None] = None,
        temperature: float = 0.0,
    ) -> None:
        """Initialize the planner.

        Args:
            configuration (LanguageModelConfiguration | None): Optional service configuration.
            complete_function (typing.Callable | None): Optional injected completion function.
            temperature (float): Sampling temperature.
        """
        self.configuration = configuration
        """Service configuration; it can be None when a completion function is injected."""
        self.complete_function = complete_function
        """Optional injected completion function."""
        self.temperature = float(temperature)
        """Sampling temperature."""

    def propose_program(
        self,
        instruction: str,
        model_summary: dict,
        history: typing.Union[list, None] = None,
        feedback: typing.Union[dict, None] = None,
    ) -> dict:
        """Ask the language model for the next weight-space program.

        Args:
            instruction (str): Natural-language editing instruction.
            model_summary (dict): Model summary from `build_model_summary`.
            history (list | None): Previous iteration summaries.
            feedback (dict | None): Feedback from the previous iteration.

        Returns:
            dict: Parsed JSON response object.
        """
        configuration = self.configuration
        if configuration is None:
            if self.complete_function is None:
                configuration = load_language_model_configuration()
            else:
                configuration = LanguageModelConfiguration("http://localhost", "injected", "injected")

        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_prompt(instruction, model_summary, history, feedback)},
        ]
        response_text = chat_completion(
            messages,
            configuration,
            complete_function=self.complete_function,
            temperature=self.temperature,
        )
        result = extract_json_object(response_text)
        return result
