"""Claude as the HuggingGPT controller.

awesome_chat.py builds the same message lists for every LLM backend. When the
backend is "anthropic", send_request() hands those messages to claude_request()
here instead of posting them to an OpenAI-style endpoint.

Differences from the OpenAI path:
  * Task planning and model selection use structured outputs (a JSON schema), so
    the reply is always valid JSON. The logit_bias / tiktoken tricks are not needed.
  * In model selection, the schema limits "id" to the candidate model ids, so
    Claude cannot invent a model name.
  * Refusals and truncated replies come back as errors instead of half-parsed text.

claude_request() keeps the old contract: it returns a string on success, and a
{"error": {"message": ...}} dict on failure.
"""

import json
import logging
import threading

import anthropic
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# The task types listed in the task-planning prompt (tprompt.parse_task).
TASK_TYPES = [
    "token-classification", "text2text-generation", "summarization", "translation",
    "question-answering", "conversational", "text-generation", "sentence-similarity",
    "tabular-classification", "object-detection", "image-classification", "image-to-image",
    "image-to-text", "text-to-image", "text-to-video", "visual-question-answering",
    "document-question-answering", "image-segmentation", "depth-estimation", "text-to-speech",
    "automatic-speech-recognition", "audio-to-audio", "audio-classification", "canny-control",
    "hed-control", "mlsd-control", "normal-control", "openpose-control", "canny-text-to-image",
    "depth-text-to-image", "hed-text-to-image", "mlsd-text-to-image", "normal-text-to-image",
    "openpose-text-to-image", "seg-text-to-image",
]

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": TASK_TYPES},
                    "id": {"type": "integer"},
                    "dep": {"type": "array", "items": {"type": "integer"}},
                    "args": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "image": {"type": "string"},
                            "audio": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["task", "id", "dep", "args"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["tasks"],
    "additionalProperties": False,
}

PLAN_INSTRUCTIONS = (
    "\n\nPut the task list in the `tasks` field of your JSON reply. Use dep [-1] for a task "
    "with no prerequisites. Leave out any args field the task does not use. If the request "
    "needs no tasks, return an empty list."
)


class _Args(BaseModel):
    text: str | None = None
    image: str | None = None
    audio: str | None = None


class _Task(BaseModel):
    task: str
    id: int
    dep: list[int] = Field(min_length=1)
    args: _Args


class _Plan(BaseModel):
    tasks: list[_Task]


class _Choice(BaseModel):
    id: str
    reason: str


def _choice_schema(candidate_ids):
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string", "enum": list(candidate_ids)},
            "reason": {"type": "string"},
        },
        "required": ["id", "reason"],
        "additionalProperties": False,
    }


class ClaudeError(Exception):
    pass


class ClaudeController:
    """One Anthropic client plus per-stage settings."""

    def __init__(self, api_key=None, model=DEFAULT_MODEL, effort=None, fallbacks=True,
                 max_tokens=16000, client=None):
        # With no api_key, the SDK resolves credentials itself (ANTHROPIC_API_KEY, an
        # `ant auth login` profile, ...).
        self.client = client or (anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic())
        self.model = model
        self.effort = {"parse_task": "medium", "choose_model": "low",
                       "response_results": "medium", "chitchat": "medium"}
        self.effort.update(effort or {})
        self.fallbacks = fallbacks
        self.max_tokens = max_tokens

    # -- low level -------------------------------------------------------

    def _call(self, stage, messages, schema=None):
        system = None
        if messages and messages[0]["role"] == "system":
            system, messages = messages[0]["content"], messages[1:]
        # Claude needs the first message to come from the user.
        while messages and messages[0]["role"] != "user":
            messages = messages[1:]
        if not messages:
            raise ClaudeError("no user message to send")

        output_config = {"effort": self.effort.get(stage, "medium")}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}

        kwargs = dict(model=self.model, max_tokens=self.max_tokens, messages=messages,
                      output_config=output_config)
        if system:
            kwargs["system"] = system
        if self.fallbacks:
            # On a safety decline, the API reruns the request on a fallback model it chooses.
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"

        try:
            response = self.client.beta.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise ClaudeError(f"Anthropic authentication failed: {e.message}") from e
        except anthropic.BadRequestError as e:
            raise ClaudeError(f"Anthropic rejected the request: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise ClaudeError(f"Anthropic rate limit hit: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise ClaudeError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise ClaudeError(f"Could not reach the Anthropic API: {e}") from e

        logger.debug(f"claude {stage}: stop_reason={response.stop_reason} usage={response.usage}")
        if response.stop_reason == "refusal":
            details = response.stop_details
            raise ClaudeError(f"Claude declined the request ({getattr(details, 'category', None)}).")
        if response.stop_reason == "max_tokens":
            raise ClaudeError("Claude's reply was cut off by max_tokens.")
        return "".join(b.text for b in response.content if b.type == "text").strip()

    # -- stages ------------------------------------------------------------

    def plan(self, messages):
        """Stage 1. Returns the task list in the format the scheduler expects."""
        messages = [dict(m) for m in messages]
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] += PLAN_INSTRUCTIONS
        text = self._call("parse_task", messages, PLAN_SCHEMA)
        try:
            plan = _Plan.model_validate_json(text)
        except ValidationError as e:
            raise ClaudeError(f"task plan did not match the schema: {e}") from e
        # The scheduler checks for keys with `"image" in args`, so leave out unset args.
        return [{"task": t.task, "id": t.id, "dep": t.dep,
                 "args": t.args.model_dump(exclude_none=True)} for t in plan.tasks]

    def choose(self, messages, candidate_ids):
        """Stage 2. Returns {"id": ..., "reason": ...} with id taken from candidate_ids."""
        if not candidate_ids:
            raise ClaudeError("no candidate models to choose from")
        text = self._call("choose_model", messages, _choice_schema(candidate_ids))
        try:
            choice = _Choice.model_validate_json(text)
        except ValidationError as e:
            raise ClaudeError(f"model choice did not match the schema: {e}") from e
        return choice.model_dump()

    def complete(self, stage, messages):
        """Stage 4 and chitchat: plain text."""
        return self._call(stage, messages)


_controllers = {}
_lock = threading.Lock()


def get_controller(api_key, **settings):
    """One controller per API key, shared by the scheduler's threads."""
    key = (api_key, settings.get("model"))
    with _lock:
        if key not in _controllers:
            _controllers[key] = ClaudeController(api_key=api_key, **settings)
        return _controllers[key]


def claude_request(data, settings):
    """Stand-in for send_request() when api_type == "anthropic"."""
    stage = data.get("stage", "chitchat")
    controller = get_controller(data.get("api_key"), **settings)
    try:
        if stage == "parse_task":
            return json.dumps(controller.plan(data["messages"]))
        if stage == "choose_model":
            return json.dumps(controller.choose(data["messages"], data.get("candidate_ids", [])))
        return controller.complete(stage, data["messages"])
    except ClaudeError as e:
        logger.warning(f"claude {stage} failed: {e}")
        return {"error": {"message": str(e)}}
