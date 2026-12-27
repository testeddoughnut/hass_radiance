"""Constants for the Radiance integration."""

from __future__ import annotations

import logging
from typing import Final

from .client import DEFAULT_AUDIO_CHAT_USER_PROMPT

DOMAIN: Final = "radiance"
LOGGER: Final = logging.getLogger(__package__)

# Server config entry keys
CONF_URL: Final = "url"
CONF_API_KEY: Final = "api_key"
CONF_CLEAR_API_KEY: Final = "clear_api_key"
CONF_SKIP_SSL_VALIDATION: Final = "skip_ssl_validation"
CONF_ENABLE_FLEET_MONITORING: Final = "enable_fleet_monitoring"

DEFAULT_NAME: Final = "Radiance"
DEFAULT_URL: Final = "http://localhost:8000"
DEFAULT_SKIP_SSL_VALIDATION: Final = False
DEFAULT_ENABLE_FLEET_MONITORING: Final = True
DEFAULT_SCAN_INTERVAL_SECONDS: Final = 30
DEFAULT_CONNECT_TIMEOUT: Final = 10.0
DEFAULT_REQUEST_TIMEOUT: Final = 300.0

# Config flow section keys
SECTION_ADVANCED_SETTINGS: Final = "advanced_settings"
SECTION_MODEL_SETTINGS: Final = "model_settings"
SECTION_REASONING_SETTINGS: Final = "reasoning_settings"
SECTION_IMAGE_SETTINGS: Final = "image_settings"
SECTION_SPEECH_SETTINGS: Final = "speech_settings"
SECTION_DEBUG_LOGGING: Final = "debug_logging"

# Subentry types
SUBENTRY_CONVERSATION: Final = "conversation"
SUBENTRY_AI_TASK_DATA: Final = "ai_task_data"
SUBENTRY_AI_TASK_EVALUATE: Final = "ai_task_evaluate"
SUBENTRY_TTS: Final = "tts"
SUBENTRY_STT: Final = "stt"

# Subentry default names
DEFAULT_CONVERSATION_NAME: Final = "Radiance Conversation"
DEFAULT_AI_TASK_NAME: Final = "Radiance AI Task"
DEFAULT_EVALUATION_NAME: Final = "Radiance Evaluation"
DEFAULT_TTS_NAME: Final = "Radiance TTS"
DEFAULT_STT_NAME: Final = "Radiance STT"

# Shared subentry keys
CONF_MODEL: Final = "model"
CONF_CHAT_MODEL: Final = "chat_model"
CONF_IMAGE_MODEL: Final = "image_model"
CONF_MAX_TOKENS: Final = "max_tokens"
CONF_MAX_HISTORY: Final = "max_history"
CONF_TEMPERATURE: Final = "temperature"
CONF_TOP_P: Final = "top_p"
CONF_THINKING_MODE: Final = "thinking_mode"
CONF_REASONING_EFFORT: Final = "reasoning_effort"
CONF_REASONING_MAX_TOKENS: Final = "reasoning_max_tokens"
CONF_PARALLEL_TOOL_CALLS: Final = "parallel_tool_calls"
CONF_SEND_SESSION_ID: Final = "send_session_id"
CONF_CONTINUE_CONVERSATION: Final = "continue_conversation"
CONF_PREWARM_MODE: Final = "prewarm_mode"
CONF_DEBUG_LOG_PROMPTS: Final = "debug_log_prompts"
CONF_DEBUG_LOG_TOOLS: Final = "debug_log_tools"
CONF_DEBUG_LOG_RESPONSES: Final = "debug_log_responses"

# Thinking mode options
THINKING_MODE_DEFAULT: Final = "default"
THINKING_MODE_OFF: Final = "off"
THINKING_MODE_EFFORT: Final = "effort"
REASONING_EFFORT_OPTIONS: Final[tuple[str, ...]] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)

# Prefix-cache prewarm modes
PREWARM_MODE_OFF: Final = "off"
PREWARM_MODE_WHEN_LOADED: Final = "when_loaded"
PREWARM_MODE_ALWAYS: Final = "always"
PREWARM_SUBENTRY_MODEL_KEYS: Final[dict[str, str]] = {
    SUBENTRY_CONVERSATION: CONF_MODEL,
    SUBENTRY_AI_TASK_DATA: CONF_CHAT_MODEL,
    SUBENTRY_STT: CONF_MODEL,
}

# Image generation options
CONF_IMAGE_SIZE: Final = "image_size"
CONF_IMAGE_STEPS: Final = "image_steps"
CONF_IMAGE_GUIDANCE: Final = "image_guidance"
DEFAULT_IMAGE_SIZE: Final = "auto"
IMAGE_SIZE_PRESETS: Final[tuple[str, ...]] = (
    "auto",
    "512x512",
    "768x768",
    "1024x1024",
    "1024x768",
    "768x1024",
    "1280x720",
    "720x1280",
)

# TTS options
CONF_VOICE: Final = "voice"
CONF_INSTRUCTIONS: Final = "instructions"
CONF_SPLIT_GRANULARITY: Final = "split_granularity"
CONF_STREAMING: Final = "streaming"
CONF_LANGUAGE: Final = "language"

SPLIT_GRANULARITY_CLAUSE: Final = "clause"
SPLIT_GRANULARITY_SENTENCE: Final = "sentence"
SPLIT_GRANULARITY_NONE: Final = "none"
DEFAULT_SPLIT_GRANULARITY: Final = SPLIT_GRANULARITY_CLAUSE
DEFAULT_TTS_STREAMING: Final = True

# STT options
CONF_STT_MODE: Final = "mode"
STT_MODE_REALTIME: Final = "realtime"
STT_MODE_BATCH: Final = "batch"
STT_MODE_CHAT: Final = "chat"
DEFAULT_STT_MODE: Final = STT_MODE_REALTIME
CONF_STT_LANGUAGE_MODE: Final = "language_mode"
STT_LANGUAGE_MODE_AUTO: Final = "auto"
STT_LANGUAGE_MODE_PIPELINE: Final = "pipeline"
STT_LANGUAGE_MODE_CUSTOM: Final = "custom"
DEFAULT_STT_LANGUAGE_MODE: Final = STT_LANGUAGE_MODE_AUTO
CONF_STT_PROMPT: Final = "prompt"
CONF_STT_CHAT_PROMPT: Final = "chat_prompt"
DEFAULT_STT_CHAT_PROMPT: Final = (
    "Speech-to-text transcription. "
    "Output the complete verbatim transcript of all words spoken in the audio."
)
DEFAULT_STT_CHAT_USER_PROMPT: Final = DEFAULT_AUDIO_CHAT_USER_PROMPT
DEFAULT_STT_CHAT_TEMPERATURE: Final = 0.0
DEFAULT_STT_CHAT_MAX_TOKENS: Final = 512
CONF_STT_KEYWORDS: Final = "keywords"
CONF_STT_DELAY: Final = "delay"
CONF_STT_PRESEED_TARGETS: Final = "preseed_targets"
DEFAULT_STT_DELAY: Final = "medium"
STT_DELAY_OPTIONS: Final[tuple[str, ...]] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)

# Conversation / LLM defaults
DEFAULT_MAX_HISTORY: Final = 20
DEFAULT_PARALLEL_TOOL_CALLS: Final = True
DEFAULT_SEND_SESSION_ID: Final = True
DEFAULT_CONTINUE_CONVERSATION: Final = True
DEFAULT_PREWARM_MODE: Final = PREWARM_MODE_OFF
DEFAULT_DEBUG_LOG_PROMPTS: Final = False
DEFAULT_DEBUG_LOG_TOOLS: Final = False
DEFAULT_DEBUG_LOG_RESPONSES: Final = False
MAX_TOOL_ITERATIONS: Final = 10

# Domain services
SERVICE_WARM_CACHE: Final = "warm_cache"
ATTR_SATELLITE_DEVICE_ID: Final = "satellite_device_id"
