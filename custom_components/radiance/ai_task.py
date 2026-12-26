"""AI Task platform for Radiance (data, image gen/edit, and decision evaluation)."""

from __future__ import annotations

import base64
import io
from json import JSONDecodeError
import logging
import time
from typing import TYPE_CHECKING, Any, override

from homeassistant.components import ai_task, conversation
from homeassistant.components.ai_task.const import DEFAULT_SYSTEM_PROMPT
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.json import json_dumps
from homeassistant.util.json import json_loads
from PIL import Image

from .client import RadianceError, normalize_size
from .const import (
    CONF_CHAT_MODEL,
    CONF_IMAGE_GUIDANCE,
    CONF_IMAGE_MODEL,
    CONF_IMAGE_SIZE,
    CONF_IMAGE_STEPS,
    CONF_MODEL,
    DEFAULT_IMAGE_SIZE,
    LOGGER,
    SUBENTRY_AI_TASK_DATA,
    SUBENTRY_AI_TASK_EVALUATE,
)
from .entity import (
    PrewarmPayload,
    RadianceBaseLLMEntity,
    RadiancePrewarmEntity,
    async_render_chat_log_prewarm,
)

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import RadianceConfigEntry

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: RadianceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Radiance AI Task and Evaluation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type == SUBENTRY_AI_TASK_DATA:
            entity: ai_task.AITaskEntity = RadianceAITaskEntity(config_entry, subentry)
        elif subentry.subentry_type == SUBENTRY_AI_TASK_EVALUATE:
            entity = RadianceEvaluationEntity(config_entry, subentry)
        else:
            continue
        async_add_entities([entity], config_subentry_id=subentry.subentry_id)


def _decode_image_info(b64_string: str) -> tuple[bytes, int | None, int | None, str]:
    """Decode base64 image and inspect dimensions/MIME in executor."""
    if b64_string.startswith("data:image/") and "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    with Image.open(io.BytesIO(img_bytes)) as img:
        width, height = img.size
        mime_type = img.get_format_mimetype() or "image/png"
    return img_bytes, width, height, mime_type


def _read_image_files(
    attachments: list[conversation.Attachment],
) -> list[tuple[str, bytes, str]]:
    """Read image attachments for multipart /v1/images/edits in executor."""
    files: list[tuple[str, bytes, str]] = []
    for attachment in attachments:
        mime = attachment.mime_type.partition(";")[0].strip().lower()
        if not mime.startswith("image/"):
            raise HomeAssistantError(
                f"Unsupported attachment type for image editing: {attachment.mime_type}"
            )
        try:
            raw = attachment.path.read_bytes()
        except OSError as err:
            raise HomeAssistantError(
                f"Failed to read image attachment {attachment.path.name}: {err}"
            ) from err
        files.append((attachment.path.name, raw, mime))
    return files


def _read_decision_images(
    attachments: list[conversation.Attachment],
) -> list[str]:
    """Read image attachments as base64 data URLs for /v1/systemone in executor."""
    data_urls: list[str] = []
    for attachment in attachments:
        mime = attachment.mime_type.partition(";")[0].strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if not mime.startswith("image/"):
            raise HomeAssistantError(
                f"Unsupported attachment type for decision models: {attachment.mime_type}"
            )
        try:
            raw = attachment.path.read_bytes()
        except OSError as err:
            raise HomeAssistantError(
                f"Failed to read evaluation attachment {attachment.path.name}: {err}"
            ) from err
        encoded = base64.b64encode(raw).decode("ascii")
        data_urls.append(f"data:{mime};base64,{encoded}")
    return data_urls


def _parse_systemone_answer(
    question: ai_task.EvaluationQuestion,
    answer: dict[str, Any],
) -> ai_task.EvaluationAnswer:
    """Convert one Radiance /v1/systemone answer into an HA EvaluationAnswer."""
    if question["type"] == "noul":
        if answer.get("type", "noul") != "noul":
            raise ValueError(f"Expected noul answer, got {answer.get('type')}")
        return ai_task.NoulAnswer(noul=float(answer["noul"]))

    if question["type"] == "choice":
        if answer.get("type", "choice") != "choice":
            raise ValueError(f"Expected choice answer, got {answer.get('type')}")
        raw_probs = answer["probabilities"]
        probabilities = {
            option: float(raw_probs[option]) for option in question["criteria"]
        }
        choice = str(answer["choice"])
        if choice not in probabilities:
            raise ValueError(f"Unknown choice {choice!r}")
        return ai_task.ChoiceAnswer(choice=choice, probabilities=probabilities)

    # Score question
    if answer.get("type", "score") != "score":
        raise ValueError(f"Expected score answer, got {answer.get('type')}")
    levels = range(len(question["criteria"]))
    raw_probs = answer["probabilities"]
    if isinstance(raw_probs, dict):
        prob_list = [float(raw_probs[str(level)]) for level in levels]
    elif isinstance(raw_probs, list) and len(raw_probs) == len(levels):
        prob_list = [float(p) for p in raw_probs]
    else:
        raise ValueError("Score probabilities do not match criteria levels")
    return ai_task.ScoreAnswer(
        score=float(answer["score"]),
        probabilities=prob_list,
    )


class RadianceAITaskEntity(ai_task.AITaskEntity, RadiancePrewarmEntity):
    """Radiance AI Task entity supporting data, image generation, and pre-warming."""

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the AI Task entity."""
        super().__init__(entry, subentry, model_key=CONF_CHAT_MODEL)

    @property
    @override
    def supported_features(self) -> ai_task.AITaskEntityFeature:
        """Return dynamically resolved AI Task features."""
        features = ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        if self._chat_model_id:
            features |= ai_task.AITaskEntityFeature.GENERATE_DATA
        if self._image_model_id:
            features |= ai_task.AITaskEntityFeature.GENERATE_IMAGE
        return features

    @property
    def _chat_model_id(self) -> str | None:
        configured = self.subentry.data.get(CONF_CHAT_MODEL)
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        return None

    @property
    def _image_model_id(self) -> str | None:
        configured = self.subentry.data.get(CONF_IMAGE_MODEL)
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        if chat_model := self._chat_model_id:
            card = self.entry.runtime_data.coordinator.get_model_card(chat_model)
            if card is not None and card.capabilities.image_generation:
                return chat_model
        return None

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose prefix-cache attributes only when a chat model is configured."""
        if not self._chat_model_id:
            return {"model": self.model_id}
        return super().extra_state_attributes

    @override
    async def async_added_to_hass(self) -> None:
        """Register for prefix-cache pre-warming only when a chat model is configured."""
        if not self._chat_model_id:
            await RadianceBaseLLMEntity.async_added_to_hass(self)
            return
        await super().async_added_to_hass()

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Clean up pre-warm hooks if registered."""
        if not self._chat_model_id:
            await RadianceBaseLLMEntity.async_will_remove_from_hass(self)
            return
        await super().async_will_remove_from_hass()

    @override
    async def _async_build_prewarm_payload(
        self,
        *,
        device_id: str | None = None,
    ) -> PrewarmPayload | None:
        """Render the system prompt and tools used by AI Task data generation."""
        if not self._chat_model_id:
            return None
        options = self.subentry.data
        warm_context = llm.LLMContext(
            platform=self.platform.domain,
            context=None,
            language=None,
            assistant=ai_task.DOMAIN,
            device_id=device_id,
            agent_id=self.entity_id,
        )
        return await async_render_chat_log_prewarm(
            self.hass,
            warm_context,
            llm_hass_api=options.get(CONF_LLM_HASS_API),
            prompt=DEFAULT_SYSTEM_PROMPT,
            extra_system_prompt=None,
            options=options,
        )

    @override
    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle an AI Task data generation request."""
        if not self._chat_model_id:
            raise HomeAssistantError(
                "No chat model is configured on this Radiance AI Task entity"
            )
        if not chat_log.llm_api and (
            configured_apis := self.subentry.data.get(CONF_LLM_HASS_API)
        ):
            # Allow subentry-level tools when the caller didn't explicitly supply one
            await chat_log.async_provide_llm_data(
                llm.LLMContext(
                    platform=self.platform.domain,
                    context=self._context,
                    language=None,
                    assistant=ai_task.DOMAIN,
                    device_id=None,
                    agent_id=self.entity_id,
                ),
                configured_apis,
                DEFAULT_SYSTEM_PROMPT,
                None,
            )

        await self._async_handle_chat_log(
            chat_log,
            structure_name=task.name,
            structure=task.structure,
        )

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                "Last content in chat log is not an AssistantContent"
            )

        text = chat_log.content[-1].content or ""
        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )

        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            LOGGER.error(
                "Failed to parse structured JSON from Radiance: %s. Text: %s",
                err,
                text,
            )
            raise HomeAssistantError(
                "Error parsing structured JSON response from Radiance"
            ) from err

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )

    @override
    async def _async_generate_image(
        self,
        task: ai_task.GenImageTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenImageTaskResult:
        """Handle an AI Task image generation or attachment-based edit."""
        image_model = self._image_model_id
        if not image_model:
            raise HomeAssistantError(
                "No image generation model is configured on this Radiance AI Task entity"
            )

        client = self.entry.runtime_data.client
        card = self.entry.runtime_data.coordinator.get_model_card(image_model)
        caps = card.capabilities if card else None

        size = str(self.subentry.data.get(CONF_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        raw_steps = self.subentry.data.get(CONF_IMAGE_STEPS)
        steps = int(raw_steps) if raw_steps else None
        raw_guidance = self.subentry.data.get(CONF_IMAGE_GUIDANCE)
        guidance = float(raw_guidance) if raw_guidance is not None else None
        mode = "edit" if task.attachments else "generate"
        started = time.perf_counter()

        try:
            resolved_size = normalize_size(size, caps)
            if LOGGER.isEnabledFor(logging.DEBUG):
                fixed_steps = caps.image_fixed_steps if caps else None
                effective_steps = None if fixed_steps is not None else steps
                LOGGER.debug(
                    "Radiance image %s request for %s (model=%s, size=%s->%s, "
                    "steps=%s, fixed_steps=%s, guidance=%s, attachments=%d)",
                    mode,
                    self.entity_id,
                    image_model,
                    size,
                    resolved_size,
                    effective_steps,
                    fixed_steps,
                    guidance,
                    len(task.attachments) if task.attachments else 0,
                )
                if self._debug_log_prompts:
                    att_names = (
                        [att.path.name for att in task.attachments]
                        if task.attachments
                        else []
                    )
                    LOGGER.debug(
                        "Radiance image %s prompt for %s (model=%s, attachments=%s): %s",
                        mode,
                        self.entity_id,
                        image_model,
                        att_names,
                        task.instructions,
                    )

            if task.attachments:
                files = await self.hass.async_add_executor_job(
                    _read_image_files, task.attachments
                )
                images = await client.edit_image(
                    image_model,
                    task.instructions,
                    files,
                    size=size,
                    steps=steps,
                    guidance_scale=guidance,
                    caps=caps,
                )
            else:
                images = await client.generate_image(
                    image_model,
                    task.instructions,
                    size=size,
                    steps=steps,
                    guidance_scale=guidance,
                    caps=caps,
                )
        except (RadianceError, ValueError) as err:
            msg = err.message if isinstance(err, RadianceError) else str(err)
            raise HomeAssistantError(
                f"Radiance image generation failed: {msg}"
            ) from err

        first = images[0]
        try:
            (
                img_bytes,
                width,
                height,
                mime_type,
            ) = await self.hass.async_add_executor_job(
                _decode_image_info, first.b64_json
            )
        except Exception as err:
            raise HomeAssistantError(
                f"Failed to decode generated image from Radiance: {err}"
            ) from err

        if LOGGER.isEnabledFor(logging.DEBUG):
            duration_ms = round((time.perf_counter() - started) * 1000)
            LOGGER.debug(
                "Radiance image %s completed for %s (model=%s, duration_ms=%d, "
                "output=%sx%s %s, bytes=%d)",
                mode,
                self.entity_id,
                image_model,
                duration_ms,
                width,
                height,
                mime_type,
                len(img_bytes),
            )
            if self._debug_log_responses and first.revised_prompt:
                LOGGER.debug(
                    "Radiance image revised_prompt for %s (model=%s): %s",
                    self.entity_id,
                    image_model,
                    first.revised_prompt,
                )

        return ai_task.GenImageTaskResult(
            image_data=img_bytes,
            conversation_id=chat_log.conversation_id,
            mime_type=mime_type,
            width=width,
            height=height,
            model=image_model,
            revised_prompt=first.revised_prompt,
        )


class RadianceEvaluationEntity(ai_task.AITaskEntity, RadianceBaseLLMEntity):
    """Radiance decision-model evaluation entity backed by POST /v1/systemone."""

    _attr_supported_features = (
        ai_task.AITaskEntityFeature.EVALUATE
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
    )

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the decision evaluation entity."""
        super().__init__(entry, subentry, model_key=CONF_MODEL)

    @override
    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Evaluate typed questions via Radiance's /v1/systemone endpoint."""
        images: list[str] | None = None
        if task.attachments:
            images = await self.hass.async_add_executor_job(
                _read_decision_images, task.attachments
            )

        questions_dict = dict(task.questions)
        started = time.perf_counter()
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "Radiance evaluation request for %s (model=%s, questions=%d, attachments=%d)",
                self.entity_id,
                self.model_id,
                len(questions_dict),
                len(images) if images else 0,
            )
            if self._debug_log_prompts:
                LOGGER.debug(
                    "Radiance evaluation inputs for %s (model=%s): state=%s questions=%s",
                    self.entity_id,
                    self.model_id,
                    json_dumps(task.state),
                    json_dumps(questions_dict),
                )

        try:
            response = await self.entry.runtime_data.client.evaluate_decision(
                self.model_id,
                task.state,
                questions_dict,
                images=images,
            )
        except RadianceError as err:
            raise HomeAssistantError(
                f"Radiance decision evaluation failed: {err.message}"
            ) from err

        raw_answers = response.get("answers")
        if not isinstance(raw_answers, dict):
            raise HomeAssistantError(
                "Radiance decision response did not contain an 'answers' object"
            )

        parsed: dict[str, ai_task.EvaluationAnswer] = {}
        for q_id, question in task.questions.items():
            if q_id not in raw_answers or not isinstance(raw_answers[q_id], dict):
                raise HomeAssistantError(
                    f"Radiance decision model did not answer question '{q_id}'"
                )
            try:
                parsed[q_id] = _parse_systemone_answer(question, raw_answers[q_id])
            except (KeyError, TypeError, ValueError) as err:
                raise HomeAssistantError(
                    f"Radiance returned an invalid answer for '{q_id}': {err}"
                ) from err

        if LOGGER.isEnabledFor(logging.DEBUG):
            duration_ms = round((time.perf_counter() - started) * 1000)
            LOGGER.debug(
                "Radiance evaluation completed for %s (model=%s, duration_ms=%d, answers=%d)",
                self.entity_id,
                self.model_id,
                duration_ms,
                len(parsed),
            )
            if self._debug_log_responses:
                LOGGER.debug(
                    "Radiance evaluation answers for %s (model=%s): %s",
                    self.entity_id,
                    self.model_id,
                    json_dumps(raw_answers),
                )

        return ai_task.EvaluationTaskResult(answers=parsed)
