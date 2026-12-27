"""DataUpdateCoordinator for Radiance fleet, health, and model discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING

from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed

from .client import (
    AudioVoices,
    FleetStatus,
    HealthStatus,
    ModelCard,
    RadianceAuthError,
    RadianceClient,
    RadianceConnectionError,
    RadianceError,
    ServerVersion,
)
from .client.models import RESIDENT_STATES
from .const import DEFAULT_SCAN_INTERVAL_SECONDS, DOMAIN, LOGGER

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant


@dataclass(slots=True)
class RadianceCoordinatorData:
    """Snapshot of Radiance server state."""

    version: ServerVersion
    health: HealthStatus
    models: dict[str, ModelCard]
    fleet: FleetStatus | None = None
    fleet_access_denied: bool = False
    boot_generation: int = 0
    model_generations: dict[str, tuple[int, int]] = field(default_factory=dict)


class RadianceCoordinator(DataUpdateCoordinator[RadianceCoordinatorData]):
    """Coordinator polling Radiance /health, /v1/models, and optionally /admin/fleet."""

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry: ConfigEntry,
        client: RadianceClient,
        version: ServerVersion,
        *,
        enable_fleet_monitoring: bool = True,
    ) -> None:
        """Initialize the Radiance coordinator."""
        super().__init__(
            hass,
            LOGGER,
            config_entry=config_entry,
            name=f"{DOMAIN}_{config_entry.entry_id}",
            update_interval=timedelta(seconds=DEFAULT_SCAN_INTERVAL_SECONDS),
        )
        self.client = client
        self.server_version = version
        self.enable_fleet_monitoring = enable_fleet_monitoring
        self._fleet_access_denied = False
        self._last_uptime_s: float | None = None
        self._was_unavailable = False
        self._boot_generation = 0
        self._model_state_generations: dict[str, int] = {}
        self._last_model_states: dict[str, str | None] = {}
        self._voices_cache: dict[str, AudioVoices] = {}

    async def _async_update_data(self) -> RadianceCoordinatorData:
        """Fetch latest health, models, and fleet status from Radiance."""
        try:
            health = await self.client.get_health()
            model_list = await self.client.list_models()
        except RadianceAuthError as err:
            raise ConfigEntryAuthFailed(
                f"Authentication failed for Radiance at {self.client.base_url}: {err}"
            ) from err
        except (RadianceConnectionError, RadianceError) as err:
            self._was_unavailable = True
            raise UpdateFailed(
                f"Failed to communicate with Radiance at {self.client.base_url}: {err}"
            ) from err

        models = {card.id: card for card in model_list}

        fleet: FleetStatus | None = None
        if self.enable_fleet_monitoring and not self._fleet_access_denied:
            try:
                fleet = await self.client.get_fleet()
            except RadianceAuthError:
                self._fleet_access_denied = True
                LOGGER.warning(
                    "Radiance /admin/fleet returned unauthorized at %s; "
                    "continuing with /v1/models and /health only. Configure an API "
                    "key to enable GPU and fleet monitoring.",
                    self.client.base_url,
                )
            except RadianceError as err:
                # Single-model servers or older versions may return 404 for /admin/fleet
                if err.status == 404:
                    self._fleet_access_denied = True
                    LOGGER.debug(
                        "Radiance at %s does not expose /admin/fleet (single-model mode)",
                        self.client.base_url,
                    )
                else:
                    LOGGER.debug("Transient /admin/fleet error: %s", err)

        # Detect Radiance server restart via uptime drop, or recovery from outage
        if fleet is not None:
            if self._last_uptime_s is not None and fleet.uptime_s < self._last_uptime_s:
                self._boot_generation += 1
                self._voices_cache.clear()
                LOGGER.info(
                    "Detected Radiance server restart at %s (boot generation %s)",
                    self.client.base_url,
                    self._boot_generation,
                )
            self._last_uptime_s = fleet.uptime_s
        elif self._was_unavailable:
            self._boot_generation += 1
            self._voices_cache.clear()
            LOGGER.info(
                "Radiance at %s recovered after outage (boot generation %s)",
                self.client.base_url,
                self._boot_generation,
            )
        self._was_unavailable = False

        # Track per-model load/restore generation for prefix-cache pre-warming
        model_generations: dict[str, tuple[int, int]] = {}
        if fleet is not None:
            for fm in fleet.models:
                model_generations[fm.id] = fm.load_generation
                for alias in fm.aliases:
                    model_generations.setdefault(alias, fm.load_generation)
        else:
            for model_id, card in models.items():
                if card.parent is not None:
                    continue
                prev_state = self._last_model_states.get(model_id)
                if card.is_resident and prev_state not in RESIDENT_STATES:
                    self._model_state_generations[model_id] = (
                        self._model_state_generations.get(model_id, 0) + 1
                    )
                self._last_model_states[model_id] = card.state
                model_generations[model_id] = (
                    self._model_state_generations.get(model_id, 0),
                    0,
                )

        # Propagate load generations to LoRA children and routed virtual pools
        for model_id, card in models.items():
            if model_id in model_generations:
                continue
            for target_id in (card.parent, card.routes_to):
                if target_id and target_id in model_generations:
                    model_generations[model_id] = model_generations[target_id]
                    break

        return RadianceCoordinatorData(
            version=self.server_version,
            health=health,
            models=models,
            fleet=fleet,
            fleet_access_denied=self._fleet_access_denied,
            boot_generation=self._boot_generation,
            model_generations=model_generations,
        )

    def get_model_card(self, model_id: str) -> ModelCard | None:
        """Return the latest ModelCard for model_id (or its base model for base:lora)."""
        card = self.data.models.get(model_id)
        if card is not None:
            return card
        if ":" in model_id:
            return self.data.models.get(model_id.partition(":")[0])
        return None

    def get_model_generation(self, model_id: str) -> tuple[int, int]:
        """Return the current (loads, restores) generation for a model, alias, or LoRA."""
        gens = self.data.model_generations
        if model_id in gens:
            return gens[model_id]
        card = self.data.models.get(model_id)
        if card is not None:
            for target_id in (card.parent, card.routes_to):
                if target_id and target_id in gens:
                    return gens[target_id]
        if ":" in model_id:
            base = model_id.partition(":")[0]
            if base in gens:
                return gens[base]
        return (0, 0)

    def is_model_open(self, model_id: str) -> bool:
        """Return True if the model (or its LoRA parent / routed pool target) is resident."""
        return self._is_model_open_seen(model_id, set())

    def _is_model_open_seen(self, model_id: str, seen: set[str]) -> bool:
        if model_id in seen:
            return False
        seen.add(model_id)
        card = self.data.models.get(model_id)
        if card is not None:
            if card.is_resident:
                return True
            if card.parent and self._is_model_open_seen(card.parent, seen):
                return True
            if card.routes_to and self._is_model_open_seen(card.routes_to, seen):
                return True
            # Single-model servers omit `state` on /v1/models cards
            if card.state is None and card.parent is None and self.data.fleet is None:
                return True
        if self.data.fleet is not None:
            for fm in self.data.fleet.models:
                if (fm.id == model_id or model_id in fm.aliases) and fm.is_resident:
                    return True
        if ":" in model_id:
            base = model_id.partition(":")[0]
            if base and base != model_id:
                return self._is_model_open_seen(base, seen)
        return False

    async def async_get_voices(
        self, model_id: str, *, force_refresh: bool = False
    ) -> AudioVoices:
        """Return cached or freshly fetched TTS voices for a model."""
        if not force_refresh and model_id in self._voices_cache:
            return self._voices_cache[model_id]

        try:
            voices = await self.client.list_voices(model_id)
            self._voices_cache[model_id] = voices
            return voices
        except RadianceError as err:
            LOGGER.debug("Could not fetch /v1/audio/voices for %s: %s", model_id, err)

        card = self.get_model_card(model_id)
        builtin = card.capabilities.audio_voices if card else []
        return AudioVoices(voices=[], builtin=builtin)
