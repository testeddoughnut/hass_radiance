"""Binary sensor platform for Radiance server health and prefix-cache status."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.const import EntityCategory
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import (
    CONF_MODEL,
    CONF_PREWARM_MODE,
    DEFAULT_PREWARM_MODE,
    DOMAIN,
    SUBENTRY_CONVERSATION,
)
from .coordinator import RadianceCoordinator

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import RadianceConfigEntry

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    entry: RadianceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Radiance binary sensors."""
    coordinator = entry.runtime_data.coordinator
    async_add_entities([RadianceHealthBinarySensor(coordinator, entry)])

    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_CONVERSATION:
            continue
        async_add_entities(
            [RadianceCacheWarmedBinarySensor(coordinator, entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class RadianceHealthBinarySensor(
    CoordinatorEntity[RadianceCoordinator], BinarySensorEntity
):
    """Binary sensor indicating whether the Radiance server is healthy."""

    _attr_has_entity_name = True
    _attr_translation_key = "server_health"
    _attr_device_class = BinarySensorDeviceClass.CONNECTIVITY

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
    ) -> None:
        """Initialize the health binary sensor."""
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_server_health"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
        )

    @property
    @override
    def is_on(self) -> bool:
        """Return True if Radiance reports healthy status."""
        return self.coordinator.data.health.is_ok

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return health metadata."""
        data = self.coordinator.data
        return {
            "version": data.version.version,
            "abi_version": data.version.abi_version,
            "queue_cap": data.health.queue_cap,
            "fleet_monitoring": data.fleet is not None,
        }


class RadianceCacheWarmedBinarySensor(
    CoordinatorEntity[RadianceCoordinator], BinarySensorEntity
):
    """Diagnostic binary sensor indicating whether a conversation agent's prefix cache is warmed."""

    _attr_has_entity_name = True
    _attr_translation_key = "cache_warmed"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the prefix-cache warmed binary sensor."""
        super().__init__(coordinator)
        self._entry = entry
        self._subentry = subentry
        self._model_id = str(subentry.data[CONF_MODEL])
        self._attr_unique_id = f"{subentry.subentry_id}_cache_warmed"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="Radiance",
            model=self._model_id,
            sw_version=entry.runtime_data.version.version,
            entry_type=dr.DeviceEntryType.SERVICE,
            via_device_id=entry.runtime_data.hub_device_id,
        )
        self._unsub_warm: Callable[[], None] | None = None

    @override
    async def async_added_to_hass(self) -> None:
        """Subscribe to warm-cache updates from the paired conversation entity."""
        await super().async_added_to_hass()
        self._unsub_warm = self._entry.runtime_data.add_warm_listener(
            self._subentry.subentry_id, self.async_write_ha_state
        )

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Unsubscribe from warm-cache updates."""
        if self._unsub_warm is not None:
            self._unsub_warm()
            self._unsub_warm = None
        await super().async_will_remove_from_hass()

    @property
    @override
    def is_on(self) -> bool:
        """Return True if the prefix cache is warmed for the current server/model load."""
        status = self._entry.runtime_data.warm_status.get(self._subentry.subentry_id)
        if status is None or status.warm_gen is None:
            return False
        if not self.coordinator.is_model_open(self._model_id):
            return False
        coord_data = self.coordinator.data
        current_gen = (
            coord_data.boot_generation,
            coord_data.model_generations.get(self._model_id, (0, 0)),
        )
        return status.warm_gen == current_gen

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return warm-cache details."""
        status = self._entry.runtime_data.warm_status.get(self._subentry.subentry_id)
        attrs: dict[str, Any] = {
            "model": self._model_id,
            "prewarm_mode": str(
                self._subentry.data.get(CONF_PREWARM_MODE, DEFAULT_PREWARM_MODE)
            ),
        }
        if status is not None:
            if status.last_warmed_at is not None:
                attrs["cache_last_warmed"] = status.last_warmed_at
            if status.prompt_tokens is not None:
                attrs["cache_prompt_tokens"] = status.prompt_tokens
            if status.duration_ms is not None:
                attrs["cache_warm_ms"] = status.duration_ms
            if status.device_id is not None:
                attrs["cache_warm_device_id"] = status.device_id
        return attrs
