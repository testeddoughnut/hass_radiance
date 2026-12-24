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
    CONF_PREWARM_MODE,
    DEFAULT_PREWARM_MODE,
    DOMAIN,
    PREWARM_SUBENTRY_MODEL_KEYS,
)
from .coordinator import RadianceCoordinator
from .entity import build_warm_attributes, is_warm_status_current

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
        model_key = PREWARM_SUBENTRY_MODEL_KEYS.get(subentry.subentry_type)
        if model_key is None or not subentry.data.get(model_key):
            continue
        async_add_entities(
            [
                RadianceCacheWarmedBinarySensor(
                    coordinator, entry, subentry, model_key=model_key
                )
            ],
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
    """Diagnostic binary sensor indicating whether a subentry's prefix cache is warmed."""

    _attr_has_entity_name = True
    _attr_translation_key = "cache_warmed"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
        *,
        model_key: str,
    ) -> None:
        """Initialize the prefix-cache warmed binary sensor."""
        super().__init__(coordinator)
        self._entry = entry
        self._subentry = subentry
        self._model_id = str(subentry.data[model_key])
        self._attr_unique_id = f"{subentry.subentry_id}_cache_warmed"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="Radiance",
            model=self._model_id,
            sw_version=entry.runtime_data.version.version,
            entry_type=dr.DeviceEntryType.SERVICE,
            via_device_id=entry.runtime_data.server_device_id,
        )
        self._unsub_warm: Callable[[], None] | None = None

    @override
    async def async_added_to_hass(self) -> None:
        """Subscribe to warm-cache updates from the paired entity."""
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
        return is_warm_status_current(self.coordinator, self._model_id, status)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return warm-cache details."""
        status = self._entry.runtime_data.warm_status.get(self._subentry.subentry_id)
        prewarm_mode = str(
            self._subentry.data.get(CONF_PREWARM_MODE, DEFAULT_PREWARM_MODE)
        )
        return build_warm_attributes(self._model_id, prewarm_mode, status)
