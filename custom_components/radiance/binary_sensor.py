"""Binary sensor platform for Radiance server health."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import RadianceCoordinator

if TYPE_CHECKING:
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
    async_add_entities(
        [RadianceHealthBinarySensor(entry.runtime_data.coordinator, entry)]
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
