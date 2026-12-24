"""Sensor platform for basic Radiance fleet and GPU monitoring."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.const import (
    PERCENTAGE,
    EntityCategory,
    UnitOfInformation,
    UnitOfPower,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import callback
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import RadianceCoordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import RadianceConfigEntry
    from .client import FleetCard

PARALLEL_UPDATES = 0

BYTES_PER_GIB = float(1024**3)


def _infer_gpu_manufacturer(card_name: str | None) -> str:
    """Infer accelerator vendor from the card name reported by Radiance."""
    if not card_name:
        return "Radiance"
    lowered = card_name.lower()
    if any(k in lowered for k in ("amd", "radeon", "instinct", "gfx")):
        return "AMD"
    if any(
        k in lowered for k in ("nvidia", "geforce", "rtx", "gtx", "tesla", "quadro")
    ):
        return "NVIDIA"
    if any(k in lowered for k in ("intel", "arc", "xe")):
        return "Intel"
    return "Radiance"


async def async_setup_entry(
    hass: HomeAssistant,
    entry: RadianceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Radiance server, GPU, and per-model state sensors."""
    coordinator = entry.runtime_data.coordinator
    async_add_entities(
        [
            RadianceLoadedModelsSensor(coordinator, entry),
            RadianceInFlightSensor(coordinator, entry),
        ]
    )

    added_uptime = False
    added_cards: set[int] = set()
    added_models: set[str] = set()

    @callback
    def _async_discover_dynamic_sensors() -> None:
        nonlocal added_uptime
        data = coordinator.data
        new_entities: list[SensorEntity] = []
        if data.fleet is not None:
            if not added_uptime:
                added_uptime = True
                new_entities.append(RadianceUptimeSensor(coordinator, entry))
            for card in data.fleet.cards:
                if card.card not in added_cards:
                    added_cards.add(card.card)
                    new_entities.extend(_build_gpu_sensors(coordinator, entry, card))

        # One state sensor per configured base model (skip virtual LoRA children)
        for model_id, card_model in sorted(data.models.items()):
            if card_model.parent is not None or model_id in added_models:
                continue
            added_models.add(model_id)
            new_entities.append(RadianceModelStateSensor(coordinator, entry, model_id))

        if new_entities:
            async_add_entities(new_entities)

    _async_discover_dynamic_sensors()
    entry.async_on_unload(
        coordinator.async_add_listener(_async_discover_dynamic_sensors)
    )


def _build_gpu_sensors(
    coordinator: RadianceCoordinator,
    entry: RadianceConfigEntry,
    card: FleetCard,
) -> list[SensorEntity]:
    """Create basic telemetry sensors for one GPU card."""
    sensors: list[SensorEntity] = [
        RadianceGpuVramSensor(coordinator, entry, card.card, card.name),
        RadianceGpuBusySensor(coordinator, entry, card.card, card.name),
        RadianceGpuTempSensor(coordinator, entry, card.card, card.name),
    ]
    if card.power_w is not None:
        sensors.append(RadianceGpuPowerSensor(coordinator, entry, card.card, card.name))
    return sensors


class _RadianceServerSensor(CoordinatorEntity[RadianceCoordinator], SensorEntity):
    """Base sensor attached to the Radiance server device."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        suffix: str,
    ) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_{suffix}"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
        )


class RadianceLoadedModelsSensor(_RadianceServerSensor):
    """Number of currently open/loaded models on the Radiance server."""

    _attr_translation_key = "loaded_models"
    _attr_state_class = SensorStateClass.MEASUREMENT

    def __init__(
        self, coordinator: RadianceCoordinator, entry: RadianceConfigEntry
    ) -> None:
        super().__init__(coordinator, entry, "loaded_models")

    @property
    @override
    def native_value(self) -> int:
        if self.coordinator.data.fleet is not None:
            return sum(1 for m in self.coordinator.data.fleet.models if m.is_resident)
        return sum(
            1
            for m in self.coordinator.data.models.values()
            if m.parent is None and (m.is_resident or m.state is None)
        )

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        by_state: dict[str, list[str]] = {}
        if self.coordinator.data.fleet is not None:
            for fm in self.coordinator.data.fleet.models:
                by_state.setdefault(fm.state, []).append(fm.id)
        else:
            for card in self.coordinator.data.models.values():
                if card.parent is not None:
                    continue
                by_state.setdefault(card.state or "resident", []).append(card.id)
        return {"models_by_state": by_state}


class RadianceInFlightSensor(_RadianceServerSensor):
    """Total requests currently in flight on Radiance."""

    _attr_translation_key = "requests_in_flight"
    _attr_state_class = SensorStateClass.MEASUREMENT

    def __init__(
        self, coordinator: RadianceCoordinator, entry: RadianceConfigEntry
    ) -> None:
        super().__init__(coordinator, entry, "requests_in_flight")

    @property
    @override
    def native_value(self) -> int:
        if self.coordinator.data.fleet is not None:
            return sum(m.in_flight for m in self.coordinator.data.fleet.models)
        return self.coordinator.data.health.in_flight


class RadianceUptimeSensor(_RadianceServerSensor):
    """Radiance server uptime in seconds."""

    _attr_translation_key = "uptime"
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.SECONDS
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self, coordinator: RadianceCoordinator, entry: RadianceConfigEntry
    ) -> None:
        super().__init__(coordinator, entry, "uptime")

    @property
    @override
    def native_value(self) -> float | None:
        if self.coordinator.data.fleet is None:
            return None
        return round(self.coordinator.data.fleet.uptime_s, 1)


class RadianceModelStateSensor(_RadianceServerSensor):
    """State sensor for a configured model (cold, loading, open, parked, failed)."""

    _attr_translation_key = "model_state"

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        model_id: str,
    ) -> None:
        super().__init__(coordinator, entry, f"model_{model_id}_state")
        self._model_id = model_id
        self._attr_translation_placeholders = {"model": model_id}

    @property
    @override
    def native_value(self) -> str | None:
        if self.coordinator.data.fleet is not None:
            for fm in self.coordinator.data.fleet.models:
                if fm.id == self._model_id:
                    return fm.state
        card = self.coordinator.data.models.get(self._model_id)
        if card is None:
            return None
        return card.state or "resident"

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {"model_id": self._model_id}
        if self.coordinator.data.fleet is not None:
            for fm in self.coordinator.data.fleet.models:
                if fm.id == self._model_id:
                    attrs.update(
                        {
                            "tp": fm.tp,
                            "cards": fm.cards,
                            "pinned": fm.pinned,
                            "in_flight": fm.in_flight,
                            "waiting": fm.waiting,
                            "loads": fm.loads,
                            "restores": fm.restores,
                            "aliases": fm.aliases,
                        }
                    )
                    if fm.vram_bytes_per_card is not None:
                        attrs["vram_gib_per_card"] = round(
                            fm.vram_bytes_per_card / BYTES_PER_GIB, 2
                        )
                    if fm.error_code:
                        attrs["error_code"] = fm.error_code
                    if fm.load_progress is not None:
                        attrs["load_phase"] = fm.load_progress.phase
                        if fm.load_progress.percent is not None:
                            attrs["load_percent"] = fm.load_progress.percent
                    return attrs
        card = self.coordinator.data.models.get(self._model_id)
        if card is not None and card.pool:
            attrs["pool"] = card.pool
            attrs["routes_to"] = card.routes_to
        return attrs


class _RadianceGpuSensor(CoordinatorEntity[RadianceCoordinator], SensorEntity):
    """Base sensor for one GPU card managed by Radiance."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        card_index: int,
        card_name: str | None,
        suffix: str,
    ) -> None:
        super().__init__(coordinator)
        self._card_index = card_index
        self._attr_unique_id = f"{entry.entry_id}_card_{card_index}_{suffix}"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, f"{entry.entry_id}_card_{card_index}")},
            name=f"GPU {card_index}: {card_name}" if card_name else f"GPU {card_index}",
            manufacturer=_infer_gpu_manufacturer(card_name),
            model=card_name or f"GPU {card_index}",
            via_device_id=entry.runtime_data.server_device_id,
        )

    def _card(self) -> FleetCard | None:
        if self.coordinator.data.fleet is None:
            return None
        for card in self.coordinator.data.fleet.cards:
            if card.card == self._card_index:
                return card
        return None


class RadianceGpuVramSensor(_RadianceGpuSensor):
    """GPU VRAM used in GiB."""

    _attr_translation_key = "gpu_vram_used"
    _attr_device_class = SensorDeviceClass.DATA_SIZE
    _attr_native_unit_of_measurement = UnitOfInformation.GIBIBYTES
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 2

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        card_index: int,
        card_name: str | None,
    ) -> None:
        super().__init__(coordinator, entry, card_index, card_name, "vram_used")

    @property
    @override
    def native_value(self) -> float | None:
        card = self._card()
        if card is None:
            return None
        used = card.used_bytes
        if used is None and card.vram_bytes is not None and card.free_bytes is not None:
            used = max(0, card.vram_bytes - card.free_bytes)
        if used is None:
            return None
        return round(used / BYTES_PER_GIB, 2)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        card = self._card()
        if card is None:
            return {}
        attrs: dict[str, Any] = {}
        if card.vram_bytes is not None:
            attrs["vram_total_gib"] = round(card.vram_bytes / BYTES_PER_GIB, 2)
        if card.free_bytes is not None:
            attrs["vram_free_gib"] = round(card.free_bytes / BYTES_PER_GIB, 2)
        if card.process_bytes is not None:
            attrs["radiance_process_gib"] = round(card.process_bytes / BYTES_PER_GIB, 2)
        return attrs


class RadianceGpuBusySensor(_RadianceGpuSensor):
    """GPU utilization percentage."""

    _attr_translation_key = "gpu_busy"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        card_index: int,
        card_name: str | None,
    ) -> None:
        super().__init__(coordinator, entry, card_index, card_name, "busy")

    @property
    @override
    def native_value(self) -> float | None:
        card = self._card()
        if card is None or card.busy is None:
            return None
        val = card.busy * 100.0 if card.busy <= 1.0 else card.busy
        return round(val, 1)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        card = self._card()
        if card is None:
            return {}
        attrs: dict[str, Any] = {}
        if card.mem_busy is not None:
            mb = card.mem_busy * 100.0 if card.mem_busy <= 1.0 else card.mem_busy
            attrs["mem_busy_pct"] = round(mb, 1)
        if card.sclk_mhz is not None:
            attrs["sclk_mhz"] = card.sclk_mhz
        if card.mclk_mhz is not None:
            attrs["mclk_mhz"] = card.mclk_mhz
        return attrs


class RadianceGpuTempSensor(_RadianceGpuSensor):
    """GPU junction temperature."""

    _attr_translation_key = "gpu_temperature"
    _attr_device_class = SensorDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        card_index: int,
        card_name: str | None,
    ) -> None:
        super().__init__(coordinator, entry, card_index, card_name, "temperature")

    @property
    @override
    def native_value(self) -> float | None:
        card = self._card()
        if card is None or card.temp_c is None:
            return None
        return round(card.temp_c, 1)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        card = self._card()
        if card is None:
            return {}
        attrs: dict[str, Any] = {}
        if card.temp_mem_c is not None:
            attrs["memory_temp_c"] = round(card.temp_mem_c, 1)
        if card.fan_pct is not None:
            attrs["fan_pct"] = round(card.fan_pct, 1)
        return attrs


class RadianceGpuPowerSensor(_RadianceGpuSensor):
    """GPU power draw in watts."""

    _attr_translation_key = "gpu_power"
    _attr_device_class = SensorDeviceClass.POWER
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1

    def __init__(
        self,
        coordinator: RadianceCoordinator,
        entry: RadianceConfigEntry,
        card_index: int,
        card_name: str | None,
    ) -> None:
        super().__init__(coordinator, entry, card_index, card_name, "power")

    @property
    @override
    def native_value(self) -> float | None:
        card = self._card()
        if card is None or card.power_w is None:
            return None
        return round(card.power_w, 1)
