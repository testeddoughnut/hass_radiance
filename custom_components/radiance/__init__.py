"""The Radiance integration for Home Assistant."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryError,
    ConfigEntryNotReady,
    HomeAssistantError,
)
from homeassistant.helpers import (
    config_validation as cv,
    device_registry as dr,
    service,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession
import probatio

from .client import (
    RadianceAuthError,
    RadianceClient,
    RadianceConnectionError,
    RadianceError,
    ServerVersion,
)
from .const import (
    ATTR_SATELLITE_DEVICE_ID,
    CONF_API_KEY,
    CONF_ENABLE_FLEET_MONITORING,
    CONF_SKIP_SSL_VALIDATION,
    CONF_URL,
    DEFAULT_ENABLE_FLEET_MONITORING,
    DEFAULT_SKIP_SSL_VALIDATION,
    DOMAIN,
    SERVICE_WARM_CACHE,
)
from .coordinator import RadianceCoordinator

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant, ServiceCall
    from homeassistant.helpers.typing import ConfigType

    from .entity import RadiancePrewarmEntity

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

PLATFORMS: tuple[Platform, ...] = (
    Platform.AI_TASK,
    Platform.BINARY_SENSOR,
    Platform.CONVERSATION,
    Platform.SENSOR,
    Platform.STT,
    Platform.TTS,
)

WARM_CACHE_SERVICE_SCHEMA = probatio.Schema(
    {
        **cv.TARGET_SERVICE_FIELDS,
        probatio.Optional(ATTR_SATELLITE_DEVICE_ID): str,
    }
)


@dataclass(slots=True)
class WarmCacheStatus:
    """Tracked prefix-cache warm metadata for one pre-warmable subentry."""

    warm_gen: tuple[int, tuple[int, int]] | None = None
    last_warmed_at: str | None = None
    prompt_tokens: int | None = None
    duration_ms: int | None = None
    device_id: str | None = None


@dataclass(slots=True)
class RadianceRuntimeData:
    """Runtime objects stored on a Radiance ConfigEntry."""

    client: RadianceClient
    coordinator: RadianceCoordinator
    version: ServerVersion
    server_device_id: str
    warmable_entities: dict[str, RadiancePrewarmEntity] = field(default_factory=dict)
    warm_status: dict[str, WarmCacheStatus] = field(default_factory=dict)
    _warm_listeners: dict[str, set[Callable[[], None]]] = field(default_factory=dict)

    def add_warm_listener(
        self, subentry_id: str, listener: Callable[[], None]
    ) -> Callable[[], None]:
        """Subscribe to warm-status updates for a pre-warmable subentry."""
        listeners = self._warm_listeners.setdefault(subentry_id, set())
        listeners.add(listener)

        def _unsub() -> None:
            listeners.discard(listener)

        return _unsub

    def notify_warm_update(self, subentry_id: str) -> None:
        """Notify listeners that warm status for a pre-warmable subentry changed."""
        for listener in list(self._warm_listeners.get(subentry_id, ())):
            listener()


type RadianceConfigEntry = ConfigEntry[RadianceRuntimeData]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up the Radiance domain services."""
    if not hass.services.has_service(DOMAIN, SERVICE_WARM_CACHE):

        async def _async_handle_warm_cache(call: ServiceCall) -> None:
            has_target = any(key in call.data for key in cv.TARGET_SERVICE_FIELDS)
            target_ids: set[str] | None = (
                await service.async_extract_entity_ids(call) if has_target else None
            )

            matched: list[RadiancePrewarmEntity] = []
            for entry in hass.config_entries.async_entries(DOMAIN):
                if not hasattr(entry, "runtime_data") or entry.runtime_data is None:
                    continue
                for (
                    entity_id,
                    entity,
                ) in entry.runtime_data.warmable_entities.items():
                    if target_ids is None or entity_id in target_ids:
                        matched.append(entity)

            if target_ids is not None and not matched:
                raise HomeAssistantError(
                    f"No loaded Radiance pre-warmable entities matched {sorted(target_ids)}"
                )

            device_id: str | None = call.data.get(ATTR_SATELLITE_DEVICE_ID)
            for entity in matched:
                await entity.async_warm_cache(force=True, device_id=device_id)

        hass.services.async_register(
            DOMAIN,
            SERVICE_WARM_CACHE,
            _async_handle_warm_cache,
            schema=WARM_CACHE_SERVICE_SCHEMA,
        )

    return True


async def async_setup_entry(hass: HomeAssistant, entry: RadianceConfigEntry) -> bool:
    """Set up Radiance from a config entry."""
    url: str = entry.data[CONF_URL]
    api_key: str | None = entry.data.get(CONF_API_KEY)
    skip_ssl_validation: bool = bool(
        entry.data.get(CONF_SKIP_SSL_VALIDATION, DEFAULT_SKIP_SSL_VALIDATION)
    )
    enable_fleet: bool = entry.data.get(
        CONF_ENABLE_FLEET_MONITORING, DEFAULT_ENABLE_FLEET_MONITORING
    )

    session = async_get_clientsession(hass, verify_ssl=not skip_ssl_validation)
    client = RadianceClient(url, session, api_key=api_key)

    try:
        version, _, _ = await client.probe_server()
    except RadianceAuthError as err:
        raise ConfigEntryAuthFailed(str(err)) from err
    except RadianceConnectionError as err:
        raise ConfigEntryNotReady(str(err)) from err
    except RadianceError as err:
        raise ConfigEntryError(str(err)) from err

    coordinator = RadianceCoordinator(
        hass,
        entry,
        client,
        version,
        enable_fleet_monitoring=enable_fleet,
    )
    await coordinator.async_config_entry_first_refresh()

    # Register server device
    device_registry = dr.async_get(hass)
    server_device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(DOMAIN, entry.entry_id)},
        manufacturer="Radiance",
        name=entry.title,
        model="Radiance Inference Server",
        sw_version=version.version,
        configuration_url=client.base_url,
    )

    entry.runtime_data = RadianceRuntimeData(
        client=client,
        coordinator=coordinator,
        version=version,
        server_device_id=server_device.id,
    )

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(async_update_options))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: RadianceConfigEntry) -> bool:
    """Unload a Radiance config entry."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def async_update_options(hass: HomeAssistant, entry: RadianceConfigEntry) -> None:
    """Reload Radiance when entry options or subentries change."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_remove_config_entry_device(
    hass: HomeAssistant,
    config_entry: RadianceConfigEntry,
    device_entry: dr.DeviceEntry,
) -> bool:
    """Allow removing stale GPU or orphaned devices from the device registry."""
    active_ids: set[str] = {config_entry.entry_id, *config_entry.subentries}
    if hasattr(config_entry, "runtime_data") and config_entry.runtime_data is not None:
        coord_data = config_entry.runtime_data.coordinator.data
        if coord_data is not None and coord_data.fleet is not None:
            for card in coord_data.fleet.cards:
                active_ids.add(f"{config_entry.entry_id}_card_{card.card}")

    return not any(
        domain == DOMAIN and ident in active_ids
        for domain, ident in device_entry.identifiers
    )
