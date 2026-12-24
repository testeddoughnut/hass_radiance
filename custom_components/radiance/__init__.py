"""The Radiance integration for Home Assistant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryError,
    ConfigEntryNotReady,
)
from homeassistant.helpers import config_validation as cv, device_registry as dr
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .client import (
    RadianceAuthError,
    RadianceClient,
    RadianceConnectionError,
    RadianceError,
    ServerVersion,
)
from .const import (
    CONF_API_KEY,
    CONF_ENABLE_FLEET_MONITORING,
    CONF_URL,
    CONF_VERIFY_SSL,
    DEFAULT_ENABLE_FLEET_MONITORING,
    DEFAULT_VERIFY_SSL,
    DOMAIN,
)
from .coordinator import RadianceCoordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

PLATFORMS: tuple[Platform, ...] = (
    Platform.BINARY_SENSOR,
    Platform.SENSOR,
)


@dataclass(slots=True)
class RadianceRuntimeData:
    """Runtime objects stored on a Radiance ConfigEntry."""

    client: RadianceClient
    coordinator: RadianceCoordinator
    version: ServerVersion
    hub_device_id: str


type RadianceConfigEntry = ConfigEntry[RadianceRuntimeData]


async def async_setup_entry(hass: HomeAssistant, entry: RadianceConfigEntry) -> bool:
    """Set up Radiance from a config entry."""
    url: str = entry.data[CONF_URL]
    api_key: str | None = entry.data.get(CONF_API_KEY)
    verify_ssl: bool = entry.data.get(CONF_VERIFY_SSL, DEFAULT_VERIFY_SSL)
    enable_fleet: bool = entry.data.get(
        CONF_ENABLE_FLEET_MONITORING, DEFAULT_ENABLE_FLEET_MONITORING
    )

    session = async_get_clientsession(hass, verify_ssl=verify_ssl)
    client = RadianceClient(url, session, api_key=api_key)

    try:
        version = await client.get_version()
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

    # Register hub device
    device_registry = dr.async_get(hass)
    hub_device = device_registry.async_get_or_create(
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
        hub_device_id=hub_device.id,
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
