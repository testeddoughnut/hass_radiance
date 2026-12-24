"""Shared pytest fixtures for hass_radiance tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import aiohttp
from homeassistant import auth, config_entries, loader
from homeassistant.auth import auth_store
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity,
    entity_registry as er,
    floor_registry as fr,
    frame,
    issue_registry as ir,
    label_registry as lr,
    llm,
    translation,
)
from homeassistant.setup import async_setup_component
from homeassistant.util.unit_system import METRIC_SYSTEM
import pytest

from custom_components.radiance.const import (
    CONF_API_KEY,
    CONF_ENABLE_FLEET_MONITORING,
    CONF_SKIP_SSL_VALIDATION,
    CONF_URL,
    DOMAIN,
)

from .mock_radiance import MockRadianceServer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(slots=True, kw_only=True)
class StaticTestAPI(llm.API):
    """Minimal llm.API implementation compatible with all HA 2026.12+ releases."""

    api_prompt: str
    tools: list[llm.Tool] = field(default_factory=list)

    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        return llm.APIInstance(
            api=self,
            api_prompt=self.api_prompt,
            llm_context=llm_context,
            tools=self.tools,
        )


def create_config_entry(
    *,
    entry_id: str = "radiance_test_entry",
    title: str = "Radiance (test)",
    data: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    subentries_data: list[config_entries.ConfigSubentryData] | None = None,
) -> config_entries.ConfigEntry:
    """Create a real ConfigEntry for testing without external helpers."""
    return config_entries.ConfigEntry(
        version=1,
        minor_version=1,
        domain=DOMAIN,
        title=title,
        data=data or {},
        source=config_entries.SOURCE_USER,
        options=options or {},
        entry_id=entry_id,
        unique_id=None,
        discovery_keys={},
        subentries_data=subentries_data,
    )


@pytest.fixture
async def mock_radiance() -> AsyncGenerator[MockRadianceServer]:
    """Start an in-process mock Radiance server."""
    server = MockRadianceServer(api_key="test-key")
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


@pytest.fixture
async def hass(tmp_path: Path) -> AsyncGenerator[HomeAssistant]:
    """Create a lightweight real Home Assistant instance for integration tests."""
    # Point config_dir at tmp_path and symlink custom_components so HA's loader finds radiance
    (tmp_path / "custom_components").symlink_to(REPO_ROOT / "custom_components")
    (tmp_path / "media").mkdir()

    hass_obj = HomeAssistant(str(tmp_path))
    frame.async_setup(hass_obj)

    store = auth_store.AuthStore(hass_obj)
    hass_obj.auth = auth.AuthManager(hass_obj, store, {}, {})

    hass_obj.config.location_name = "Test Home"
    hass_obj.config.units = METRIC_SYSTEM
    hass_obj.config.skip_pip = True
    hass_obj.config.skip_pip_packages = []
    hass_obj.config.media_dirs = {"local": str(tmp_path / "media")}
    await hass_obj.config.async_set_time_zone("UTC")

    hass_obj.config_entries = config_entries.ConfigEntries(hass_obj, {"_": True})
    hass_obj.config_entries._initialized.set()
    hass_obj.bus.async_listen_once(
        EVENT_HOMEASSISTANT_STOP,
        hass_obj.config_entries._async_shutdown,
    )

    entity.async_setup(hass_obj)
    loader.async_setup(hass_obj)
    hass_obj.data[translation.TRANSLATION_FLATTEN_CACHE] = (
        translation._TranslationCache(hass_obj)
    )

    dr.async_setup(hass_obj)
    await ar.async_load(hass_obj)
    await dr.async_load(hass_obj)
    await store.async_load()
    await er.async_load(hass_obj)
    await fr.async_load(hass_obj)
    await ir.async_load(hass_obj)
    await lr.async_load(hass_obj)
    assert await async_setup_component(hass_obj, "homeassistant", {})

    class _TestResolver(aiohttp.ThreadedResolver):
        async def real_close(self) -> None:
            await self.close()

    hass_obj.set_state(CoreState.running)
    with patch(
        "homeassistant.helpers.aiohttp_client._async_make_resolver",
        side_effect=lambda _hass: _TestResolver(),
    ):
        try:
            yield hass_obj
        finally:
            await hass_obj.async_stop(force=True)


async def setup_radiance_entry(
    hass: HomeAssistant,
    server: MockRadianceServer,
    *,
    api_key: str | None = "test-key",
    enable_fleet_monitoring: bool = True,
    subentries_data: list[config_entries.ConfigSubentryData] | None = None,
) -> config_entries.ConfigEntry:
    """Register and set up a Radiance config entry against the mock server."""
    data: dict[str, Any] = {
        CONF_URL: server.base_url,
        CONF_SKIP_SSL_VALIDATION: False,
        CONF_ENABLE_FLEET_MONITORING: enable_fleet_monitoring,
    }
    if api_key is not None:
        data[CONF_API_KEY] = api_key

    entry = create_config_entry(
        data=data,
        subentries_data=subentries_data,
    )
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    return entry
