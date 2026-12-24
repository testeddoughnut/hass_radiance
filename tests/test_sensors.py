"""Tests for Radiance coordinator, diagnostics, and basic fleet sensors."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import STATE_ON
from homeassistant.helpers import device_registry as dr

from custom_components.radiance import async_remove_config_entry_device
from custom_components.radiance.const import CONF_API_KEY, DOMAIN
from custom_components.radiance.diagnostics import async_get_config_entry_diagnostics

from .conftest import setup_radiance_entry

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .mock_radiance import MockRadianceServer


async def test_fleet_sensors_and_restart_detection(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    entry = await setup_radiance_entry(hass, mock_radiance)
    assert entry.state is ConfigEntryState.LOADED

    # Binary sensor for server health
    health_state = hass.states.get("binary_sensor.radiance_test_server_health")
    assert health_state is not None
    assert health_state.state == STATE_ON
    assert health_state.attributes["version"] == "2.12.1"
    assert health_state.attributes["fleet_monitoring"] is True

    # Hub sensors
    loaded = hass.states.get("sensor.radiance_test_loaded_models")
    assert loaded is not None
    assert loaded.state == "3"  # qwen4-35b, ming3-tts, qwen3-asr

    in_flight = hass.states.get("sensor.radiance_test_requests_in_flight")
    assert in_flight is not None
    assert in_flight.state == "1"

    uptime = hass.states.get("sensor.radiance_test_uptime")
    assert uptime is not None
    assert float(uptime.state) == 3600.0

    # GPU 0 child device sensors
    vram = hass.states.get("sensor.gpu_0_radeon_ai_pro_r9700_vram_used")
    assert vram is not None
    assert float(vram.state) == 20.0
    assert vram.attributes["vram_total_gib"] == 32.0

    busy = hass.states.get("sensor.gpu_0_radeon_ai_pro_r9700_gpu_utilization")
    assert busy is not None
    assert float(busy.state) == 42.0

    temp = hass.states.get("sensor.gpu_0_radeon_ai_pro_r9700_temperature")
    assert temp is not None
    assert float(temp.state) == 61.0

    power = hass.states.get("sensor.gpu_0_radeon_ai_pro_r9700_power")
    assert power is not None
    assert float(power.state) == 185.5

    # Per-model state sensor
    model_state = hass.states.get("sensor.radiance_test_model_qwen4_35b")
    assert model_state is not None
    assert model_state.state == "resident"
    assert model_state.attributes["pinned"] is True

    # Simulate Radiance server restart (uptime drops) -> boot_generation increments
    coordinator = entry.runtime_data.coordinator
    assert coordinator.data.boot_generation == 0
    mock_radiance.fleet["uptime_s"] = 12.0
    await coordinator.async_refresh()
    assert coordinator.data.boot_generation == 1

    # Diagnostics redacts api_key
    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert diag["entry"][CONF_API_KEY] == "**REDACTED**"
    assert diag["version"]["version"] == "2.12.1"


async def test_graceful_degradation_when_fleet_admin_denied(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    mock_radiance.fleet_status_code = 403
    entry = await setup_radiance_entry(hass, mock_radiance)
    assert entry.state is ConfigEntryState.LOADED

    coordinator = entry.runtime_data.coordinator
    assert coordinator.data.fleet is None
    assert coordinator.data.fleet_access_denied is True

    health_state = hass.states.get("binary_sensor.radiance_test_server_health")
    assert health_state is not None
    assert health_state.state == STATE_ON
    assert health_state.attributes["fleet_monitoring"] is False

    # Model state sensors still work from /v1/models
    model_state = hass.states.get("sensor.radiance_test_model_qwen4_35b")
    assert model_state is not None
    assert model_state.state == "resident"


async def test_single_model_404_fleet_and_outage_recovery(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Single-model servers (404 /admin/fleet) track outage recovery via boot_generation."""
    mock_radiance.fleet_status_code = 404
    mock_radiance.models = [
        {
            "id": "qwen4-35b",
            "object": "model",
            "owned_by": "radiance",
            "capabilities": {"chat": True},
        }
    ]
    entry = await setup_radiance_entry(hass, mock_radiance)
    coordinator = entry.runtime_data.coordinator
    assert coordinator.data.fleet is None
    assert coordinator.data.fleet_access_denied is True
    assert coordinator.is_model_open("qwen4-35b") is True
    assert coordinator.data.boot_generation == 0

    # Simulate transient server outage followed by recovery
    await mock_radiance.stop()
    await coordinator.async_refresh()
    assert coordinator.last_update_success is False

    # Restart mock server on the original port is not needed if we update client.base_url
    await mock_radiance.start()
    entry.runtime_data.client.base_url = mock_radiance.base_url
    await coordinator.async_refresh()
    assert coordinator.last_update_success is True
    assert coordinator.data.boot_generation == 1


async def test_dynamic_fleet_sensor_recovery_and_stale_device_cleanup(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Transient /admin/fleet failure self-heals on next poll, and stale GPU devices are removable."""
    mock_radiance.fleet_status_code = 500
    entry = await setup_radiance_entry(hass, mock_radiance)
    coordinator = entry.runtime_data.coordinator

    # Initial poll degraded cleanly without fleet/GPU sensors
    assert hass.states.get("sensor.radiance_test_uptime") is None
    assert hass.states.get("sensor.gpu_0_radeon_ai_pro_r9700_vram_used") is None

    # Fleet recovers and a new model + second GPU appear
    mock_radiance.fleet_status_code = 200
    mock_radiance.fleet["cards"].append(
        {
            "card": 1,
            "name": "NVIDIA RTX 4090",
            "vram_bytes": 24 * 1024**3,
            "free_bytes": 20 * 1024**3,
            "busy": 0.1,
            "temp_c": 45.0,
        }
    )
    mock_radiance.models.append(
        {
            "id": "breeze-tts",
            "object": "model",
            "owned_by": "radiance",
            "state": "cold",
        }
    )
    await coordinator.async_refresh()
    await hass.async_block_till_done()

    assert hass.states.get("sensor.radiance_test_uptime") is not None
    assert hass.states.get("sensor.gpu_0_radeon_ai_pro_r9700_vram_used") is not None
    assert hass.states.get("sensor.gpu_1_nvidia_rtx_4090_vram_used") is not None
    assert hass.states.get("sensor.radiance_test_model_breeze_tts") is not None

    dev_reg = dr.async_get(hass)
    devices_by_ident = {
        ident: dev
        for dev in dr.async_entries_for_config_entry(dev_reg, entry.entry_id)
        for ident in dev.identifiers
    }
    gpu1_dev = devices_by_ident.get((DOMAIN, f"{entry.entry_id}_card_1"))
    assert gpu1_dev is not None
    assert gpu1_dev.manufacturer == "NVIDIA"
    server_dev = devices_by_ident.get((DOMAIN, entry.entry_id))
    assert server_dev is not None

    # Active server and present GPU 1 cannot be removed
    assert await async_remove_config_entry_device(hass, entry, server_dev) is False
    assert await async_remove_config_entry_device(hass, entry, gpu1_dev) is False

    # Once GPU 1 is removed from fleet, user can delete its stale device entry
    mock_radiance.fleet["cards"].pop()
    await coordinator.async_refresh()
    assert await async_remove_config_entry_device(hass, entry, gpu1_dev) is True
