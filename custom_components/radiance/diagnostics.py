"""Diagnostics support for Radiance."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from homeassistant.components.diagnostics import async_redact_data

from .const import CONF_API_KEY

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from . import RadianceConfigEntry

TO_REDACT = {CONF_API_KEY}


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant,
    entry: RadianceConfigEntry,
) -> dict[str, Any]:
    """Return diagnostics for a Radiance config entry."""
    runtime = entry.runtime_data
    coord_data = runtime.coordinator.data
    return {
        "entry": async_redact_data(dict(entry.data), TO_REDACT),
        "subentries": [
            {
                "subentry_id": sub.subentry_id,
                "subentry_type": sub.subentry_type,
                "title": sub.title,
                "data": dict(sub.data),
            }
            for sub in entry.subentries.values()
        ],
        "version": asdict(runtime.version),
        "health": asdict(coord_data.health) if coord_data else None,
        "models": {
            model_id: {
                "state": card.state,
                "max_model_len": card.max_model_len,
                "capabilities": card.capabilities.raw,
                "pool": card.pool,
                "routes_to": card.routes_to,
            }
            for model_id, card in (coord_data.models.items() if coord_data else ())
        },
        "fleet": asdict(coord_data.fleet)
        if coord_data and coord_data.fleet is not None
        else None,
        "fleet_access_denied": coord_data.fleet_access_denied if coord_data else False,
        "warm_status": {
            sub_id: asdict(status) for sub_id, status in runtime.warm_status.items()
        },
    }
