"""Interactive Pygame live replanning visualization."""

from __future__ import annotations

from typing import Any

__all__ = ["PaneHUD", "WarehouseReplayDemo"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.viz import pygame_demo

        return getattr(pygame_demo, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
