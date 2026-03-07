"""
renderer.py

Pygame renderer for LunarSwarm-RL trajectory replay.
Dark lunar aesthetic: charcoal terrain, near-black craters,
blue drones, orange blueprint cells, yellow comm links.
"""

import logging
import numpy as np
import pygame

from colors import (
    C_BG, C_TERRAIN_PASS, C_TERRAIN_GRID, C_TERRAIN_CRAT,
    C_WARN_A, C_WARN_B,
    C_SOLAR, SOLAR_ALPHA,
    C_BP_UNBUILT, C_BP_BUILT, BP_UNBUILT_ALPHA,
    C_DRONE, C_DRONE_DIM, C_BLOCK, C_COMM,
    C_DEPOT, C_DEPOT_TEXT,
    C_HUD_BG, C_HUD_TEXT, C_HUD_ACCENT, C_HUD_DIVIDER,
    C_WHITE, C_BLACK, HUD_WIDTH,
)

logger = logging.getLogger(__name__)


class LunarRenderer:
    """
    Stateless Pygame renderer for one frame of a LunarSwarm trajectory.

    Caller is responsible for pygame.init() and the main event loop.
    Call draw_frame() once per step with the current trajectory frame.

    Args:
        cell_size: pixels per grid cell (32 for GIF export, 40 for live)
        grid_size: number of cells per side (default 20)
    """

    def __init__(self, cell_size: int = 32, grid_size: int = 30) -> None:
        self.cell_size   = cell_size
        self.grid_size   = grid_size
        self.grid_px     = cell_size * grid_size
        self.win_w       = self.grid_px + HUD_WIDTH
        self.win_h       = self.grid_px
        self.font_sm     = pygame.font.SysFont("monospace", max(cell_size // 3, 9), bold=True)
        # HUD text should scale with cell size for readability.
        hud_base = max(cell_size // 2, 14)
        self.font_hud    = pygame.font.SysFont("monospace", hud_base)
        self.font_hud_lg = pygame.font.SysFont("monospace", hud_base + 2, bold=True)
        logger.debug(
            "LunarRenderer ready | cell=%dpx grid=%dx%d window=%dx%d",
            cell_size, grid_size, grid_size, self.win_w, self.win_h,
        )

    def draw_frame(self, surface: pygame.Surface, frame: dict, pulse: int) -> None:
        """
        Draw one trajectory frame onto surface.

        Draw order: terrain → blueprint → solar → warnings → depot
                    → comm links → drones → HUD

        Args:
            surface: pygame surface sized (win_w, win_h)
            frame  : trajectory frame dict from trajectory.py
            pulse  : frame counter mod 6 — drives crater warning pulse
        """
        surface.fill(C_BG)
        self._draw_terrain(surface, frame["terrain"])
        self._draw_blueprint(surface, frame["terrain"], frame["blueprint"], frame["built_mask"])
        self._draw_solar_overlay(surface, frame["solar_mask"])
        self._draw_crater_warnings(surface, frame["crater_warnings"], pulse)
        self._draw_depot(surface, frame["depot_pos"], frame["depot_stock"])
        self._draw_comm_links(surface, frame["agent_positions"], frame["comm_links"])
        self._draw_drones(surface, frame["agent_positions"],
                          frame["agent_statuses"], frame["agent_carrying"])
        self._draw_hud(surface, frame)

    # ------------------------------------------------------------------
    # Terrain
    # ------------------------------------------------------------------

    def _draw_terrain(self, surface: pygame.Surface, terrain: np.ndarray) -> None:
        """Draw all cells: charcoal passable, near-black craters, dark grid lines."""
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                color = C_TERRAIN_CRAT if terrain[r, c] == 2 else C_TERRAIN_PASS
                rect  = self._cell_rect(r, c)
                pygame.draw.rect(surface, color, rect)
                pygame.draw.rect(surface, C_TERRAIN_GRID, rect, 1)

    def _draw_solar_overlay(
        self, surface: pygame.Surface, solar_mask: np.ndarray
    ) -> None:
        """Draw semi-transparent red overlay on solar-affected cells."""
        overlay = pygame.Surface((self.cell_size, self.cell_size), pygame.SRCALPHA)
        overlay.fill((*C_SOLAR, SOLAR_ALPHA))
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if solar_mask[r, c]:
                    surface.blit(overlay, self._cell_rect(r, c).topleft)

    def _draw_blueprint(
        self,
        surface: pygame.Surface,
        terrain: np.ndarray,
        blueprint: np.ndarray,
        built_mask: np.ndarray,
    ) -> None:
        """Draw blueprint ring only.

        Unbuilt target cells: faint orange tint.
        Built cells: solid orange filled square inset from cell edge.
        Non-blueprint cells: untouched (terrain shows through).

        The blueprint should never obscure a crater cell — if the terrain is a
        crater, we skip drawing the blueprint overlay entirely so the crater
        remains visible.
        """
        faint = pygame.Surface((self.cell_size, self.cell_size), pygame.SRCALPHA)
        faint.fill((*C_BP_UNBUILT, BP_UNBUILT_ALPHA))
        pad = max(self.cell_size // 5, 3)
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                # Avoid drawing blueprint overlays on craters.
                if terrain[r, c] == 2:
                    continue
                if built_mask[r, c]:
                    pygame.draw.rect(surface, C_BP_BUILT,
                                     self._cell_rect(r, c).inflate(-pad * 2, -pad * 2))
                elif blueprint[r, c] == 1:
                    surface.blit(faint, self._cell_rect(r, c).topleft)

    def _draw_crater_warnings(
        self, surface: pygame.Surface, warnings: list, pulse: int
    ) -> None:
        """Draw pulsing amber border on cells about to collapse."""
        color = C_WARN_A if pulse < 3 else C_WARN_B
        for pos in warnings:
            pygame.draw.rect(surface, color, self._cell_rect(pos[0], pos[1]), 3)

    def _draw_depot(
        self, surface: pygame.Surface, depot_pos: list, depot_stock: int
    ) -> None:
        """Draw depot as a 2×2 light square with remaining stock label."""
        r, c  = depot_pos
        tl    = self._cell_rect(r, c).topleft
        br    = self._cell_rect(r + 1, c + 1)
        rect  = pygame.Rect(tl, (br.right - tl[0], br.bottom - tl[1])).inflate(-4, -4)
        pygame.draw.rect(surface, C_DEPOT, rect)
        label = self.font_sm.render(str(depot_stock), True, C_DEPOT_TEXT)
        surface.blit(label, label.get_rect(center=rect.center))

    # ------------------------------------------------------------------
    # Drones and comm
    # ------------------------------------------------------------------

    def _draw_comm_links(
        self, surface: pygame.Surface, positions: list, comm_links: list,
    ) -> None:
        """Draw 1px yellow lines between communicating drone pairs."""
        for i, j in comm_links:
            start = self._cell_center(positions[i][0], positions[i][1])
            end   = self._cell_center(positions[j][0], positions[j][1])
            pygame.draw.line(surface, C_COMM, start, end, 1)

    def _draw_drones(
        self, surface: pygame.Surface, positions: list,
        statuses: list, carrying: list,
    ) -> None:
        """Draw all drones as blue squares with status indicators."""
        for idx, (pos, status, has_block) in enumerate(
            zip(positions, statuses, carrying)
        ):
            self._draw_single_drone(surface, pos, status, has_block, idx)

    def _draw_single_drone(
        self, surface: pygame.Surface, pos: list,
        status: str, has_block: bool, idx: int,
    ) -> None:
        """Draw one drone: square + optional block indicator + disabled cross."""
        r, c  = pos
        pad   = self.cell_size // 6
        rect  = self._cell_rect(r, c).inflate(-pad, -pad)
        color = C_DRONE_DIM if status == "DISABLED" else C_DRONE
        pygame.draw.rect(surface, color, rect)
        if has_block:
            self._draw_block_indicator(surface, rect)
        if status == "DISABLED":
            self._draw_disabled_cross(surface, rect)
        label = self.font_sm.render(str(idx), True, C_WHITE)
        surface.blit(label, label.get_rect(center=rect.center))

    def _draw_block_indicator(
        self, surface: pygame.Surface, drone_rect: pygame.Rect
    ) -> None:
        """Small orange square top-right corner of drone = carrying a block."""
        sz   = max(self.cell_size // 4, 5)
        rect = pygame.Rect(drone_rect.right - sz - 1, drone_rect.top + 1, sz, sz)
        pygame.draw.rect(surface, C_BLOCK, rect)

    def _draw_disabled_cross(
        self, surface: pygame.Surface, drone_rect: pygame.Rect
    ) -> None:
        """Black X cross drawn over a disabled drone."""
        m = 3
        pygame.draw.line(surface, C_BLACK,
            (drone_rect.left + m,  drone_rect.top + m),
            (drone_rect.right - m, drone_rect.bottom - m), 2)
        pygame.draw.line(surface, C_BLACK,
            (drone_rect.right - m, drone_rect.top + m),
            (drone_rect.left + m,  drone_rect.bottom - m), 2)

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------

    def _draw_hud(self, surface: pygame.Surface, frame: dict) -> None:
        """Draw the right-panel HUD with episode stats."""
        hud_rect = pygame.Rect(self.grid_px, 0, HUD_WIDTH, self.win_h)
        pygame.draw.rect(surface, C_HUD_BG, hud_rect)
        pygame.draw.line(surface, C_HUD_DIVIDER,
                         (self.grid_px, 0), (self.grid_px, self.win_h), 1)
        y = 18
        # Ensure enough vertical spacing for larger HUD fonts to avoid overlap.
        row_height = max(self.cell_size, 28)
        for label, value, accent in self._build_hud_lines(frame):
            self._draw_hud_row(surface, label, value, accent, y)
            y += row_height

    def _build_hud_lines(self, frame: dict) -> list:
        """Build (label, value, accent) rows for the HUD panel."""
        active   = sum(1 for s in frame["agent_statuses"] if s == "ACTIVE")
        disabled = len(frame["agent_statuses"]) - active
        built    = int(frame["built_mask"].sum())
        total_bp = int((frame["blueprint"] == 1).sum()) + built
        pct      = int(100 * built / total_bp) if total_bp > 0 else 0
        return [
            ("LUNARSWARM",  "",                           True),
            ("episode",     str(frame["episode"]),        False),
            ("step",        str(frame["step"]),           False),
            ("blueprint",   f"{built}/{total_bp} {pct}%", pct == 100),
            ("depot",       str(frame["depot_stock"]),    False),
            ("drones",      f"{active}A {disabled}D",    disabled > 0),
            ("reward",      f"{frame['reward']:.1f}",     False),
            ("comm K",      str(frame["comm_k"]),         False),
        ]

    def _draw_hud_row(
        self, surface: pygame.Surface, label: str,
        value: str, accent: bool, y: int,
    ) -> None:
        """Draw one label/value pair in the HUD panel."""
        x      = self.grid_px + 14
        color  = C_HUD_ACCENT if accent else C_HUD_TEXT
        font   = self.font_hud_lg if accent and not value else self.font_hud
        l_surf = font.render(label.upper(), True, C_HUD_TEXT)
        surface.blit(l_surf, (x, y))
        if value:
            v_surf = self.font_hud_lg.render(value, True, color)
            surface.blit(v_surf, (x, y + 16))

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def _cell_rect(self, row: int, col: int) -> pygame.Rect:
        """Return the pygame.Rect for a grid cell."""
        return pygame.Rect(
            col * self.cell_size, row * self.cell_size,
            self.cell_size, self.cell_size,
        )

    def _cell_center(self, row: int, col: int) -> tuple:
        """Return the pixel center of a grid cell."""
        return (
            col * self.cell_size + self.cell_size // 2,
            row * self.cell_size + self.cell_size // 2,
        )
