"""Interactive side-by-side Pygame warehouse replanning demo: A* (B1) vs B6 Focal Search."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src import DATA_DIR
from src.env.dynamic_events import (
    apply_dynamic_scenario,
    apply_s1_blocked_aisles,
    apply_s2_hotspots,
    apply_s3_moving_blockers,
)
from src.env.grid_map import COST_SCALE, Coord, MapVersion
from src.env.movingai_loader import load_configured_movingai_map
from src.ml.inference import HeuristicModel, load_exported_model
from src.search.astar import astar
from src.search.base import SearchResult, weight_to_fraction
from src.search.focal_search import focal_search


@dataclass(frozen=True, slots=True)
class PaneHUD:
    """Structured HUD telemetry for one side of the live comparison."""

    planner_name: str
    w_str: str
    expansions: int
    cost: int
    c_ratio_str: str
    bound_status: str
    replan_ms: float
    step_count: int
    reached_goal: bool


class WarehouseReplayDemo:
    """Side-by-side dynamic warehouse replanning simulation controller."""

    def __init__(
        self,
        base_map: MapVersion | None = None,
        start: Coord | None = None,
        goal: Coord | None = None,
        w: float = 1.5,
        scenario: str = "S4",
        k: float = 0.05,
        seed: int = 42,
        models_dir: Path | None = None,
        headless: bool = False,
    ) -> None:
        self.base_map = base_map or load_configured_movingai_map("warehouse-10-20-10-2-1")
        self.w = w
        self.w_num, self.w_den = weight_to_fraction(w)
        self.scenario = scenario
        self.k = k
        self.seed = seed
        self.headless = headless

        if start is None or goal is None:
            s_def, g_def = self._pick_default_endpoints(self.base_map, seed=seed)
            self.start = start or s_def
            self.goal = goal or g_def
        else:
            self.start = start
            self.goal = goal

        self.models: dict[str, tuple[str, HeuristicModel | None]] = self._load_demo_models(models_dir)
        self.active_mode_key = "1"
        self.paused = False
        self.tick = 0
        self.event_counter = 0

        self.current_map: MapVersion = self.base_map
        self.prev_blockers: tuple[Coord, ...] = ()
        self.pos_left: Coord = self.start
        self.pos_right: Coord = self.start
        self.trail_left: list[Coord] = [self.start]
        self.trail_right: list[Coord] = [self.start]
        self.plan_left: SearchResult = astar(self.current_map, self.pos_left, self.goal)
        self.plan_right: SearchResult = self._plan_right(self.current_map, self.pos_right)
        self.hud_left: PaneHUD = self._build_hud(self.plan_left, self.plan_left, self.pos_left, 0)
        self.hud_right: PaneHUD = self._build_hud(self.plan_right, self.plan_left, self.pos_right, 0)
        self.steps_left = 0
        self.steps_right = 0

    @staticmethod
    def _pick_default_endpoints(grid: MapVersion, seed: int) -> tuple[Coord, Coord]:
        free_ys, free_xs = np.where(grid.obstacles == 0)
        left_candidates = np.where(free_xs <= max(2, grid.width // 8))[0]
        right_candidates = np.where(free_xs >= grid.width - max(3, grid.width // 8))[0]
        rng = np.random.default_rng(seed)
        if len(left_candidates) > 0 and len(right_candidates) > 0:
            si = int(left_candidates[int(rng.integers(0, len(left_candidates)))])
            gi = int(right_candidates[int(rng.integers(0, len(right_candidates)))])
        else:
            si, gi = 0, len(free_xs) - 1
        return (int(free_xs[si]), int(free_ys[si])), (int(free_xs[gi]), int(free_ys[gi]))

    @staticmethod
    def _load_demo_models(models_dir: Path | None) -> dict[str, tuple[str, HeuristicModel | None]]:
        m_dir = models_dir if models_dir is not None else DATA_DIR / "processed" / "models"
        slots = {
            "1": ("B6a_ridge", None),
            "2": ("B6b_linear_svr", None),
            "3": ("B6c_mlp_16", None),
        }
        loaded: dict[str, tuple[str, HeuristicModel | None]] = {}
        for key, (stem, _) in slots.items():
            npz_path = m_dir / f"{stem}.npz"
            if npz_path.is_file():
                model, _ = load_exported_model(npz_path)
                loaded[key] = (stem, model)
            else:
                loaded[key] = ("B4_FocalManhattan", None)
        return loaded

    def _plan_right(self, grid_map: MapVersion, pos: Coord) -> SearchResult:
        label, model = self.models[self.active_mode_key]
        if model is None:
            return focal_search(
                grid_map,
                pos,
                self.goal,
                w_num=self.w_num,
                w_den=self.w_den,
                focal_key_mode="h_adm",
                planner_name="B4_FocalManhattan",
            )
        return focal_search(
            grid_map,
            pos,
            self.goal,
            w_num=self.w_num,
            w_den=self.w_den,
            model=model,
            focal_key_mode="h_hat",
            planner_name=label,
        )

    def _build_hud(
        self,
        res: SearchResult,
        ref_opt: SearchResult,
        pos: Coord,
        steps: int,
    ) -> PaneHUD:
        c_opt = ref_opt.cost if ref_opt.found else -1
        if not res.found:
            ratio_str = "INF"
            bound = "UNFOUND"
        elif c_opt > 0:
            ratio_str = f"{res.cost / c_opt:.3f}"
            bound = "PASS" if res.satisfies_bound(optimal_cost=c_opt) else "FAIL"
        else:
            ratio_str = "1.000"
            bound = "PASS" if res.satisfies_bound(optimal_cost=max(0, c_opt)) else "FAIL"

        return PaneHUD(
            planner_name=res.planner_name or "Planner",
            w_str=f"{res.w:.2f}",
            expansions=res.expansions,
            cost=res.cost,
            c_ratio_str=ratio_str,
            bound_status=bound,
            replan_ms=res.runtime_ms,
            step_count=steps,
            reached_goal=(pos == self.goal),
        )

    def _protected(self) -> set[Coord]:
        return {self.start, self.goal, self.pos_left, self.pos_right}

    def replan_both(self) -> None:
        self.plan_left = astar(self.current_map, self.pos_left, self.goal)
        # Compute right-pane exact optimal reference from pos_right for bound verification
        ref_right = self.plan_left if self.pos_left == self.pos_right else astar(self.current_map, self.pos_right, self.goal)
        self.plan_right = self._plan_right(self.current_map, self.pos_right)
        self.hud_left = self._build_hud(self.plan_left, self.plan_left, self.pos_left, self.steps_left)
        self.hud_right = self._build_hud(self.plan_right, ref_right, self.pos_right, self.steps_right)

    def inject_blocked_aisle(self) -> None:
        self.event_counter += 1
        ev = apply_s1_blocked_aisles(
            self.current_map,
            k=max(0.01, self.k * 0.5),
            seed=self.seed + self.event_counter * 17,
            num_events=1,
            protected_cells=self._protected(),
        )
        self.current_map = ev.map_version
        self.replan_both()

    def inject_hotspot(self) -> None:
        self.event_counter += 1
        ev = apply_s2_hotspots(
            self.current_map,
            k=max(0.01, self.k),
            seed=self.seed + self.event_counter * 31,
            relax_fraction=0.25,
        )
        self.current_map = ev.map_version
        self.replan_both()

    def inject_moving_blockers(self) -> None:
        self.event_counter += 1
        ev = apply_s3_moving_blockers(
            self.current_map,
            k=max(0.01, self.k * 0.5),
            seed=self.seed + self.event_counter * 53,
            blocker_count_range=(5, 12),
            walk_steps=3,
            protected_cells=self._protected(),
            previous_blockers=self.prev_blockers,
        )
        self.prev_blockers = tuple(ev.metadata.get("blocker_positions", ()))
        self.current_map = ev.map_version
        self.replan_both()

    def switch_planner_mode(self, mode_key: str) -> None:
        if mode_key in self.models:
            self.active_mode_key = mode_key
            self.replan_both()

    def reset(self) -> None:
        self.tick = 0
        self.event_counter = 0
        self.current_map = self.base_map
        self.prev_blockers = ()
        self.pos_left = self.start
        self.pos_right = self.start
        self.trail_left = [self.start]
        self.trail_right = [self.start]
        self.steps_left = 0
        self.steps_right = 0
        self.replan_both()

    def step(self, scripted_event_interval: int = 8) -> None:
        """Advance both robots by 1 step along their current plans, triggering dynamic events."""
        if self.paused:
            return
        self.tick += 1

        if scripted_event_interval > 0 and self.tick % scripted_event_interval == 0:
            if self.scenario == "S1":
                self.inject_blocked_aisle()
            elif self.scenario == "S2":
                self.inject_hotspot()
            elif self.scenario == "S3":
                self.inject_moving_blockers()
            elif self.scenario == "S4":
                ev = apply_dynamic_scenario(
                    self.base_map,
                    scenario="S4",
                    k=self.k,
                    seed=self.seed + self.tick * 97,
                    protected_cells=self._protected(),
                )
                self.current_map = ev.map_version
                self.replan_both()

        if self.pos_left != self.goal:
            if not self.plan_left.found or len(self.plan_left.path) < 2:
                self.plan_left = astar(self.current_map, self.pos_left, self.goal)
            if self.plan_left.found and len(self.plan_left.path) >= 2:
                nxt = self.plan_left.path[1]
                if self.current_map.is_traversable(*nxt):
                    self.pos_left = nxt
                    self.trail_left.append(nxt)
                    self.steps_left += 1
                    self.plan_left = astar(self.current_map, self.pos_left, self.goal)

        if self.pos_right != self.goal:
            if not self.plan_right.found or len(self.plan_right.path) < 2:
                self.plan_right = self._plan_right(self.current_map, self.pos_right)
            if self.plan_right.found and len(self.plan_right.path) >= 2:
                nxt = self.plan_right.path[1]
                if self.current_map.is_traversable(*nxt):
                    self.pos_right = nxt
                    self.trail_right.append(nxt)
                    self.steps_right += 1
                    self.plan_right = self._plan_right(self.current_map, self.pos_right)

        ref_right = self.plan_left if self.pos_left == self.pos_right else astar(self.current_map, self.pos_right, self.goal)
        self.hud_left = self._build_hud(self.plan_left, self.plan_left, self.pos_left, self.steps_left)
        self.hud_right = self._build_hud(self.plan_right, ref_right, self.pos_right, self.steps_right)

    def run_pygame(self, max_steps: int = 120, cell_px: int = 5, fps: int = 12) -> list[tuple[PaneHUD, PaneHUD]]:
        """Launch Pygame rendering loop (supports --headless via SDL_VIDEODRIVER=dummy)."""
        if self.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        import pygame

        pygame.init()
        pygame.font.init()

        gw = self.current_map.width
        gh = self.current_map.height
        pad = 16
        hud_h = 92
        pane_w = max(320, gw * cell_px)
        win_w = pane_w * 2 + pad * 3
        win_h = gh * cell_px + hud_h + pad * 2

        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("Warehouse Replanning: A* (B1) vs B6 Focal Search")
        font = pygame.font.Font(None, 20)
        small_font = pygame.font.Font(None, 16)
        clock = pygame.time.Clock()

        history: list[tuple[PaneHUD, PaneHUD]] = []
        running = True
        step_i = 0

        def draw_pane(
            ox: int,
            oy: int,
            plan: SearchResult,
            trail: Sequence[Coord],
            pos: Coord,
            hud: PaneHUD,
        ) -> None:
            obs = self.current_map.obstacles
            costs = self.current_map.cost_grid
            for r in range(gh):
                py = oy + r * cell_px
                for c in range(gw):
                    px = ox + c * cell_px
                    if obs[r, c] == 1:
                        color = (42, 48, 60)
                    else:
                        cval = int(costs[r, c])
                        if cval <= COST_SCALE:
                            color = (242, 244, 248)
                        elif cval == 3:
                            color = (255, 232, 165)
                        elif cval == 4:
                            color = (255, 185, 100)
                        else:
                            color = (235, 105, 90)
                    pygame.draw.rect(screen, color, (px, py, cell_px, cell_px))

            # Draw traversed trail & planned path
            for tx, ty in trail:
                pygame.draw.rect(screen, (140, 190, 255), (ox + tx * cell_px, oy + ty * cell_px, cell_px, cell_px))
            if plan.found:
                for px_c, py_c in plan.path:
                    pygame.draw.rect(screen, (40, 120, 220), (ox + px_c * cell_px, oy + py_c * cell_px, cell_px, cell_px))

            # Draw goal and robot
            gx, gy = self.goal
            rx, ry = pos
            pygame.draw.rect(screen, (34, 177, 76), (ox + gx * cell_px, oy + gy * cell_px, max(cell_px, 4), max(cell_px, 4)))
            pygame.draw.rect(screen, (220, 38, 38), (ox + rx * cell_px, oy + ry * cell_px, max(cell_px, 4), max(cell_px, 4)))

            # HUD overlay below grid
            hy = oy + gh * cell_px + 8
            lines = [
                f"{hud.planner_name} (w={hud.w_str}) | Bound: {hud.bound_status}",
                f"Exp: {hud.expansions} | Cost: {hud.cost} | C/C*: {hud.c_ratio_str} | Replan: {hud.replan_ms:.2f} ms",
                f"Steps: {hud.step_count} | Goal: {'REACHED' if hud.reached_goal else 'EN ROUTE'}",
            ]
            for li, txt in enumerate(lines):
                surf = font.render(txt, True, (235, 240, 245))
                screen.blit(surf, (ox, hy + li * 20))

        try:
            while running and step_i < max_steps:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            self.paused = not self.paused
                        elif event.key == pygame.K_b:
                            self.inject_blocked_aisle()
                        elif event.key == pygame.K_c:
                            self.inject_hotspot()
                        elif event.key == pygame.K_m:
                            self.inject_moving_blockers()
                        elif event.key == pygame.K_r:
                            self.reset()
                        elif event.key == pygame.K_1:
                            self.switch_planner_mode("1")
                        elif event.key == pygame.K_2:
                            self.switch_planner_mode("2")
                        elif event.key == pygame.K_3:
                            self.switch_planner_mode("3")

                self.step()
                history.append((self.hud_left, self.hud_right))
                step_i += 1

                screen.fill((20, 24, 30))
                draw_pane(pad, pad, self.plan_left, self.trail_left, self.pos_left, self.hud_left)
                draw_pane(pad * 2 + pane_w, pad, self.plan_right, self.trail_right, self.pos_right, self.hud_right)

                controls = small_font.render(
                    "Keys: [SPACE] Pause  [B] Block Aisle  [C] Congestion  [M] Moving Blockers  [R] Reset  [1/2/3] B6a/b/c",
                    True,
                    (175, 185, 200),
                )
                screen.blit(controls, (pad, win_h - 22))
                pygame.display.flip()

                if not self.headless:
                    clock.tick(fps)

                if self.hud_left.reached_goal and self.hud_right.reached_goal:
                    break
        finally:
            pygame.quit()

        return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive warehouse replanning demo (A* vs B6).")
    parser.add_argument("--map", default="warehouse-10-20-10-2-1")
    parser.add_argument("--scenario", default="S4", choices=["S0", "S1", "S2", "S3", "S4"])
    parser.add_argument("--k", type=float, default=0.05)
    parser.add_argument("--w", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    grid = load_configured_movingai_map(args.map)
    demo = WarehouseReplayDemo(
        base_map=grid,
        w=args.w,
        scenario=args.scenario,
        k=args.k,
        seed=args.seed,
        headless=args.headless,
    )
    history = demo.run_pygame(max_steps=args.steps)
    if history:
        hl, hr = history[-1]
        print(
            f"Completed {len(history)} steps | "
            f"Left({hl.planner_name}): steps={hl.step_count}, cost={hl.cost}, bound={hl.bound_status} | "
            f"Right({hr.planner_name}): steps={hr.step_count}, cost={hr.cost}, bound={hr.bound_status}"
        )


if __name__ == "__main__":
    main()
