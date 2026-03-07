"""
replay.py

Trajectory replayer and GIF exporter for LunarSwarm-RL.

Usage:
    # Record a trajectory from best_model.pt
    python replay.py record --checkpoint checkpoints/best_model.pt --out trajectory.pkl

    # Replay and export GIF
    python replay.py replay --trajectory trajectory.pkl --gif demo.gif

    # Replay live (no GIF export)
    python replay.py replay --trajectory trajectory.pkl

    # Record K=0 ablation trajectory
    python replay.py record --checkpoint checkpoints/ablation-k0/best_model.pt \
        --comm-k 0 --out trajectory-k0.pkl
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import logging
import pickle
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import pygame
from PIL import Image

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from renderer import LunarRenderer
from trajectory import record_trajectory

logger = logging.getLogger(__name__)

GIF_FPS  = 2
GIF_CELL = 32
LIVE_CELL= 40


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def replay_trajectory(
    trajectory_path: str,
    gif_path:        str | None,
    cell_size:       int,
    fps:             int = GIF_FPS,
) -> None:
    """
    Load and replay a saved trajectory. Optionally export to GIF.

    Args:
        trajectory_path: path to trajectory pickle
        gif_path       : path to save GIF, or None for live-only
        cell_size      : pixels per cell (32 for GIF, 40 for live)
    """
    frames               = _load_trajectory(trajectory_path)
    surface, rend, clock = _init_pygame(cell_size, frames)
    pil_frames           = _run_replay_loop(frames, surface, rend, clock, gif_path, fps)
    pygame.quit()
    if gif_path and pil_frames:
        _export_gif(pil_frames, gif_path, fps)


def _load_trajectory(path: str) -> list:
    """Load and return trajectory frames from pickle file."""
    with open(path, "rb") as f:
        frames = pickle.load(f)
    logger.info("Loaded trajectory | frames=%d", len(frames))
    return frames


def _init_pygame(cell_size: int, frames: list) -> tuple:
    """Initialise Pygame and return (surface, renderer, clock)."""
    grid_size = frames[0]["terrain"].shape[0]
    pygame.init()
    rend    = LunarRenderer(cell_size=cell_size, grid_size=grid_size)
    surface = pygame.display.set_mode((rend.win_w, rend.win_h))
    pygame.display.set_caption("LunarSwarm-RL")
    clock   = pygame.time.Clock()
    return surface, rend, clock


def _run_replay_loop(
    frames:   list,
    surface:  pygame.Surface,
    rend:     LunarRenderer,
    clock:    pygame.time.Clock,
    gif_path: str | None,
    fps:      int,
) -> list:
    """Run the main replay loop. Returns PIL frames if gif_path set, else None."""
    pil_frames = [] if gif_path else None
    for frame_idx, frame in enumerate(frames):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return pil_frames
        rend.draw_frame(surface, frame, frame_idx % 6)
        pygame.display.flip()
        if pil_frames is not None:
            pil_frames.append(_capture_frame(surface))
        clock.tick(fps)
    return pil_frames


def _capture_frame(surface: pygame.Surface) -> Image.Image:
    """Capture the current Pygame surface as a PIL Image."""
    raw = pygame.surfarray.array3d(surface)
    return Image.fromarray(raw.transpose(1, 0, 2))


def _export_gif(frames: list, path: str, fps: int) -> None:
    """Save PIL frames as an animated GIF."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / fps)
    frames[0].save(
        path,
        save_all      = True,
        append_images = frames[1:],
        duration      = duration_ms,
        loop          = 0,
    )
    logger.info("GIF exported | path=%s frames=%d fps=%d", path, len(frames), fps)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for record and replay subcommands."""
    p   = argparse.ArgumentParser(description="LunarSwarm-RL trajectory recorder/replayer")
    sub = p.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="Record a trajectory from a checkpoint")
    rec.add_argument("--checkpoint", type=str, required=True)
    rec.add_argument("--out",        type=str, default="trajectory.pkl")
    rec.add_argument("--comm-k",      type=int,   default=2)
    rec.add_argument("--crater-prob", type=float, default=None,
                     help="Override crater spawn probability (env. crater_prob).")
    rec.add_argument("--device",      type=str,   default="cpu")

    rep = sub.add_parser("replay", help="Replay a saved trajectory")
    rep.add_argument("--trajectory", type=str, required=True)
    rep.add_argument("--gif",        type=str, default=None)
    rep.add_argument("--cell-size",  type=int, default=None,
                     help="Override cell size (default: 32 for GIF, 40 for live)")
    rep.add_argument("--fps",        type=int, default=GIF_FPS,
                     help="Playback speed (frames per second). Lower = slower.")

    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def _configure_logging(debug: bool) -> None:
    """Configure root logger."""
    logging.basicConfig(
        level   = logging.DEBUG if debug else logging.INFO,
        format  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt = "%H:%M:%S",
    )


def main() -> None:
    """Entry point — dispatch to record or replay."""
    args = _parse_args()
    _configure_logging(args.debug)
    if args.command == "record":
        record_trajectory(
            checkpoint   = args.checkpoint,
            out_path     = args.out,
            comm_k       = args.comm_k,
            device       = args.device,
            crater_prob  = args.crater_prob,
        )
    elif args.command == "replay":
        cell_size = args.cell_size or (GIF_CELL if args.gif else LIVE_CELL)
        replay_trajectory(
            trajectory_path = args.trajectory,
            gif_path        = args.gif,
            cell_size       = cell_size,
            fps             = args.fps,
        )


if __name__ == "__main__":
    main()
