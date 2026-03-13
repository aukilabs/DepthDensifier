"""CLI wrapper for create_quick_visualization: COLMAP + optional RGBD overlay."""

from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import tyro

from depthdensifier.visualizer import create_quick_visualization


# ==============================================================================
# Configuration
# ==============================================================================

@dataclass
class PathsConfig:
    """Input and output paths."""
    colmap_path: Path = Path("data/360_v2/bicycle/sparse/0")
    """Path to COLMAP reconstruction (e.g. sparse/0)."""
    output_path: Path | None = Path("viz.html")
    """If set, save interactive HTML to this path."""


@dataclass
class RGBDConfig:
    """Optional RGBD overlay: depth + RGB for one image in the reconstruction."""
    image_name: str | None = None
    """Image filename in the reconstruction (e.g. frame_001.jpg). Required for RGBD overlay."""
    image_dir: Path | None = None
    """Directory containing RGB images. Used as image_dir / image_name for RGB."""
    depth_path: Path | None = None
    """Path to depth map: .npy (H,W) float array. Required for RGBD overlay."""


@dataclass
class QuickVizConfig:
    """Configuration for the quick visualization script."""
    paths: PathsConfig = field(default_factory=PathsConfig)
    rgbd: RGBDConfig = field(default_factory=RGBDConfig)


def _load_rgbd_from_paths(
    colmap_path: Path,
    image_name: str,
    image_dir: Path,
    depth_path: Path,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Load depth, optional RGB, K and cam_from_world from COLMAP + files."""
    import pycolmap
    from PIL import Image

    rec = pycolmap.Reconstruction(str(colmap_path))
    image = None
    for im in rec.images.values():
        if im.name == image_name:
            image = im
            break
    if image is None:
        raise FileNotFoundError(
            f"Image '{image_name}' not found in reconstruction. "
            f"Registered names: {[im.name for im in rec.images.values()][:5]}..."
        )

    camera = rec.cameras[image.camera_id]
    K = camera.calibration_matrix()
    cam_from_world = image.cam_from_world().matrix()[:3, :]

    depth = np.load(depth_path)
    if depth.ndim != 2:
        raise ValueError(f"Expected depth shape (H, W), got {depth.shape}")

    rgb_path = image_dir / image_name
    if not rgb_path.exists():
        raise FileNotFoundError(f"RGB image not found: {rgb_path}")
    rgb_image = np.array(Image.open(rgb_path).convert("RGB"))

    if rgb_image.shape[:2] != depth.shape[:2]:
        raise ValueError(
            f"Depth shape {depth.shape} does not match RGB shape {rgb_image.shape[:2]}"
        )

    return depth, rgb_image, K, cam_from_world


def main(config: QuickVizConfig) -> None:
    """Run quick visualization: COLMAP only, or COLMAP + RGBD overlay."""
    colmap_path = config.paths.colmap_path
    if not colmap_path.exists():
        raise FileNotFoundError(f"COLMAP path not found: {colmap_path}")

    depth_map = None
    rgb_image = None
    K = None
    cam_from_world = None

    r = config.rgbd
    if r.image_name is not None and r.depth_path is not None:
        if r.image_dir is None:
            raise ValueError("For RGBD overlay, --rgbd.image-dir is required when using --rgbd.image-name and --rgbd.depth-path.")
        depth_map, rgb_image, K, cam_from_world = _load_rgbd_from_paths(
            colmap_path, r.image_name, r.image_dir, r.depth_path
        )

    create_quick_visualization(
        colmap_path=colmap_path,
        depth_map=depth_map,
        rgb_image=rgb_image,
        K=K,
        cam_from_world=cam_from_world,
        output_path=config.paths.output_path,
    )

    if config.paths.output_path:
        print(f"Saved visualization to {config.paths.output_path}")
    else:
        print("Set paths.output_path to save HTML (e.g. --paths.output-path out.html)")


if __name__ == "__main__":
    config = tyro.cli(QuickVizConfig)
    main(config)
