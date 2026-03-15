"""
Matplotlib 3D point cloud visualization for Jupyter notebooks.
Use this instead of pcd_vis_o3d when running in a notebook (no Open3D window).
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def _normalize_colors(colors: np.ndarray) -> np.ndarray:
    """Ensure colors are in [0, 1] for matplotlib."""
    out = np.asarray(colors, dtype=np.float64)
    if out.size == 0:
        return out
    if np.nanmax(out) > 1.0:
        out = np.clip(out / 255.0, 0, 1)
    return np.clip(out, 0, 1)


def _draw_frame_axis(ax: Axes3D, origin=(0, 0, 0), size=0.1):
    """Draw XYZ coordinate frame arrows."""
    o = np.array(origin)
    ax.quiver(o[0], o[1], o[2], size, 0, 0, color="r", arrow_length_ratio=0.15, linewidth=2)
    ax.quiver(o[0], o[1], o[2], 0, size, 0, color="g", arrow_length_ratio=0.15, linewidth=2)
    ax.quiver(o[0], o[1], o[2], 0, 0, size, color="b", arrow_length_ratio=0.15, linewidth=2)


def plot_point_cloud_frame(
    points: np.ndarray,
    colors: np.ndarray,
    ax=None,
    point_size=2.0,
    add_frame_axis=False,
    frame_size=0.1,
    title=None,
    figsize=(8, 8),
):
    """
    Plot a single frame of a point cloud in 3D.

    Args:
        points: (N, 3) xyz coordinates.
        colors: (N, 3) rgb in [0,1] or [0,255].
        ax: Optional matplotlib 3D axes. If None, creates new figure.
        point_size: Scatter point size.
        add_frame_axis: If True, draw XYZ frame at origin.
        frame_size: Length of frame arrows.
        title: Title for the plot.
        figsize: Figure size when ax is None.

    Returns:
        The Axes3D instance used.
    """
    colors = _normalize_colors(colors)
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    ax.clear()
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=colors,
        s=point_size,
        marker=".",
        alpha=0.8,
    )
    if add_frame_axis:
        _draw_frame_axis(ax, origin=(0, 0, 0), size=frame_size)
    if title:
        ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    # Equal aspect so geometry isn't distorted
    pts = np.asarray(points)
    if pts.size > 0:
        c = pts.mean(axis=0)
        r = max(0.1, float(np.ptp(pts, axis=0).max()) / 2)
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
    return ax


def run_pcd_vis_notebook_grid(
    pcd_arr: np.ndarray,
    num_frames=10,
    step=1,
    add_frame_axis=True,
    point_size=1.5,
    frame_size=0.1,
    ncols=5,
    figsize=None,
):
    """
    Visualize a point cloud sequence as a grid of frames (no ipywidgets).
    Works in any notebook environment including Cursor/VS Code.

    Args:
        pcd_arr: (T, N, 6) array — T frames, N points, 6 = xyz + rgb.
        num_frames: Max number of frames to show in the grid.
        step: Show every `step`-th frame (1 = consecutive).
        add_frame_axis: Whether to draw the XYZ coordinate frame.
        point_size: Scatter point size.
        frame_size: Coordinate frame arrow length.
        ncols: Number of columns in the grid.
        figsize: (width, height) for the figure. Default (4*ncols, 4*nrows).
    """
    pcd_arr = np.asarray(pcd_arr, dtype=np.float64)
    if pcd_arr.size > 0 and np.nanmax(pcd_arr[:, :, 3:6]) > 1.0:
        pcd_arr = pcd_arr.copy()
        pcd_arr[:, :, 3:6] = np.clip(pcd_arr[:, :, 3:6] / 255.0, 0, 1)

    n_frames_total = pcd_arr.shape[0]
    indices = np.arange(0, n_frames_total, step)
    indices = indices[:num_frames]
    if indices.size == 0:
        indices = np.array([0])

    n_plots = len(indices)
    ncols = min(ncols, n_plots)
    nrows = (n_plots + ncols - 1) // ncols
    if figsize is None:
        figsize = (4 * ncols, 4 * nrows)
    fig = plt.figure(figsize=figsize)
    for k, i in enumerate(indices):
        ax = fig.add_subplot(nrows, ncols, k + 1, projection="3d")
        points = pcd_arr[i, :, :3]
        colors = pcd_arr[i, :, 3:6]
        plot_point_cloud_frame(
            points,
            colors,
            ax=ax,
            point_size=point_size,
            add_frame_axis=add_frame_axis,
            frame_size=frame_size,
            title=f"Frame {i}",
        )
    plt.tight_layout()
    plt.show()


def run_pcd_vis_notebook(
    pcd_arr: np.ndarray,
    add_frame_axis=True,
    point_size=2.0,
    frame_size=0.1,
    step=1,
):
    """
    Visualize a point cloud sequence in the notebook.

    Uses a grid of frames (no ipywidgets) so it works in Cursor/VS Code and
    any Jupyter environment. Same semantic API as run_pcd_vis_window in pcd_vis_o3d.

    Args:
        pcd_arr: (T, N, 6) array — T frames, N points, 6 = xyz + rgb.
        add_frame_axis: Whether to draw the XYZ coordinate frame.
        point_size: Scatter point size.
        frame_size: Coordinate frame arrow length.
        step: Show every `step`-th frame.
    """
    run_pcd_vis_notebook_grid(
        pcd_arr,
        num_frames=15,
        step=step,
        add_frame_axis=add_frame_axis,
        point_size=point_size,
        frame_size=frame_size,
        ncols=5,
    )


def run_pcd_vis_notebook_single(
    pcd_arr: np.ndarray,
    frame_idx=0,
    add_frame_axis=True,
    point_size=2.0,
    frame_size=0.1,
    figsize=(8, 8),
):
    """
    Show a single frame of a point cloud sequence in the notebook (no slider).

    Args:
        pcd_arr: (T, N, 6) or (N, 6). If 3D, frame_idx selects the frame.
        frame_idx: Which frame to show when pcd_arr has shape (T, N, 6).
        add_frame_axis: Whether to draw the XYZ coordinate frame.
        point_size: Scatter point size.
        frame_size: Coordinate frame arrow length.
        figsize: Figure size.
    """
    pcd_arr = np.asarray(pcd_arr, dtype=np.float64)
    if pcd_arr.ndim == 2:
        points = pcd_arr[:, :3]
        colors = pcd_arr[:, 3:6]
    else:
        if pcd_arr.size > 0 and np.nanmax(pcd_arr[:, :, 3:6]) > 1.0:
            pcd_arr = pcd_arr.copy()
            pcd_arr[:, :, 3:6] = np.clip(pcd_arr[:, :, 3:6] / 255.0, 0, 1)
        points = pcd_arr[frame_idx, :, :3]
        colors = pcd_arr[frame_idx, :, 3:6]
    plot_point_cloud_frame(
        points,
        colors,
        ax=None,
        point_size=point_size,
        add_frame_axis=add_frame_axis,
        frame_size=frame_size,
        title=f"Frame {frame_idx}" if pcd_arr.ndim == 3 else None,
        figsize=figsize,
    )
    plt.tight_layout()
    plt.show()
