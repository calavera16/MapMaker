import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import contextily as ctx
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
import imageio_ffmpeg
import os

# Set ffmpeg path from imageio
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def visualize_timeline(
    csv_file="timeline_parsed.csv", output_file="timeline_enhanced_dark.mp4"
):
    print("Loading data...")
    df = pd.read_csv(csv_file)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df = df[(df["lat"].between(-90, 90)) & (df["lon"].between(-180, 180))]

    # Convert to Web Mercator
    geometry = [Point(xy) for xy in zip(df["lon"], df["lat"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    gdf = gdf.to_crs(epsg=3857)
    gdf["x"] = gdf.geometry.x
    gdf["y"] = gdf.geometry.y

    if gdf.empty:
        return

    # Resample - 1 hour intervals
    df_resampled = gdf.set_index("timestamp")
    df_resampled = (
        df_resampled[["x", "y"]].resample("1h").mean().interpolate(method="linear")
    )
    df_resampled = df_resampled.reset_index()

    # Cap frames for sanity
    max_frames = 2000
    if len(df_resampled) > max_frames:
        step = len(df_resampled) // max_frames
        df_resampled = df_resampled.iloc[::step]

    # Smooth the PATH itself first to reduce micro-jitter in the dot
    window = 5
    df_resampled["x"] = (
        df_resampled["x"].rolling(window=window, center=True, min_periods=1).mean()
    )
    df_resampled["y"] = (
        df_resampled["y"].rolling(window=window, center=True, min_periods=1).mean()
    )

    print(f"Animating {len(df_resampled)} frames...")

    # High DPI for detailed map tiles!
    fig, ax = plt.subplots(figsize=(12, 12), dpi=150)
    ax.set_aspect("equal")
    ax.axis("off")

    # Dark Mode Styling
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    # Plot elements
    # Glowing effect: multiple layers for the dot
    (point_glow,) = ax.plot(
        [],
        [],
        "o",
        color="#00FFFF",
        alpha=0.3,
        markersize=25,
        markeredgecolor="none",
        zorder=9,
    )
    (point,) = ax.plot(
        [], [], "o", color="#FFFFFF", markersize=8, markeredgecolor="none", zorder=10
    )
    # Trail
    (trail,) = ax.plot([], [], "-", color="#00FFFF", alpha=0.8, linewidth=2, zorder=5)

    # Month display - Minimalist White
    month_text = ax.text(
        0.5,
        0.90,
        "",
        transform=ax.transAxes,
        color="white",
        fontsize=28,
        fontweight="light",
        ha="center",
        fontfamily="sans-serif",
    )

    def init():
        return point, point_glow, trail, month_text

    x_data = df_resampled["x"].values
    y_data = df_resampled["y"].values
    dates = df_resampled["timestamp"].dt.strftime("%B").values  # Month only

    # --- DYNAMIC CAMERA LOGIC ---

    # 1. Target Zoom (Radius)
    # Calculate speed
    dists = np.sqrt(
        np.diff(x_data, prepend=x_data[0]) ** 2
        + np.diff(y_data, prepend=y_data[0]) ** 2
    )
    # Heavy smoothing on speed to avoid jittery zoom
    smooth_dists = np.convolve(dists, np.ones(50) / 50, mode="same")

    # Map speed to radius
    min_r = 5000  # 5km (street/city level)
    max_r = 600000  # 600km (country level)

    # Non-linear mapping: only zoom out when moving significantly
    max_speed = np.percentile(smooth_dists, 98) + 1e-6
    norm_speed = np.clip(smooth_dists / max_speed, 0, 1)
    target_radii = min_r + (max_r - min_r) * (
        norm_speed**0.4
    )  # square rootish to react fast to move

    # Ultra-smooth the RADIUS
    # Use a large window to make zoom "breathe" rather than Twitch
    camera_radii = np.convolve(target_radii, np.ones(100) / 100, mode="same")

    # 2. Camera Center Smoothing
    cam_x = np.zeros_like(x_data)
    cam_y = np.zeros_like(y_data)

    alpha = 0.05  # low alpha = heavy lag/smoothing
    curr_x, curr_y = x_data[0], y_data[0]

    for i in range(len(x_data)):
        target_x = x_data[i]
        target_y = y_data[i]

        curr_x = curr_x * (1 - alpha) + target_x * alpha
        curr_y = curr_y * (1 - alpha) + target_y * alpha

        cam_x[i] = curr_x
        cam_y[i] = curr_y

    pad = 200000
    minx, miny, maxx, maxy = gdf.total_bounds

    if (maxx - minx) > 2000000:
        print("Large area detected.")

    full_extent = [minx - pad, maxx + pad, miny - pad, maxy + pad]
    ax.set_xlim(full_extent[0], full_extent[1])
    ax.set_ylim(full_extent[2], full_extent[3])

    print("Fetching background map (DarkMatter)...")
    try:
        # CartoDB DarkMatter
        ctx.add_basemap(ax, crs=3857, source=ctx.providers.CartoDB.DarkMatter)
    except Exception as e:
        print(f"Tile fetch failed: {e}")

    def update(frame):
        # Dot Position (Actual)
        cx, cy = x_data[frame], y_data[frame]

        # Camera Position (Smoothed)
        cam_cx, cam_cy = cam_x[frame], cam_y[frame]
        r = camera_radii[frame]

        # Update artists
        point.set_data([cx], [cy])
        point_glow.set_data([cx], [cy])
        trail.set_data(x_data[: frame + 1], y_data[: frame + 1])

        current_month = dates[frame]
        # Only update text if changed to reduce flickering/cost
        if frame == 0 or dates[frame] != dates[frame - 1]:
            month_text.set_text(current_month)

        # Update camera
        ax.set_xlim(cam_cx - r, cam_cx + r)
        ax.set_ylim(cam_cy - r, cam_cy + r)

        return point, point_glow, trail, month_text

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(df_resampled),
        init_func=init,
        blit=False,
        interval=1000 / 30,
    )

    print(f"Saving {output_file}...")
    try:
        ani.save(output_file, writer="ffmpeg", fps=30, dpi=150, bitrate=5000)
        print("Success!")
    except Exception as e:
        print(f"Failed to save MP4: {e}")


if __name__ == "__main__":
    visualize_timeline()
