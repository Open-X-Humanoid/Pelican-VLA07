#!/usr/bin/env python

# Copyright 2026 WFM System Group, Beijing Innovation Center of Humanoid Robotics (X-Humanoid) and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Merge Tianyi 2.5 (RoboMIND v3 puppet/master layout) repos into one standard LeRobot dataset.

Each source repo stores the dual-arm state and action as eight separate columns, and the
collections were recorded at slightly different frame rates (26 and 27 fps). This script

1. concatenates `puppet.{arm,end_effector}_{left,right}` into a 16-dim `observation.state`
   and the matching `master.*` columns into a 16-dim `action`, laid out as
   left_joint(7) + left_gripper(1) + right_joint(7) + right_gripper(1);
2. renames the three cameras to `observation.images.{cam_head,cam_left_wrist,cam_right_wrist}`;
3. retimes every repo to `--fps`: frame k is placed at k / fps, videos are remuxed with
   `ffmpeg -itsscale` (no re-encode). A frame-indexed policy (chunk = the next N frames) sees
   exactly the same training samples as it would on the source repos;
4. aggregates the repos with `lerobot.datasets.aggregate.aggregate_datasets`;
5. optionally replaces the `observation.state` / `action` stats with externally computed ones
   (e.g. relative-action stats), in the same layout.

Example:

    python examples/port_datasets/port_tianyi.py \
        --src-root /path/to/tianyi2.5/hang_clothes \
        --repo-list tianyi_hang_clothes_repos.txt \
        --output-dir /path/to/lerobot_data/tianyi_hang_clothes \
        --repo-id local/tianyi_hang_clothes \
        --fps 27 \
        --external-stats /path/to/tianyi2.5/delta/stats.json
"""

import argparse
import json
import logging
import shutil
import subprocess
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.datasets.io_utils import load_stats, write_info, write_stats

LEFT, RIGHT = "left", "right"
STATE_KEYS = [
    "puppet.arm_left_position_align.data",
    "puppet.end_effector_left_position_align.data",
    "puppet.arm_right_position_align.data",
    "puppet.end_effector_right_position_align.data",
]
ACTION_KEYS = [
    "master.arm_left_position_align.data",
    "master.end_effector_left_position_align.data",
    "master.arm_right_position_align.data",
    "master.end_effector_right_position_align.data",
]
CAMERAS = {
    "camera_observations.color_images.camera_head": "observation.images.cam_head",
    "camera_observations.color_images.camera_left": "observation.images.cam_left_wrist",
    "camera_observations.color_images.camera_right": "observation.images.cam_right_wrist",
}
JOINT_NAMES = [
    *[f"{LEFT}_joint_{i}" for i in range(1, 8)],
    f"{LEFT}_gripper",
    *[f"{RIGHT}_joint_{i}" for i in range(1, 8)],
    f"{RIGHT}_gripper",
]
QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]


def _stack(df: pd.DataFrame, keys: list[str]) -> np.ndarray:
    parts = []
    for key in keys:
        column = df[key].to_numpy()
        parts.append(np.stack(column) if column.dtype == object else column[:, None])
    return np.concatenate(parts, axis=1).astype(np.float32)


def _concat_stats(stats: dict, keys: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for name in ("min", "max", "mean", "std"):
        out[name] = np.concatenate(
            [np.asarray(stats[key][name], dtype=np.float64).reshape(-1) for key in keys]
        )
    out["count"] = np.asarray(stats[keys[0]]["count"]).reshape(-1)
    return out


def _ffprobe(path: Path, entries: str) -> list[str]:
    out = subprocess.run(  # nosec B607
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def _remux(src: Path, dst: Path, src_fps: int, fps: int) -> None:
    """Copy `src` so that frame k is presented at exactly k / fps, without re-encoding.

    `-itsscale` rounds in the input time base, so the stream first moves to one fine enough for
    the scaled timestamps to stay integers, and only then is scaled into the output time base.
    LeRobot seeks by `round(t * average_fps)`, which is off by a frame as soon as they are not.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src_fps == fps:
        dst.symlink_to(src.resolve())
        return
    time_base = _ffprobe(src, "stream=time_base")[0]
    src_ticks = int(time_base.split("/")[1])
    if (src_ticks * fps) % src_fps:
        raise ValueError(
            f"{src}: time base {time_base} cannot be retimed from {src_fps} to {fps} fps exactly"
        )
    fine = dst.with_suffix(".fine.mp4")
    subprocess.run(  # nosec B607
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c", "copy", "-an",
         "-video_track_timescale", str(src_ticks * fps), str(fine)],
        check=True,
    )  # fmt: skip
    subprocess.run(  # nosec B607
        ["ffmpeg", "-v", "error", "-y", "-itsscale", repr(src_fps / fps), "-i", str(fine), "-c", "copy", "-an",
         "-video_track_timescale", str(src_ticks * fps // src_fps), str(dst)],
        check=True,
    )  # fmt: skip
    fine.unlink()

    ticks_per_frame = src_ticks // src_fps
    pts = sorted(int(p) for p in _ffprobe(dst, "packet=pts"))
    if pts != [k * ticks_per_frame for k in range(len(pts))]:
        raise RuntimeError(f"{dst}: retimed presentation timestamps are not on the 1/{fps} s grid")


def _features(fps: int, src_info: dict) -> dict:
    features = {
        "observation.state": {"dtype": "float32", "shape": [len(JOINT_NAMES)], "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": [len(JOINT_NAMES)], "names": JOINT_NAMES},
    }
    for src_key, dst_key in CAMERAS.items():
        feature = json.loads(json.dumps(src_info["features"][src_key]))
        feature["info"]["video.fps"] = fps
        features[dst_key] = feature
    return features


def convert_repo(src_root: Path, dst_root: Path, repo_id: str, fps: int) -> None:
    """Rewrite one source repo into the standard layout at `fps`."""
    src_info = json.loads((src_root / "meta/info.json").read_text())
    scale = src_info["fps"] / fps
    features = _features(fps, src_info)

    meta = LeRobotDatasetMetadata.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        robot_type=src_info["robot_type"],
        root=dst_root,
        use_videos=True,
        chunks_size=src_info["chunks_size"],
        data_files_size_in_mb=src_info["data_files_size_in_mb"],
        video_files_size_in_mb=src_info["video_files_size_in_mb"],
    )
    hf_features = get_hf_features_from_features(meta.features)

    # Data
    frames_state, frames_action, frames_ts = [], [], []
    episode_arrays: dict[int, dict[str, list[np.ndarray]]] = {}
    for src_path in sorted((src_root / "data").glob("*/*.parquet")):
        df = pd.read_parquet(src_path)
        state, action = _stack(df, STATE_KEYS), _stack(df, ACTION_KEYS)
        timestamp = (df["frame_index"].to_numpy() / fps).astype(np.float32)
        out = {
            "observation.state": list(state),
            "action": list(action),
            "timestamp": timestamp,
            "frame_index": df["frame_index"].to_numpy(),
            "episode_index": df["episode_index"].to_numpy(),
            "index": df["index"].to_numpy(),
            "task_index": df["task_index"].to_numpy(),
        }
        table = datasets.Dataset.from_dict(out, features=hf_features, split="train").with_format("arrow")[:]
        dst_path = dst_root / src_path.relative_to(src_root)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst_path, compression="snappy")

        frames_state.append(state)
        frames_action.append(action)
        frames_ts.append(timestamp)
        for ep in np.unique(out["episode_index"]):
            sel = out["episode_index"] == ep
            arrays = episode_arrays.setdefault(
                int(ep), {"observation.state": [], "action": [], "timestamp": []}
            )
            arrays["observation.state"].append(state[sel])
            arrays["action"].append(action[sel])
            arrays["timestamp"].append(timestamp[sel, None])

    # Episodes metadata: renamed video columns, retimed spans, stats for the new columns.
    episode_files = sorted((src_root / "meta/episodes").glob("*/*.parquet"))
    if len(episode_files) != 1:
        raise NotImplementedError(f"{src_root} has {len(episode_files)} episode metadata files, expected 1")
    episodes = pd.read_parquet(episode_files[0])
    keep_stats = {"frame_index", "episode_index", "index", "task_index", *CAMERAS}
    drop = [c for c in episodes.columns if c.startswith("stats/") and c.split("/")[1] not in keep_stats]
    episodes = episodes.drop(columns=drop)
    renames = {}
    for column in episodes.columns:
        for src_key, dst_key in CAMERAS.items():
            if f"/{src_key}/" in column:
                renames[column] = column.replace(f"/{src_key}/", f"/{dst_key}/")
    episodes = episodes.rename(columns=renames)
    for dst_key in CAMERAS.values():
        for bound in ("from_timestamp", "to_timestamp"):
            episodes[f"videos/{dst_key}/{bound}"] = episodes[f"videos/{dst_key}/{bound}"] * scale
    for name in ("observation.state", "action", "timestamp"):
        per_episode = [
            get_feature_stats(
                np.concatenate(episode_arrays[int(ep)][name]), axis=0, keepdims=False, quantile_list=QUANTILES
            )
            for ep in episodes["episode_index"]
        ]
        for stat in per_episode[0]:
            episodes[f"stats/{name}/{stat}"] = [s[stat] for s in per_episode]
    episodes_dst = dst_root / episode_files[0].relative_to(src_root)
    episodes_dst.parent.mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(episodes_dst, index=False)

    # Videos: only the files episodes point at.
    for src_key, dst_key in CAMERAS.items():
        pairs = sorted(
            set(
                zip(
                    episodes[f"videos/{dst_key}/chunk_index"],
                    episodes[f"videos/{dst_key}/file_index"],
                    strict=True,
                )
            )
        )
        for chunk_idx, file_idx in pairs:
            rel = f"chunk-{chunk_idx:03d}/file-{file_idx:03d}.mp4"
            _remux(
                src_root / "videos" / src_key / rel, dst_root / "videos" / dst_key / rel, src_info["fps"], fps
            )

    shutil.copy(src_root / "meta/tasks.parquet", dst_root / "meta/tasks.parquet")

    # Info and dataset-level stats.
    meta.info.total_episodes = src_info["total_episodes"]
    meta.info.total_frames = src_info["total_frames"]
    meta.info.total_tasks = src_info["total_tasks"]
    meta.info.splits = {"train": f"0:{src_info['total_episodes']}"}
    write_info(meta.info, dst_root)

    src_stats = load_stats(src_root) or {}
    stats = {
        key: src_stats[key]
        for key in ("frame_index", "episode_index", "index", "task_index")
        if key in src_stats
    }
    for src_key, dst_key in CAMERAS.items():
        if src_key in src_stats:
            stats[dst_key] = src_stats[src_key]
    stats["observation.state"] = get_feature_stats(
        np.concatenate(frames_state), axis=0, keepdims=False, quantile_list=QUANTILES
    )
    stats["action"] = get_feature_stats(
        np.concatenate(frames_action), axis=0, keepdims=False, quantile_list=QUANTILES
    )
    stats["timestamp"] = get_feature_stats(
        np.concatenate(frames_ts)[:, None], axis=0, keepdims=False, quantile_list=QUANTILES
    )
    write_stats(stats, dst_root)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--src-root", type=Path, required=True, help="Directory the repo list is relative to."
    )
    parser.add_argument("--repo-list", type=Path, required=True, help="One repo path per line, '#' comments.")
    parser.add_argument(
        "--strip-prefix", default="hang_clothes/", help="Prefix to drop from every repo line."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, required=True, help="Frame rate every repo is retimed to.")
    parser.add_argument(
        "--work-dir", type=Path, default=None, help="Per-repo intermediates (default: output-dir + '_work')."
    )
    parser.add_argument(
        "--external-stats",
        type=Path,
        default=None,
        help="stats.json keyed by the source column names; replaces the observation.state/action stats.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    lines = [line.strip() for line in args.repo_list.read_text().splitlines()]
    repos = [line.removeprefix(args.strip_prefix) for line in lines if line and not line.startswith("#")]
    work_dir = args.work_dir or args.output_dir.with_name(args.output_dir.name + "_work")
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists")

    part_ids, part_roots = [], []
    for i, repo in enumerate(repos):
        part_id, part_root = f"part_{i:03d}", work_dir / f"part_{i:03d}"
        if part_root.exists():
            shutil.rmtree(part_root)
        logging.info("[%d/%d] converting %s", i + 1, len(repos), repo)
        convert_repo(args.src_root / repo, part_root, part_id, args.fps)
        part_ids.append(part_id)
        part_roots.append(part_root)

    aggregate_datasets(
        repo_ids=part_ids,
        aggr_repo_id=args.repo_id,
        roots=part_roots,
        aggr_root=args.output_dir,
        concatenate_videos=False,
    )

    if args.external_stats is not None:
        external = json.loads(args.external_stats.read_text())
        stats = load_stats(args.output_dir)
        stats["observation.state"] = _concat_stats(external, STATE_KEYS)
        stats["action"] = _concat_stats(external, ACTION_KEYS)
        write_stats(stats, args.output_dir)

    shutil.rmtree(work_dir)
    logging.info("Wrote %s", args.output_dir)


if __name__ == "__main__":
    main()
