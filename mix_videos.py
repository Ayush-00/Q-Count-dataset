"""Build the Q-Count videos by concatenating clips from RepCount.

Render the released dataset:
    python mix_videos.py --split train --repcount-root /path/to/RepCount/video

Sample a new annotation file (does not reproduce the released one):
    python mix_videos.py --split train --repcount-root /path/to/RepCount/video --plan
"""
import argparse
import concurrent.futures
import csv
import json
import random
from functools import partial
from pathlib import Path

from moviepy.editor import VideoFileClip, concatenate_videoclips
from tqdm import tqdm

HERE = Path(__file__).resolve().parent

# Per-split sampling settings used for the released dataset.
SPLIT_CONFIG = {
    "train": {"videos_per_class": 500, "low_rep_probability": 0.45, "allow_zero_count_clips": True},
    "test": {"videos_per_class": 75, "low_rep_probability": 0.55, "allow_zero_count_clips": False},
}

MAX_TOTAL_REPS = 30            # Maximum ground-truth count of a video.
LOW_REP_TARGET_THRESHOLD = 10  # Targets below this are "low" counts.
TARGET_DURATION_SECS = 180     # Distractors are added until the video is at least this long.
PAUSE_PROBABILITY = 0.7        # Probability of a freeze-frame pause after a positive clip.
MIN_PAUSE_SECS = 1.0
MAX_PAUSE_SECS = 2.0

CLASS_ALIASES = {"squant": "squat", "pushup": "pushups", "pullup": "pullups", "jumpjack": "jumpjacks"}


def normalize_class_name(name):
    """Unify the spelling variants of class names in the RepCount CSVs."""
    name = name.lower().replace("_", "")
    return CLASS_ALIASES.get(name, name)


# ---------------------------------------------------------------- Planning

def load_clip_metadata(csv_path, repcount_root, split):
    """Read class, count and duration of every usable RepCount clip."""
    clips = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["type"].lower() == "others":
                continue
            relative_path = f"{split}/{row['name']}"
            try:
                with VideoFileClip(str(repcount_root / relative_path)) as clip:
                    duration = clip.duration
                clips.append({"path": relative_path, "class": normalize_class_name(row["type"]),
                              "count": int(row["count"]), "duration": duration})
            except Exception as e:
                print(f"Warning: skipping {relative_path}: {e}")
    return clips


def plan_video(index, class_name, positive_pool, negative_pool, config):
    """Sample the list of events that make up one mixed video."""
    if random.random() < config["low_rep_probability"]:
        target_reps = random.randint(1, LOW_REP_TARGET_THRESHOLD - 1)
    else:
        target_reps = random.randint(LOW_REP_TARGET_THRESHOLD, MAX_TOTAL_REPS)

    # Positive clips (with replacement) until the target count is reached.
    sequence, total_reps, duration = [], 0, 0
    while total_reps < target_reps:
        fittable = [c for c in positive_pool
                    if c["count"] <= target_reps - total_reps
                    and (config["allow_zero_count_clips"] or c["count"] > 0)]
        if not fittable:
            break
        clip = random.choice(fittable)
        sequence.append(clip)
        total_reps += clip["count"]
        duration += clip["duration"]
        if random.random() < PAUSE_PROBABILITY:
            pause = random.uniform(MIN_PAUSE_SECS, MAX_PAUSE_SECS)
            sequence.append({"class": "pause", "count": 0, "duration": pause, "path": "pause_placeholder"})
            duration += pause

    if not any(c["class"] == class_name for c in sequence):
        return None

    # Distractor clips from other classes, inserted at random positions.
    distractors = []
    while duration < TARGET_DURATION_SECS:
        clip = random.choice(negative_pool)
        distractors.append(clip)
        duration += clip["duration"]
    for clip in distractors:
        sequence.insert(random.randint(0, len(sequence)), clip)

    events, running_time = [], 0.0
    for clip in sequence:
        end_time = running_time + clip["duration"]
        event = {"start_time": round(running_time, 2), "end_time": round(end_time, 2),
                 "label": clip["class"], "source_path": clip["path"]}
        if clip["class"] == class_name:
            event["count"] = clip["count"]
        events.append(event)
        running_time = end_time

    return {"video_filename": f"{class_name}_{index:03d}.mp4", "positive_class": class_name,
            "total_rep_count": total_reps, "total_duration_secs": sum(c["duration"] for c in sequence),
            "events": events}


def plan_dataset(clips, config):
    annotations = []
    for class_name in sorted({c["class"] for c in clips}):
        positive_pool = [c for c in clips if c["class"] == class_name]
        negative_pool = [c for c in clips if c["class"] != class_name]
        if not negative_pool:
            continue
        for i in range(config["videos_per_class"]):
            video = plan_video(i + 1, class_name, positive_pool, negative_pool, config)
            if video:
                annotations.append(video)
    return annotations


# ---------------------------------------------------------------- Rendering

def render_video(video, repcount_root, video_dir):
    """Render one annotation entry. Returns an error message, or None on success."""
    name = video["video_filename"]
    output_path = video_dir / name
    if output_path.exists():
        return None
    # Write under a temporary name so that an interrupted run leaves no
    # truncated file that would be skipped next time.
    partial_path = video_dir / f"{output_path.stem}.partial.mp4"

    sources, clips, final_clip = [], [], None
    try:
        for event in video["events"]:
            if event["label"] == "pause":
                if sources:  # Freeze the last frame of the previous clip.
                    previous = sources[-1]
                    frame = previous.to_ImageClip(t=previous.duration - 0.04)
                    clips.append(frame.set_duration(event["end_time"] - event["start_time"]))
                continue
            # A missing clip raises here: skipping it would make the count wrong.
            source = VideoFileClip(str(repcount_root / event["source_path"]))
            sources.append(source)
            clips.append(source)

        final_clip = concatenate_videoclips(clips, method="compose")
        final_clip.write_videofile(
            str(partial_path), codec="libx264", audio_codec="aac",
            temp_audiofile=str(video_dir / f"{output_path.stem}.partial.m4a"),
            remove_temp=True, logger=None)
        partial_path.replace(output_path)
        return None
    except Exception as e:
        partial_path.unlink(missing_ok=True)
        return f"{name}: {e}"
    finally:
        if final_clip is not None:
            final_clip.close()
        for source in sources:
            source.close()


def render_dataset(annotations, repcount_root, video_dir, num_workers):
    video_dir.mkdir(parents=True, exist_ok=True)
    worker = partial(render_video, repcount_root=repcount_root, video_dir=video_dir)
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(worker, annotations), total=len(annotations), desc="Rendering"))
    errors = [r for r in results if r]
    for error in errors:
        print(f"ERROR {error}")
    print(f"{len(annotations) - len(errors)}/{len(annotations)} videos available in {video_dir}")
    return not errors


# ---------------------------------------------------------------- Main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=SPLIT_CONFIG, required=True)
    parser.add_argument("--repcount-root", type=Path, required=True,
                        help="RepCount video folder that contains train/ and test/.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--annotations", type=Path,
                        help="Annotation file to render (default: annotations/<split>.json).")
    parser.add_argument("--plan", action="store_true",
                        help="Sample a new annotation file into the output folder instead of rendering.")
    parser.add_argument("--seed", type=int, help="Random seed for --plan.")
    parser.add_argument("--num-workers", type=int, default=16)
    args = parser.parse_args()

    if args.plan:
        random.seed(args.seed)
        clips = load_clip_metadata(HERE / "repcount" / f"{args.split}.csv", args.repcount_root, args.split)
        if not clips:
            raise SystemExit(f"No clips could be read from {args.repcount_root / args.split}")
        annotations = plan_dataset(clips, SPLIT_CONFIG[args.split])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{args.split}.json"
        with open(path, "w") as f:
            json.dump(annotations, f, indent=2)
        print(f"Wrote {len(annotations)} entries to {path}")
        return

    with open(args.annotations or HERE / "annotations" / f"{args.split}.json") as f:
        annotations = json.load(f)
    if not render_dataset(annotations, args.repcount_root, args.output_dir / "videos" / args.split,
                          args.num_workers):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
