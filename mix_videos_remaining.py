"""Render the videos that mix_videos.py could not produce.

    python mix_videos_remaining.py --split train --repcount-root /path/to/RepCount/video

Only videos missing from the output folder are rendered. Each event is encoded
as a separate segment and the segments are joined with ffmpeg without
re-encoding, which can succeed where MoviePy's in-memory concatenation fails.
Because the segments keep their own resolution and audio layout, check that
the resulting videos play correctly.
"""
import argparse
import concurrent.futures
import json
import subprocess
import tempfile
from functools import partial
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe
from moviepy.editor import ImageClip, VideoFileClip
from tqdm import tqdm

HERE = Path(__file__).resolve().parent


def write_segment(clip, path):
    clip.write_videofile(str(path), codec="libx264", audio_codec="aac", logger=None,
                         temp_audiofile=str(path.with_suffix(".m4a")), remove_temp=True)


def render_video(video, repcount_root, video_dir):
    """Render one annotation entry. Returns an error message, or None on success."""
    name = video["video_filename"]
    output_path = video_dir / name
    partial_path = video_dir / f"{output_path.stem}.partial.mp4"

    sources = []
    try:
        with tempfile.TemporaryDirectory(dir=video_dir) as temp_dir:
            segment_dir = Path(temp_dir)
            segments = []
            for i, event in enumerate(video["events"]):
                segment_path = segment_dir / f"segment_{i:03d}.mp4"
                if event["label"] == "pause":
                    if not sources:
                        continue
                    previous = sources[-1]
                    frame = previous.get_frame(previous.duration - 0.1)
                    clip = ImageClip(frame).set_duration(event["end_time"] - event["start_time"])
                    clip.fps = previous.fps
                else:
                    clip = VideoFileClip(str(repcount_root / event["source_path"]))
                    sources.append(clip)
                write_segment(clip, segment_path)
                segments.append(segment_path)

            # ffmpeg reads the names in the list relative to the list's folder.
            list_path = segment_dir / "concat_list.txt"
            list_path.write_text("".join(f"file '{s.name}'\n" for s in segments))
            subprocess.run(
                [get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0", "-i", str(list_path),
                 "-c", "copy", str(partial_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        partial_path.replace(output_path)
        return None
    except subprocess.CalledProcessError as e:
        partial_path.unlink(missing_ok=True)
        return f"{name}: ffmpeg failed: {e.stderr.decode()}"
    except Exception as e:
        partial_path.unlink(missing_ok=True)
        return f"{name}: {e}"
    finally:
        for source in sources:
            source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--repcount-root", type=Path, required=True,
                        help="RepCount video folder that contains train/ and test/.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--annotations", type=Path,
                        help="Annotation file to render (default: annotations/<split>.json).")
    parser.add_argument("--num-workers", type=int, help="Default: all CPU cores.")
    args = parser.parse_args()

    with open(args.annotations or HERE / "annotations" / f"{args.split}.json") as f:
        annotations = json.load(f)

    video_dir = (args.output_dir / "videos" / args.split).resolve()
    video_dir.mkdir(parents=True, exist_ok=True)
    missing = [v for v in annotations if not (video_dir / v["video_filename"]).exists()]
    print(f"{len(annotations) - len(missing)} videos exist, {len(missing)} missing")

    worker = partial(render_video, repcount_root=args.repcount_root.resolve(), video_dir=video_dir)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        results = list(tqdm(executor.map(worker, missing), total=len(missing), desc="Rendering missing"))
    errors = [r for r in results if r]
    for error in errors:
        print(f"ERROR {error}")
    print(f"Generated {len(missing) - len(errors)}/{len(missing)} missing videos")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
