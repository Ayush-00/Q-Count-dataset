# Q-Count

Q-Count is a video dataset for class-conditional repetitive action counting. Each video concatenates several [RepCount](https://svip-lab.github.io/dataset/RepCount_dataset.html) clips: clips of one **positive** action, mixed with distractor clips of other actions and short freeze-frame pauses. The task is to count the repetitions of the positive action only.

This folder holds the annotations, question-answer pairs and the script that builds the videos. It contains no video files.

**Model code:** [ETCounts](https://github.com/Ayush-00/ETCounts-model), the inference code for the accompanying paper.

<p align="center">
  <img src="assets/teaser.png" alt="A long video with several actions; only the pushups are counted, giving 6 + 3 + 5 + 2 = 16" width="100%">
</p>
<p align="center"><em>An example of the task: count only the queried action across a long video that mixes several activities.</em></p>

## Statistics

| | train | test |
|---|---|---|
| Mixed videos | 3,062 | 404 |
| Distinct RepCount source clips | 720 | 151 |
| Mean duration (s) | 200.4 | 199.6 |
| Total duration (h) | 170.5 | 22.4 |
| Count range (mean) | 1-30 (12.6) | 1-30 (12.0) |

Train videos use only RepCount train clips, and test videos use only RepCount test clips.

Classes: `battlerope`, `benchpressing`, `frontraise`, `jumpjacks`, `pommelhorse`, `pullups`, `pushups`, `situp`, `squat`.

## Contents

```
Q-Count-data/
├── assets/               # figures for this README
├── annotations/          # train.json, test.json: the definition of each video
├── qa/                   # question-answer pairs (JSONL)
├── repcount/             # train.csv, test.csv: RepCount labels for the source clips
├── mix_videos.py         # builds the videos
├── mix_videos_remaining.py  # renders videos that mix_videos.py missed
├── make_qa.py            # builds question-answer pairs from annotations
└── requirements.txt
```

## Building the videos

1. **Get the original RepCount clips.** Download RepCount (Part A) by following the instructions in the [RepCount dataset page](https://svip-lab.github.io/dataset/RepCount_dataset.html), and unpack it.

2. **Place the clips.** The `train` and `test` clips must sit in two sibling folders with those names, keeping their original file names. RepCount's `valid` clips are not used.

   ```
   Q-Count-data/
   └── RepCount/
       └── video/              <- pass this folder as --repcount-root
           ├── train/
           │   ├── stu1_0.mp4
           │   ├── train951.mp4
           │   └── ...
           └── test/
               ├── stu10_1.mp4
               └── ...
   ```

   The clips can also live anywhere else on disk; point `--repcount-root` at the folder that contains `train/` and `test/`. Keep each clip in its own split: the `train` folder also holds files whose names start with `test`, so do not sort files by name.

3. **Install the dependencies.** MoviePy 1.x is required; 2.x removed `moviepy.editor`.

   ```bash
   pip install -r requirements.txt
   ```

4. **Render both splits** from inside `Q-Count-data/`:

   ```bash
   python mix_videos.py --split train --repcount-root RepCount/video
   python mix_videos.py --split test  --repcount-root RepCount/video
   ```

Videos are written to `output/videos/<split>/`. Use `--output-dir` to change the location and `--num-workers` to set the parallelism (default 16). Existing videos are skipped, so an interrupted run can be restarted. A video with a missing or unreadable source clip is reported as an error and not written.

### Rendering remaining videos

If some videos fail, render only the missing ones with the fallback script:

```bash
python mix_videos_remaining.py --split train --repcount-root RepCount/video
```

It takes the same options as `mix_videos.py`, except `--plan` and `--seed`, and uses all CPU cores by default. It encodes each event separately and joins the segments with ffmpeg without re-encoding. The segments keep their own resolution and audio layout, so check that these videos play correctly.

### Sampling a new mix

`--plan` samples a new annotation file from the labels in `repcount/`:

```bash
python mix_videos.py --split train --repcount-root RepCount/video --plan --seed 0
python mix_videos.py --split train --repcount-root RepCount/video --annotations output/train.json --output-dir output_new
```

This does **not** reproduce the released dataset, which was sampled without a fixed seed. Use the files in `annotations/` to compare with published results.

## How a video is composed

1. A target count is drawn from 1-9 with probability 0.45 (train) or 0.55 (test), and otherwise from 10-30.
2. Positive-class clips are sampled with replacement until the target is reached or no clip fits. Each is followed, with probability 0.7, by a 1-2 s pause.
3. Clips from other classes are added until the video is at least 180 s long, and inserted at random positions.

A pause freezes the last frame of the clip before it. The `others` category of RepCount is excluded, and spelling variants of class names are merged (for example, `squant` to `squat`).

## Annotation format

```json
{
  "video_filename": "battlerope_002.mp4",
  "positive_class": "battlerope",
  "total_rep_count": 21,
  "total_duration_secs": 182.61,
  "events": [
    {"start_time": 0.0,  "end_time": 9.01,  "label": "battlerope", "source_path": "train/stu1_0.mp4", "count": 4},
    {"start_time": 9.01, "end_time": 10.86, "label": "pause",      "source_path": "pause_placeholder"},
    {"start_time": 10.86,"end_time": 46.83, "label": "situp",      "source_path": "train/stu1_62.mp4"}
  ]
}
```

The example shows only the first three events. `count` appears only on positive-class events, and `total_rep_count` is their sum. `source_path` is relative to `--repcount-root`.

## Question-answer pairs

| File | Records | Question | Answer |
|---|---|---|---|
| `qa/train.jsonl` | 3,062 | random template, number-only instruction | `"21"` |
| `qa/test.jsonl` | 404 | fixed template | `21` |

Training records use `id`, `video`, `conversations` and `duration`, with an `<image>` placeholder in the question. Test records use `question_id`, `video_name`, `question` and `answer`. Video names are relative to `output/videos/<split>/`.

To build pairs for a new mix:

```bash
python make_qa.py --split train --annotations output/train.json --out train.jsonl
python make_qa.py --split test --annotations output/test.json --out test.jsonl
```

## Citation

If you use Q-Count, please cite:

```bibtex
@inproceedings{Gupta2027ETCounts,
  title={Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs},
  author={Gupta, Ayush and Li, Yan and Parthasarathy, Srinivas and Thomas, Jim},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027}
}
```

Q-Count is derived from RepCount, so please cite it as well:

> Hu et al., "TransRAC: Encoding Multi-scale Temporal Correlation with Transformers for Repetitive Action Counting", CVPR 2022.
