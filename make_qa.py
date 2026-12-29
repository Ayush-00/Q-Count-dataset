"""Turn a Q-Count annotation file into question-answer pairs (JSONL).

    python make_qa.py --split train --annotations output/train.json --out train.jsonl
    python make_qa.py --split test --annotations output/test.json --out test.jsonl

The released files are in qa/. Training questions are picked from templates at
random, so regenerating them gives different wording.
"""
import argparse
import json
import random

QUESTIONS = [
    "How many repetitive <action> actions happen in the video?",
    "Count the number of repetitive <action> actions in the video.",
    "What is the total number of repetitive <action> actions in the video?",
    "Identify the quantity of repeated <action> actions shown.",
    "State the number of times <action> is performed here.",
    "Report the frequency of <action> repetitions in this clip.",
    "How often does <action> occur throughout the video?",
    "List the total repetitions of <action> visible in this footage.",
]

NUMBER_ONLY_PROMPT = ("Answer the following question based on the video. Respond with only the number "
                      "as the answer.\n<question>\nThe answer is:")

def training_record(index, video):
    question = random.choice(QUESTIONS).replace("<action>", video["positive_class"])
    question = NUMBER_ONLY_PROMPT.replace("<question>", question)
    return {"id": str(index), "video": video["video_filename"],
            "conversations": [{"from": "human", "value": f"<image>\n{question}"},
                              {"from": "gpt", "value": str(video["total_rep_count"])}],
            "duration": video["total_duration_secs"]}


def test_record(index, video):
    return {"question_id": str(index), "video_name": video["video_filename"],
            "question": QUESTIONS[0].replace("<action>", video["positive_class"]),
            "answer": video["total_rep_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    random.seed(args.seed)
    build = training_record if args.split == "train" else test_record
    with open(args.annotations) as f:
        videos = json.load(f)
    with open(args.out, "w") as f:
        for index, video in enumerate(videos):
            f.write(json.dumps(build(index, video)) + "\n")
    print(f"Wrote {len(videos)} records to {args.out}")


if __name__ == "__main__":
    main()
