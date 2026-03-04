# Adapted from verl data_preprocess example
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Preprocess the COGS dataset to parquet format
"""

import argparse
import os
import jsonlines
import json
import re
from collections import defaultdict
from datasets import Dataset, DatasetDict, Features, Sequence, Value
from utils import decode_image, load_by_batch, load_json_file


# add a row to each data item that represents a unique id
def make_map_fn(split, rm_type="_max"):
    def process_fn(example, idx):

        problem = example.pop('Question')
        prompt = problem
        answer = example.pop("Cleaned_answer")
        images = example.pop("image")
        images = [decode_image(images)]

        data = {
            "data_source": f'chartDec{rm_type}',
            "prompt": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "images": images,
            "ability": "vqa",
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {
                "split": split,
                "index": idx,
                "answer": answer,
                "question": problem,
            },
        }
        return data

    return process_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/verl/")
    parser.add_argument("--CoT", action='store_true', help="Whether to use CoT data")
    parser.add_argument("--mixedCoT", action='store_true', help="CoT mixed with non-CoT data")
    parser.add_argument("--CoTlong", action='store_true', help="CoT mixed with non-CoT data")
    parser.add_argument("--allBinary", action='store_true', help="CoT mixed with non-CoT data")
    parser.add_argument("--dataset_name", nargs="+", default=[], )
    parser.add_argument("--dataset_dirs", nargs="+", default=[], help="Directory of the datasets")
    parser.add_argument("--dataset_size", type=int, default=0)
    parser.add_argument("--data_offset", type=int, default=0)
    parser.add_argument("--val_size", type=int, default=0)
    parser.add_argument("--testset_size", type=int, default=3000)
    parser.add_argument("--instruction", type=str, default="chart")
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--filter_jsonl", type=str, default=None)
    parser.add_argument("--remove_duplicate", action='store_true')
    parser.add_argument("--sort_by_type", action='store_true')
    parser.add_argument("--num_files", nargs="+", type=int)
    parser.add_argument("--reference_dataset", nargs="+", type=str)
    parser.add_argument("--out_dataname", type=str)
    parser.add_argument("--v1", action='store_true', help="Use v1 dataset format")
    parser.add_argument("--sum", action='store_true', help="Use sum for RM")
    parser.add_argument("--BR", action='store_true', help="Use BR for RM")
    parser.add_argument("--llm", action='store_true', help="Use llm judge for RM")
    parser.add_argument("--f1", action='store_true')
    parser.add_argument("--fullf1", action='store_true')

    args = parser.parse_args()
    assert not (args.CoT and args.mixedCoT), "Cannot use both --CoT and --mixedCoT at the same time."
    assert not (args.CoT and args.sort_by_type), "CoT has only complex questions, no need to sort by type."
    assert not (args.sum and args.BR), "Cannot use both --sum and --BR at the same time."

    rm_type = "_max"
    rm_type = "_sum" if args.sum else rm_type
    rm_type = "_BR" if args.BR else rm_type
    if args.llm:
        rm_type = rm_type + "_llm"
    elif args.fullf1:
        rm_type = rm_type + "_fullanswer_f1"
    elif args.f1:
        rm_type = rm_type + "_f1"

    raw_data = []
    raw_data_cot = []
    dataset_name_string = "_".join(args.dataset_name)
    ref = defaultdict(list)
    ref_cnt = 0
    if args.reference_dataset is not None:
        for ref_path in args.reference_dataset:
            with open(ref_path, "r") as f:
                content = json.loads(f.read())
                for item in content:
                    ref[item["images"][0]].append(item["conversations"][0]["value"].split("\\n")[-1])
                    ref_cnt += 1
        print(f'Loaded {ref_cnt} images from reference datasets.')
        print(f'Sample image paths from reference dataset: {list(ref.values())[:5]}')

    post_prompt = ""

    for numfiles, dataset_name, dataset_dir in zip(args.num_files, args.dataset_name, args.dataset_dirs):
        cot_set = []
        raw_set = []

        cot_dir = f'{dataset_dir}_CoT_QA'
        syn_dir = f'{dataset_dir}_QA'

        try:
            cotdata = load_by_batch(load_json_file, cot_dir, filename_pattern=r"output_(\d+)_(\d+)\.json",
                                    num_files=numfiles)
        except:
            print(f'No CoT data found in {cot_dir}.')
            cotdata = []
        synData = load_by_batch(load_json_file, syn_dir, filename_pattern=r"output_(\d+)_(\d+)\.json",
                                num_files=numfiles)
        for each in synData:
            if each["Question_group"] in ["observation", "reasoning"] or "final" in dataset_dir:
                each["Question_group"] = "factor"
                raw_set.append(each)
        for each in cotdata:
            cot_set.append(each)

        raw_data_cot.extend(cot_set)

        if args.CoTlong:
            syn_dir = f'{dataset_dir}_QA'
            syn_set = load_by_batch(load_json_file, syn_dir, filename_pattern=r"output_(\d+)_(\d+)\.json",
                                    num_files=numfiles)
            for each in syn_set:
                if each["Question_group"] == "long_complex":
                    raw_data.append(each)
            args.split = ["long_complex", "complex"]
        elif not args.CoT:
            raw_data.extend(raw_set)
            args.split = ["factor"]

        print(f'Loaded {len(cot_set)} CoT and {len(raw_set)} raw samples from {dataset_name}.')

    data = []
    if args.instruction == "chart":
        instruction_following = (
            "You are given a question that you need to answer based on the provided image.\n"
            "You need to think step-by-step, but your final answer should be a single word, number, or phrase. "
            "If the question is unanswerable based on the information in the provided image, your answer should be unanswerable. "
            "Remember to think step-by-step and format the final answer in a separate sentence like: The final answer is X\n"
            r"<image>\n"
        )
    elif args.instruction == "web":
        instruction_following = (
            f"You will be given an image and a question that you need to answer based on the provided image.\n"
            f"You need to think step-by-step and format the final answer in a separate sentence like \"The answer is X\". The final answer should be in the fewest words possible.\n"
            "Image: \n<image>\n"
            "Question: "
        )
    else:
        instruction_following = (
            r"<image>\n"
        )

    idx = 0

    pre_img_path = ""
    pre_QA_id = ""
    pre_Q = ""
    for CoT_flag, d_set in zip([False, True], [raw_data, raw_data_cot]):
        if args.filter_jsonl is not None:
            # load jsonl file
            filtered_data = []
            with jsonlines.open(args.filter_jsonl) as reader:
                data_filter = [obj for obj in reader]
            for each, filter in zip(d_set, data_filter):
                if filter["relaxed_overall"] == 1:
                    continue
                filtered_data.append(each)
        else:
            filtered_data = d_set
        for each in filtered_data:
            if each["QA_id"] != pre_QA_id or each["image"] != pre_img_path or each["Question"] != pre_Q:
                gt_answer = ""
                gt_answer += f'<question>{each["Question"]}</question>\n'

                # CoT
                if not (args.allBinary or args.CoTlong):
                    if args.v1:
                        for subq in each.get("Subquestions", []):
                            gt_answer += f'<subquestion>{subq["Question"]} {subq["Cleaned_answer"]}</subquestion>\n'
                    elif "CoT" in each:
                        matches = re.findall(r"\n\d+\.\s*([^\n]+)", each["CoT"])
                        for subq in matches:
                            gt_answer += f'<subquestion>{subq}</subquestion>\n'

                gt_answer += f'<final answer>{each["Cleaned_answer"]}</final answer>'
                if CoT_flag:
                    data.append({"Question": instruction_following + each["Question"] + post_prompt,
                                 "Cleaned_answer": gt_answer,
                                 "image": each["image"],
                                 "Question_group": each["Question_group"]})
                    idx += 1
                elif each["Question_group"] in args.split:
                    data.append({"Question": instruction_following + each["Question"] + post_prompt,
                                 "Cleaned_answer": gt_answer,
                                 "image": each["image"],
                                 "Question_group": each["Question_group"]})
                    idx += 1
                if args.remove_duplicate:
                    pre_img_path = each["image"]
                    pre_QA_id = each["QA_id"]
                    pre_Q = each["Question"]

    # shuffle the data
    import random

    random.shuffle(data)
    data = data[:args.dataset_size]

    features = Features({
        "Question": Value("string"),
        "Cleaned_answer": Value("string"),
        "image": Value("string"),
        "Question_group": Value("string"),
    })
    print(f'Total {len(data)} samples after filtering by split {args.split}.')

    train_idx = len(data) - args.val_size - args.testset_size
    assert train_idx >= 0, "Not enough data for the specified val_size and testset_size."

    out_data = {}
    if args.testset_size == 0:
        dataset_dict = DatasetDict({
            "train": Dataset.from_list(data, features=features)
        })
    elif args.val_size > 0:
        test_idx = train_idx + args.val_size
        dataset_dict = DatasetDict({
            "train": Dataset.from_list(data[:train_idx], features=features),
            "validation": Dataset.from_list(data[train_idx:test_idx], features=features),
            "test": Dataset.from_list(data[test_idx:], features=features)
        })
    else:
        dataset_dict = DatasetDict({
            "train": Dataset.from_list(data[:train_idx], features=features),
            "test": Dataset.from_list(data[train_idx:], features=features)
        })

    local_dir = os.path.join(args.local_dir,
                             f'{args.out_dataname}_{len(data)}')
    if args.testset_size > 0:
        local_dir += f"_test{args.testset_size}"
    if args.val_size > 0:
        local_dir += f"_val{args.val_size}"
    if args.data_offset > 0:
        local_dir += f"_dataoffset_{args.data_offset}"
    local_dir += f"_i{args.instruction}"
    local_dir += f"_filter" if args.filter_jsonl is not None else ""
    local_dir += "_CoT" if args.CoT else ""
    local_dir += "_mixedCoT" if args.mixedCoT else ""
    local_dir += "_allBinary" if args.allBinary else ""
    local_dir += "_sorted" if args.sort_by_type else ""
    local_dir += rm_type
    print(f"Saving data to {local_dir}")

    train_dataset = dataset_dict["train"]
    train_dataset = train_dataset.map(function=make_map_fn("train", rm_type), with_indices=True, num_proc=8)
    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))

    if "validation" in dataset_dict:
        val_dataset = dataset_dict["validation"]
        val_dataset = val_dataset.map(function=make_map_fn("validation", rm_type), with_indices=True, num_proc=8)
        val_dataset.to_parquet(os.path.join(local_dir, "validation.parquet"))

    if args.testset_size > 0:
        test_dataset = dataset_dict["test"]
        test_dataset = test_dataset.map(function=make_map_fn("test", rm_type), with_indices=True, num_proc=8)
        test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))


