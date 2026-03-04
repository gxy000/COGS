import argparse
import os
import json
import random
from tqdm import tqdm
from utils import load_by_batch, load_json_file, decode_image, fetch_dataset_keys, prepare_dataset

def convert_to_qwen_format(input_data, part, dataset_keys, instruction_following, post_prompt="", img_saving_path=None, CoT=False):
    """
    Convert a list of QA dicts into Qwen VL training format.
    """
    qwen_formatted = []
    q_group = set()

    # for i, item in enumerate(input_data):
    for i, item in enumerate(tqdm(input_data, desc=f"Converting {part or 'all'}")):
        if CoT:
            gpt_answer = item.get('CoT', "")
            # search for the sentence start with "The final answer is" to the end of the sentence
            if "The final answer is" in gpt_answer:
                gpt_answer = gpt_answer.split("The final answer")[0]
            gpt_answer += "The final answer is " + (", ".join(item[dataset_keys['A']]) if isinstance(item[dataset_keys['A']], list) else item[dataset_keys['A']])
        else:
            loc_answer = ", ".join(item[dataset_keys['A']]) if isinstance(item[dataset_keys['A']], list) else item[dataset_keys['A']]
            gpt_answer = "The final answer is " + loc_answer

        image = item[dataset_keys['I']]
        if img_saving_path is not None:
            img = decode_image(image)
            image = f"{img_saving_path}/{part}{i}.png"
            if not os.path.exists(image):
                img.save(image, "PNG")
        q_group.add(item.get("Question_group", ""))
        if item.get("Question_group", "") in [part, ""]:
            qwen_item = {
                "conversations": [
                    {
                        "from": "human",
                        "value": instruction_following + item[dataset_keys['Q']] + post_prompt,
                    },
                    {
                        "from": "gpt",
                        "value": gpt_answer
                    }
                ],
                "images": [image]
            }
            qwen_formatted.append(qwen_item)
    print(f'Find question from group {q_group}')
    print(f'Converted {len(qwen_formatted)} items to Qwen format for part "{part}".')
    random.shuffle(qwen_formatted)
    return qwen_formatted

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/qwen")
    parser.add_argument("--CoT", action='store_true', help="Whether to use Chain of Thought (CoT) format")
    parser.add_argument("--CoTobs", action='store_true', help="Whether to use Chain of Thought (CoT) format for observation questions")
    parser.add_argument("--dataset_dirs", nargs="+", type=str)
    parser.add_argument("--out_dataname", type=str)
    parser.add_argument("--dataset_size", type=int, default=0)
    parser.add_argument("--val_size", type=int, default=0)
    parser.add_argument("--testset_size", type=int, default=2000)
    parser.add_argument("--chartQA_human", action='store_true', help="Whether to use ChartQA human dataset")
    parser.add_argument("--data_format", type=str, default="qwen", help="Whether to use Qwen format for the dataset")
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--test", action='store_true', help="Whether to shuffle the dataset")
    parser.add_argument("--split_test", action='store_true', help="merge data for splitting")
    parser.add_argument("--num_files", nargs="+", type=int)
    parser.add_argument("--files_offset", nargs="+", type=int, default=0)
    # Uncomment the following line if you want to use HDFS directory
    # parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()

    raw_data = []
    cot_data = []
    obs_data = []
    for filenum, files_offset, dataset_path in zip(args.num_files, args.files_offset, args.dataset_dirs):
        read_size = 0 if args.test else args.dataset_size
        parts = ["observation", "reasoning", "complex"]
        if args.CoT or args.CoTobs:
            cot_dir = f'{dataset_path}_CoT_QA'
            cot_data.extend(load_by_batch(load_json_file, cot_dir, filename_pattern=r"output_(\d+)_(\d+)\.json", data_size = args.dataset_size, num_files=filenum, files_offset=files_offset))
        syn_dir = f'{dataset_path}_QA'
        source_dataname = syn_dir.split("/")[-4]
        print(f'source dataname: {source_dataname}')
        raw_set = load_by_batch(load_json_file, syn_dir, filename_pattern=r"output_(\d+)_(\d+)\.json", data_size = args.dataset_size, num_files=filenum, files_offset=files_offset)
        for each in raw_set:
            if each["Question_group"] == "observation":
                obs_data.append(each)
                if args.CoTobs:
                    each["CoT"] = "The answer can be answered by one step. The final answer is " + each["Cleaned_answer"] + "."
                    each["Question_group"] = ""
                    cot_data.append(each)
            if not (args.CoT or args.CoTobs):
                cot_data.append(each)
            raw_data.append(each)
    print(f'!!!!!!!Total raw data size: {len(raw_data)}, Obs data: {len(obs_data)}, CoT data size: {len(cot_data)}!!!!!!!')
    data = []

    train_human = []
    val_human = []
    test_human = []
    local_dir = args.local_dir

    post_prompt= ""
    instruction_following = (
        "You are given a question that you need to answer based on the provided image.\n"
        "You need to think step-by-step, but your final answer should be a single word, number, or phrase. "
        "If the question is unanswerable based on the information in the provided image, your answer should be unanswerable. "
        "Remember to think step-by-step and format the final answer in a separate sentence like: The final answer is X\n"
        r"<image>\n"
    )

    if args.data_format in "qwen":
        prefix = "_CoT.json" if args.CoT else ".json"
        prefix = "_CoTobs.json" if args.CoTobs else prefix
        CoT_flag = args.CoT or args.CoTobs
        for part in parts:
            if part == "complex":
                qwen_data = convert_to_qwen_format(cot_data, part, fetch_dataset_keys("custom"),
                                                    instruction_following, post_prompt, CoT=args.CoT)
            elif not CoT_flag:
                qwen_data = convert_to_qwen_format(raw_data, part, fetch_dataset_keys("custom"), instruction_following, post_prompt, CoT=CoT_flag)
                if part != "observation":
                    qwen_data_ident = convert_to_qwen_format(obs_data, part, fetch_dataset_keys("custom"), instruction_following, post_prompt, CoT=CoT_flag)
                    ident_path = f'{args.local_dir}/{source_dataname}/{args.out_dataname}_{len(qwen_data_ident)}{prefix}'.replace('.json', '_obs.json')
                    os.makedirs(os.path.dirname(ident_path), exist_ok=True)
                    if len(qwen_data_ident) > 0:
                        print(f"Writing {len(qwen_data_ident)} obs questions to {ident_path}")

                        with open(ident_path, "w") as f:
                            json.dump(qwen_data_ident, f, indent=2)
                    else:
                        print(f'No obs questions for part {part}, skipping saving obs data.')
            else:
                continue
            if len(qwen_data) == 0:
                print(f'No questions for part {part}, skipping saving data.')
                continue
            out_path = f'{args.local_dir}/{source_dataname}/{args.out_dataname}_{len(qwen_data)}_{part}{prefix}'
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            print(f"Writing {len(qwen_data)} questions to {out_path}")

            with open(out_path, "w") as f:
                json.dump(qwen_data, f, indent=2)
        exit(0)
        