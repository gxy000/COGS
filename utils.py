import os
import json
import re
from PIL import Image
from io import BytesIO
import base64
import ast

from datasets import load_dataset
from datasets import load_from_disk

PATH_TO_MMC = ""

def decode_image(img):
    if isinstance(img, bytes):
        img = Image.open(BytesIO(img))
    elif isinstance(img, str):
        if img.startswith("b'") or img.startswith("b\""):
            # Handle byte string representation
            # img = img.encode('utf-8')
            img_bytes = ast.literal_eval(img)
            img = Image.open(BytesIO(img_bytes))
        elif len(img) < 300:
            img = Image.open(img)
        else:
            img_bytes = base64.b64decode(img)
            img = Image.open(BytesIO(img_bytes))
    return img.convert("RGB")

def image_to_base64(img):
    if isinstance(img, Image.Image):
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")
    else:
        raise ValueError("Expected a PIL Image object")

def parser_pred(pred):
    match = re.search(r'(?:<answer>|</answer>)(.*?)(?:<answer>|</answer>)', pred).group(1) if re.search(
        r'(?:<answer>|</answer>)(.*?)(?:<answer>|</answer>)', pred) else pred
    # include <//answer>
    pattern = re.compile(
        r"<\s*\\?/?\s*answer[^>]*>(.*?)<\s*\\?/?\s*answer[^>]*>",
        re.IGNORECASE | re.DOTALL,
    )

    m = pattern.search(match)
    if m:
        match = m.group(1).strip()
    # include <final answer>
    match = re.search(r'(?:<final answer>|</final answer>)(.*?)(?:<final answer>|</final answer>)', match).group(1) if re.search(
        r'(?:<final answer>|</final answer>)(.*?)(?:<final answer>|</final answer>)', match) else match
    match = re.search(r"<(.*?)>", match).group(1) if re.search(r"<(.*?)>", match) else match
    return match.strip().strip('.').strip('\n')

def load_json_file(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def load_by_batch(load_fn, dir, filename_pattern=r"pred_(\d+)_(\d+)\.json", load_data=True, num_files=0, data_size=0, files_offset=0):
    input_list = []
    if os.path.isdir(dir):
        pattern = re.compile(filename_pattern)
        files = [
            f for f in os.listdir(dir)
            if os.path.isfile(os.path.join(dir, f))
        ]

        sorted_all_files = sorted(
            (f for f in files if pattern.match(f)),
            key=lambda f: int(pattern.match(f).group(2))
        )
        if num_files > 0:
            sorted_files = sorted_all_files[files_offset:num_files]
        else:
            sorted_files = sorted_all_files
        print(f'Selected {len(sorted_files)} files among {len(sorted_all_files)} in {dir}')

    else:
        # If it's a single file, treat it as the only prediction file
        sorted_files = [os.path.basename(dir)]
        dir = os.path.dirname(dir)
    if load_data:
        for file_path in sorted_files:
            input_list.extend(load_fn(os.path.join(dir, file_path)))
        print(f'Loaded {len(input_list)} inputs from {len(sorted_files)} files in {dir}')
        if data_size > 0:
            data_size = min(data_size, len(input_list))
            input_list = input_list[:data_size]
            print(f'Limited to {data_size} inputs from {len(sorted_files)} files in {dir}\n'
                  f'Warning: This param only works for loading data, not for getting filenames.')
        return input_list
    else:
        return sorted_files

def fetch_dataset_keys(dataset_name):
    if dataset_name == "ChartQAPro":
        return {"Q": "Question", "type": "Question Type", "I": "image", "A": "Answer", "others": ["Year", "Paragraph"]}
    elif dataset_name in ["ChartQA", "ChartQA_human", "ChartQA_machine"]:
        return {"Q": "query", "I": "image", "A": "label"}
    elif "ChartGemma" in dataset_name:
        return {"Q": "input", "I": "image", "A": "output"}
    elif "VisualWebBench" in dataset_name:
        return {"Q": "question", "I": "image", "A": "answer"}
    elif "CharXiv" in dataset_name:
        return {"Q": "reasoning_q", "I": "image", "A": "reasoning_a"}
    else: # synthetic datasets
        return {"Q": "Question", "type": "Question_type", "I": "image", "A": "Cleaned_answer"}

def prepare_dataset(dataset_name, test):
    #TODO: for all prepare_dataset, remove the third bool
    hf_flag = False

    if dataset_name == "VisualWebBench":
        dataset = load_dataset("visualwebbench/VisualWebBench",
                               name="webqa",
                               split="test")
        return dataset
    elif dataset_name == "lmms_vwb":
        dataset = load_dataset("lmms-lab/VisualWebBench",
                               name="webqa",
                               split="test")
        return dataset
    if dataset_name == "ChartQA":
        hf_data = "HuggingFaceM4/ChartQA"
        hf_flag = True
    elif dataset_name == "ChartQAPro":
        hf_data = "ahmed-masry/ChartQAPro"
        hf_flag = True
    elif dataset_name == "MMC":
        local_data = f"{PATH_TO_MMC}/mmc_benchmark_mqa_text"
    else:
        local_data = f'filtered-dataset/{dataset_name}'

    if hf_flag:
        if test or dataset_name == "ChartQAPro":
            dataset = load_dataset(hf_data, split="test")
        else:
            dataset = load_dataset(hf_data, split="train")
        print(f"Dataset {dataset_name} loaded with {len(dataset)} samples.")
    else:
        if not os.path.exists(local_data):
            raise FileNotFoundError(f"Dataset {local_data} does not exist. Please download it first.")
        dataset = load_from_disk(local_data)
        if test:
            dataset = dataset["test"]
        print(f"Dataset {dataset} loaded with {len(dataset)} samples.")

    return dataset

def cleanup_schema(factor, content):
    factor = re.sub(r'[^A-Za-z0-9 ]+', '', factor.strip()).lower()
    content = re.sub(r'[^A-Za-z0-9 ]+', '', content.strip())

    replacements = {'count': 'count',
                    'calculat': 'calculation',
                    'identif': 'identification',
                    'retriev': 'retrieval',
                    'compar': 'compare',
                    'determin': 'determine',}
    for k, v in replacements.items():
        if k in factor:
            if not any(t in factor for t in ['total', ]):
                factor = v
    return factor, content

def cleanup_factor(factor):
    factor_mapping_dict = {"id": "identification",
                           "operation": "operation",
                           "ratio": "ratio",
                           "deduct": "deduction",
                           "comput": "computation",
                           "judg": "judgment",
                           "select": "selection",
                           "sum": "sum",
                           "order": "ordering",
                           "aggregate": "aggregation",}
    out = factor.split("_")[0].strip()
    for k, v in factor_mapping_dict.items():
        if k in out.lower():
            out = v
            break

    if "_" in factor:
        out_factor = f'{out}_{factor.split("_")[-1]}'
    else:
        out_factor = out

    return out_factor

def check_observation(factor):
    observation_key_list = ["id"]
    if any(t in factor.lower() for t in observation_key_list):
        return True
    return False

def check_NA(factor):
    if any(t in factor for t in ["size",]):
        return True
    return False

def split_factors(factors, split_keys="observation"):
    factors = factors.keys() if isinstance(factors, dict) else factors
    if split_keys == "observation":
        return [k for k in factors if check_observation(k)], [k for k in factors if not check_observation(k)]
    pos_set = set()
    neg_set = set()
    for f in factors:
        if f in split_keys:
            pos_set.add(f)
        else:
            neg_set.add(f)
    return list(pos_set), list(neg_set)

def filter_factors(factors):
    filter_key = ['combination',
                  'concatenat'
                  ]
    factors = set(factors)
    return [f for f in factors if not any(key in f for key in filter_key)]
