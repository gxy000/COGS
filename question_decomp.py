import os
import re
import json
import random
import jsonlines
import argparse

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from utils import fetch_dataset_keys, decode_image
from utils import prepare_dataset, load_by_batch, cleanup_schema, check_observation
from run_inf import vllm_inference
from prompts import DECOMPOSE_INCONTEXT_EXAMPLE

class decompose_experiment(vllm_inference):
    def __init__(self, dataset, dataset_name, example_key, model, json_dir, batch_size, n_gpus, resume, port='8000'):
        super().__init__(model, port, n_gpus)
        self.dataset = dataset
        self.dataset_name = dataset_name
        self.dataset_keys = fetch_dataset_keys(dataset_name)
        self.example_key = example_key
        self.json_dir = json_dir
        self.num_data = len(dataset)
        self.batch_size = self.num_data if batch_size < 1 else batch_size
        self.resume = resume

    def process_batch(self, dataset, json_path):
        input_list = []
        results = []
        results_w_image = []

        for example in dataset:
            query = example[self.dataset_keys["Q"]]
            image = decode_image(example[self.dataset_keys["I"]])
            if isinstance(query, list):
                query = query[0]
            query = query.replace("Question: ", "").replace("Answer:", "").replace("user: ", "").replace("assistant: ", "")
            pre_prompt = ""

            # Special handling for ChartQAPro question types, adapted from the official prompt
            if "ChartQAPro" in self.dataset_name:
                question_type = example[self.dataset_keys["type"]]
                if question_type == "Fact Checking":
                    pre_prompt = "Is the following statement True or False?"
                if question_type == "Multi Choice":
                    pre_prompt = "Which is the correct answer to the following question:"

            text_prompt = (f"We can decompose each question into subquestions from one of the general types.\n"
                           f"Here are some examples:\n" + DECOMPOSE_INCONTEXT_EXAMPLE[self.example_key] + '\n' +
                           f"Please do the same for the following questions in the same format without explanation.\n"
                           f"Check the information in the attached image carefully, "
                           f"if the question can be easily answer with simple identification step, avoid abusing of decomposition.\n"
                           f"Remeber to strictly follow the format of the example, and don't provide the answer.\n"
                           f"Question: {pre_prompt + query.replace('(', '-').replace(')', '-')}\n")

            inputs = self.prepare_input(text_prompt, image)
            input_list.append(inputs)

        # Step 2: Generate outputs
        print(f"Generating outputs for {len(input_list)} samples...")
        outputs = self.generate(input_list)

        # Step 3: Collect results
        for i, output in enumerate(outputs):
            each = {
                "query": dataset[i][self.dataset_keys["Q"]],
                "Decomposition": output,
                "Question Type": dataset[i].get(self.dataset_keys.get("type", ""), ""),
            }
            results.append(each.copy())
            each["image"] = dataset[i][self.dataset_keys["I"]]
            results_w_image.append(each)

        # Save results to JSON file
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    def run(self):
        print(f"Resuming from {self.resume}...")
        print("Total number of data to be processed:", self.num_data)
        for i in range(0, self.num_data, self.batch_size):
            end = min(i + self.batch_size, self.num_data)
            if end < self.resume:
                continue
            batch = [self.dataset[j] for j in range(i, end)]
            # filter out the data that has the question type of "conversational"
            batch = [data for data in batch if data.get(self.dataset_keys.get("type", ""), "") != "Conversational"]
            json_path = f"{self.json_dir}/output_{i:04}_{end:04}.json"
            print(f"Processing batch {i // self.batch_size + 1} with {len(batch)} samples.")
            self.process_batch(batch, json_path)

class stats(vllm_inference):
    def __init__(self, json_dir, cleaned=False, sub=0, model="Qwen/Qwen2.5-VL-72B-Instruct", port='8000'):
        super().__init__(model=model, port=port)
        self.json_dir = json_dir
        self.cleaned = cleaned
        if self.cleaned:
            subq_by_q_in_path = self.json_dir.replace("clean", f"subquestions_by_questions.json")
            subq_by_q_bak_path = self.json_dir.replace("clean", f"subquestions_by_questions_bak.json")
            self.raw_outputs = json.load(open(subq_by_q_in_path, "r"))
            if sub > 0:
                # read in list for json
                sub_list_path = f'train_{sub}.json'
                with open(sub_list_path, 'r') as f:
                    sub_list = json.load(f)
                raw_outputs_sub = []
                for i, each in enumerate(self.raw_outputs):
                    if i in sub_list:
                        each["query_id"] = i
                        raw_outputs_sub.append(each)
                self.raw_outputs = raw_outputs_sub
            print(f"get {len(self.raw_outputs)} samples from {subq_by_q_in_path}")
            assert "cleaned_decomposition" in self.raw_outputs[0]
            # write the original json to a backup file
            with open(subq_by_q_bak_path, "w") as f:
                json.dump(self.raw_outputs, f, indent=2)
            print(f"backup saved in {subq_by_q_bak_path}")
        self.raw_outputs = load_by_batch(self.load_decomposed_questions, self.json_dir,
                                             filename_pattern=r"output_(\d+)_(\d+)\.json")
        self.dataset_name = json_dir.split("/")[-3]

    def load_decomposed_questions(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
        return predictions

    def run(self, resume=None):
        """
        {
                "query": dataset[i][self.dataset_keys["Q"]],
                "Decomposition": output,
                "Question Type": dataset[i].get(self.dataset_keys.get("type", ""), ""),
            }
        """
        subquestions_pool = defaultdict(list)
        subquestions_type_stats = defaultdict(int)
        reasoning_factors_pool_by_level = defaultdict(list)

        print(f"processing {len(self.raw_outputs)} samples...")
        if self.cleaned:
            cleaned_outputs = [raw_output["cleaned_decomposition"] for raw_output in self.raw_outputs]
        else:
            # format cleanup
            cleaned_outputs = []
            temp_log_file = os.path.join(self.json_dir, "temp_output.json")
            if resume is None:
                with open(temp_log_file, 'w', encoding='utf-8') as f:
                    json.dump(cleaned_outputs, f, indent=2)
                resume = temp_log_file
            else:
                resume = os.path.join(self.json_dir, resume)
            with open(resume, 'r', encoding='utf-8') as f:
                cleaned_outputs = json.load(f)
                start = len(cleaned_outputs)
            print(f"Cleaning decompositions from {start} to {len(self.raw_outputs)}")
            for each in tqdm(self.raw_outputs[start:], desc="Cleaning decompositions"):
                with open(resume, 'r', encoding='utf-8') as f:
                    cleaned_outputs = json.load(f)
                prompt = (f"Given a query and its decomposition, "
                          f"check if it's in the given format:"
                          f"(Question: query) = (subquestion1) + (subquestion2) + ... + (subquestionN)\n"
                          f"If yes, return the original decomposition.\n"
                          f"If not, convert it into the given format "
                          f"(note the exact punctuation and structure), "
                          f"where each subquestion is extracted from the decomposition lines in order, "
                          f"preserving the capitalized keyword and the description.\n"
                          f"For example:\n"
                          f"Given query and decomposition,\n"
                          f"query: Take sum of two smallest segment, multiply it by 3, whats the new value?\n"
                          f"decomposition: - **Identify**: Two smallest segments  - **Sum**: Sum of the two smallest segments  "
                          f"- **Multiply**: Multiply the sum by 3\n"
                          f"Output:\n"
                          f"(Question: Take sum of two smallest segment, multiply it by 3, "
                          f"is the result equal to third largest segment?) = "
                          f"(Identify: Two smallest segments) + (Sum: Sum of the two smallest segments) + "
                          f"(Multiply: Multiply the sum by 3)\n"
                          f"Please convert the format for the following query and decomposition, "
                          f"remember to provide the final answer only, without any explanation.\n"
                          f"query: {each['query']}\n"
                          f"decomposition: {each['Decomposition']}")

                inputs = self.prepare_input(prompt)
                response = self.generate([inputs], apply_tqdm=False)[0]
                cleaned_outputs.append(response)
                with open(temp_log_file, 'w', encoding='utf-8') as f:
                    json.dump(cleaned_outputs, f, indent=2)

            assert len(self.raw_outputs) == len(cleaned_outputs)

        structure_pool = defaultdict(list)
        for out_id, (each, cleaned_decomposition) in tqdm(enumerate(zip(self.raw_outputs, cleaned_outputs)),):
            reasoning_level = 0
            decomposition = cleaned_decomposition.replace('：', ':').replace('（', '(').replace('）', ')')
            matches = [ tuple(map(str.strip, m.split(':', 1)))
                        for m in re.findall(r'\((.*?)\)', decomposition) if ':' in m ]
            if len(matches) == 0:
                matches = re.findall(r'\*\*(.*?):\s*(.*?)\*\*', decomposition)
            if len(matches) == 0:
                matches = re.findall(r'\*\*(.*?):\*\*\s*(.*)', decomposition)
            if len(matches) == 0:
                matches = re.findall(r'\.\s*(.*?):\s*(.*?)\s*(?:\n|$)', decomposition)

            # Split each by the first colon
            subquestions_local = defaultdict(list)
            if len(matches) == 0:
                # find how many ':' in decomposition
                num_colons = decomposition.count(':')
                if num_colons == 1:
                    factor, content = decomposition.split(':', 1)
                    factor, content = cleanup_schema(factor, content)
                    print(f'find only 1 colon, factor: {factor}, content: {content}')
                    if factor == '':
                        print(f"Warning: Empty fact category found in decomposition: {decomposition}")
                    if not ("question" in factor.lower()):
                        if not check_observation(factor):
                            reasoning_level += 1
                            factor = f"{factor}_{reasoning_level}"
                        subquestions_local[factor].append(content)
                        subquestions_pool[factor].append(content)
            else:
                for m, (factor_raw, content_raw) in enumerate(matches):
                    factor, content = cleanup_schema(factor_raw, content_raw)
                    if "question" in factor.lower():
                        continue
                    if factor == '':
                        print(f"Warning: Empty factor found in decomposition: {decomposition}")
                    if not check_observation(factor):
                        reasoning_level += 1
                        if m == len(matches) - 1:
                            if reasoning_level == 1:
                                factor = f"{factor}_simple"
                            else:
                                factor = f"{factor}_tail"
                        else:
                            factor = f"{factor}_{reasoning_level}"
                    subquestions_local[factor].append(content)
                    subquestions_pool[factor].append(content)
            subquestion_type_list = []
            if len(subquestions_local) == 0:
                print(f"Warning: No subquestions found in decomposition: {decomposition}")
            else:
                print(f"Found subquestions: {subquestions_local}")
            for k, v in subquestions_local.items():
                for j in range(len(v)):
                    subquestion_type = f'{k}_{j+1}' if check_observation(k) else k
                    subquestion_type_list.append(subquestion_type)
                    subquestions_type_stats[subquestion_type] += 1
            self.raw_outputs[out_id]["cleaned_decomposition"] = decomposition
            self.raw_outputs[out_id]["subquestions"] = subquestions_local
            self.raw_outputs[out_id]["subquestion_types"] = subquestion_type_list
            self.raw_outputs[out_id]["subquestions_count"] = len(subquestion_type_list)
            num_obs = 0
            reasoning_factors_by_level = []
            for factor in subquestion_type_list:
                if check_observation(factor):
                    num_obs += 1
                else:
                    reasoning_factors_by_level.append(factor)
            self.raw_outputs[out_id]["observation_count"] = num_obs
            self.raw_outputs[out_id]["reasoning_level"] = {res_idx+1: res_factor for res_idx, res_factor in enumerate(reasoning_factors_by_level)}
            for res_idx, res_factor in enumerate(reasoning_factors_by_level):

                if 'simple' in res_factor:
                    reasoning_factors_pool_by_level["simple"].append(res_factor)
                elif 'tail' in res_factor:
                    reasoning_factors_pool_by_level["tail"].append(res_factor)
                else:
                    reasoning_factors_pool_by_level[res_idx+1].append(res_factor)
            self.raw_outputs[out_id]["reasoning_count"] = len(subquestion_type_list) - num_obs
            structure_pool[f'o{num_obs}r{len(subquestion_type_list) - num_obs}'].append(self.raw_outputs[out_id]["query"])

        for each in self.raw_outputs:
            if "subquestions" not in each:
                print(f"Warning: No subquestions found in decomposition: {each}")
                each["subquestions"] = {}
            if "subquestion_types" not in each:
                each["subquestion_types"] = []
        # Save the updated outputs with subquestions
        subq_by_q_out_path = self.json_dir.replace("clean",f"subquestions_by_questions.json")
        subq_out_path = self.json_dir.replace("clean",f"subquestions_pool.json")
        structure_pool_path = self.json_dir.replace("clean",f"structure_pool.json")
        reas_f_out_path = self.json_dir.replace("clean",f"reasoning_factor_pool.json")
        stats_out_path = self.json_dir.replace("clean",f"stats.json")
        subq_factors_path = self.json_dir.replace("clean",f"factors.txt")
        with open(subq_factors_path, 'w', encoding='utf-8') as f:
            for k in subquestions_pool.keys():
                f.write(f"{k}, ")
        with open(subq_by_q_out_path, 'w') as f:
            json.dump(self.raw_outputs, f, indent=2)
        with open(subq_out_path, 'w') as f:
            json.dump(subquestions_pool, f, indent=2)
        with open(structure_pool_path, 'w') as f:
            json.dump(structure_pool, f, indent=2)
        with open(reas_f_out_path, 'w') as f:
            json.dump(reasoning_factors_pool_by_level, f, indent=2)
        subquestion_stats = defaultdict(int)
        observation_stats = defaultdict(int)
        reasoning_stats = defaultdict(int)
        bad_questions = 0
        for each in self.raw_outputs:
            if "subquestions_count" not in each.keys():
                bad_questions += 1
                continue
            subquestion_stats[each["subquestions_count"]] += 1
            observation_stats[each["observation_count"]] += 1
            reasoning_stats[each["reasoning_count"]] += 1
        print(f'Found {bad_questions} bad questions without subquestions among total {len(self.raw_outputs)} questions.')
        final_stats = {"dataset_name": self.dataset_name,
                       "total_questions": len(self.raw_outputs),
                       "subquestions_count": subquestions_type_stats,
                       "subquestions_stats_percentage":
                           {k: v / len(self.raw_outputs) * 100 for k, v in subquestions_type_stats.items()},
                       "factors_per_question_count": subquestion_stats,
                       "observation_per_question_count": observation_stats,
                       "reasoning_per_question_count": reasoning_stats,
                       "factors_stats": {k: v / len(self.raw_outputs) * 100 for k, v in subquestion_stats.items()},
                       "observation_stats": {k: v / len(self.raw_outputs) * 100 for k, v in observation_stats.items()},
                       "reasoning_stats": {k: v / len(self.raw_outputs) * 100 for k, v in reasoning_stats.items()}}
        # print final stats, new line for each item
        print(f"Final stats:")
        for k, v in final_stats["subquestions_stats_percentage"].items():
            print(f"{k}: {v:.2f}%")
        with open(stats_out_path, 'w') as f:
            json.dump(final_stats, f, indent=2)
        print(f"Decomposed questions saved to {subq_by_q_out_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate ChartQAPro predictions.")
    parser.add_argument("--decomposition_dir", type=str, default=None,
                        help="Decomposition results directory, if not provided, run decomposition.")
    parser.add_argument(
        "--hard-file",
        type=str,
        default=None,
        help="Path to the JSON file containing model predictions."
    )
    parser.add_argument("--decompose_easy", action='store_true',)
    parser.add_argument("--stats_easy", action='store_true',)
    parser.add_argument("--stats_hard", action='store_true',)
    parser.add_argument("--dataset", type=str, default="ChartQA")
    parser.add_argument("--model", type=str, default="microsoft/phi-3.5-vision-instruct")
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--out_folder", type=str, default="results")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--cleaned", action='store_true')
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--stats_resume", type=str, default=None)
    parser.add_argument("--vllm_port", default='8000')
    parser.add_argument("--sub", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--sampled_list", type=str, default=None)
    args = parser.parse_args()

    json_dir = f"decompose_results/{args.out_folder}/{args.dataset}_{args.sample}/{args.model.split('/')[-1]}/clean"
    Path(json_dir).mkdir(parents=True, exist_ok=True)

    example_key = "chart"
    if "ChartQAPro" in args.dataset:
        args.dataset = "ChartQAPro"
    elif "mmc" in args.dataset.lower():
        args.dataset = "MMC"
    elif "VisualWebBench" in args.dataset:
        args.dataset = "VisualWebBench"
        example_key = "web"
    else:
        # TODO list
        # prepare_dataset
        # fetch_dataset_keys
        # in_context examples
        raise ValueError(f"Please implement your dataset follow the instruction.")

    test = False
    if args.dataset in ["MMC", "ChartQAPro"]:
        test = True
    dataset = prepare_dataset(args.dataset, test)
    print(f"Filtered dataset contains {len(dataset)} samples.")
    if args.sampled_list is not None:
        with open(args.sampled_list, 'r') as f:
            sampled_list = json.load(f)
    elif args.sample > 0:
        sample_number = int(len(dataset)*args.sample/100)
        sampled_list = random.sample(range(len(dataset)), sample_number)
        sampled_list.sort()
        out_path = json_dir.replace("/clean", "")
    with open(f'{out_path}/sample_{args.sample}.json', 'w') as f:
        json.dump(sampled_list, f)
    dataset = [dataset[i] for i in sampled_list]

    if args.decomposition_dir is None:
        run = decompose_experiment(
            dataset=dataset,
            dataset_name=args.dataset,
            example_key=example_key,
            model=args.model,
            json_dir=json_dir,
            batch_size=args.batch_size,
            n_gpus=args.gpus,
            resume=args.resume,
            port=args.vllm_port
        )
        run.run()
        args.decomposition_dir = json_dir
    # stats
    stats(json_dir=args.decomposition_dir, cleaned=args.cleaned, sub=args.sub, model=args.model, port=args.vllm_port).run(args.stats_resume)

if __name__ == "__main__":
    main()