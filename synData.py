import os
import re
import json
import argparse
import asyncio
import glob
import pandas as pd
from pathlib import Path
import random
from datetime import datetime

from utils import decode_image, parser_pred
from utils import split_factors
from run_inf import vllm_inference
from prompts import CLEANUP_INCONTEXT_EXAMPLE


LOCAL_PATH_TO_CHARTCODER = "TODO"

class SynQA_cleanup(vllm_inference):
    def __init__(self, in_dir, input_files, out_folder, table=False, model="Qwen/Qwen2.5-VL-32B-Instruct", port='8000'):
        super().__init__(model=model, port=port)
        self.in_dir = in_dir
        self.input_files = input_files
        self.out_folder = out_folder
        self.table = table
        if "chart" in in_dir.lower():
            self.data_type = "chart"
        elif "web" in in_dir.lower() or "gui" in in_dir.lower():
            self.data_type = "web"
        else:
            raise ValueError("If you are generate data for other data type, please implement your custom question validation prompts and incontext examples.")

    def extract_valid_entries(self, text):
        entries = {}
        pattern = re.compile(r'["\']?(\d+)["\']?\s*:\s*\{', re.DOTALL)
        splits = pattern.split(text)
        for i in range(1, len(splits) - 1, 2):
            key = splits[i]
            value_block = splits[i + 1]
            # Keep only complete blocks
            entries[key] = value_block.strip().replace("`", "\"").replace("'", "\"")
        return entries

    def balance_brackets(self, s):
        open_braces = s.count('{')
        close_braces = s.count('}')
        open_brackets = s.count('[')
        close_brackets = s.count(']')

        s += '}' * (open_braces - close_braces)
        s += ']' * (open_brackets - close_brackets)
        return s

    def extract_and_fix_json(self, text):
        matches = re.findall(r"```json(.*?)```", text, re.DOTALL)
        if not matches:
            print("❌ No JSON code block found.")
            return None
        json_candidate = matches[-1].strip()
        balanced_json = self.balance_brackets(json_candidate)
        try:
            return json.loads(balanced_json)
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parse failed even after bracket fixing: {e}")
            return text

    def correct_factors(self, subq, code):
        text_prompt = f"""
            Given the following code used to plot a chart:
            {code}
            And a question about the chart:
            {subq["question"]}
            Can you find the answer to the question directly from the code?
            return <Yes> if the question can be answered directly by observation. return <No> if the question requires reasoning.
        """
        if self.table:
            text_prompt = text_prompt.replace('code', 'table')
        inputs = self.prepare_input(text_prompt)
        output = self.generate([inputs], apply_tqdm=False)[0]
        output = output.strip().lower()
        if "yes" in output:
            bad_count = 0
            subq["corrected_type"] = True
        elif "no" in output:
            bad_count = 1
            subq["corrected_type"] = False
        else:
            bad_count = 1
            subq["corrected_type"] = False
            print(f"⚠️ Unclear response from LLM in type correction: {output}. Defaulting to reasoning.")

        return subq, bad_count

    def correct_question(self, subq, code):
        """
        Correct the question for reasoning subquestions.
        """
        subq["original_question"] = subq["question"]
        text_prompt = f"""
            Given the following question asked about a chart plot by the following code:
            {subq["question"]}
            code used to plot the chart:
            {code}
            Can you check if the number in the question is correct according to the chart? If it is, answer with the original question. If it's not, correct the question to make it related to the chart.
            Return the corrected question in this format: <question>your output<question>.
        """
        if self.table:
            text_prompt = text_prompt.replace('code', 'table')
        inputs = self.prepare_input(text_prompt)
        output = self.generate([inputs], apply_tqdm=False)[0]
        output = output.strip()
        subq["question"] = re.search(r'(?:<question>|</question>)(.*?)(?:<question>|</question>)', output).group(1) if re.search(
            r'(?:<question>|</question>)(.*?)(?:<question>|</question>)', output) else output
        subq["question"] = subq["question"].strip()

        return subq

    def remove_answer_in_question(self, subq):
        """
        Remove the answer in the question if it exists.
        """
        subq["original_question"] = subq["question"]
        text_prompt = f"""
            Given the following complex question:
            {subq["question"]}
            Check if the question contains some intermediate answer. If it does, remove the answer from the question.
            Here is an example:
            The percentage for Soft Robotics is 21.6%, and for Human-Robot Interaction, it is 19.9%. Which research focus area has a greater percentage?
            The cleaned question should be:
            Which research focus area has a greater percentage, Soft Robotics or Human-Robot Interaction?
            Return the cleaned question in this format: <question>your output<question>.
        """
        inputs = self.prepare_input(text_prompt)
        output = self.generate([inputs], apply_tqdm=False)[0]
        output = output.strip()
        subq["question"] = re.search(r'(?:<question>|</question>)(.*?)(?:<question>|</question>)', output).group(1) if re.search(
            r'(?:<question>|</question>)(.*?)(?:<question>|</question>)', output) else output
        subq["question"] = subq["question"].strip()

        return subq

    def validate_answer(self, subq, code, chart_path, prev_subqs=None):
        if prev_subqs:
            prev_subqs_parse = [f"- {q['Question']} {q['Cleaned_answer']}\n" for q in prev_subqs]
            psubq_string = f"""As well as the answers of following preliminary questions:
                        Questions: {' '.join(prev_subqs_parse)}"""
        else:
            psubq_string = ""

        if "chart" in self.data_type:
            text_prompt = f"""
                Given the following code used to plot a chart:
                {code}
                And the chart ploted by the code: <image>
                {psubq_string}
                Check if the answer to the following question is correct:
                Question: {subq["question"]}
                Answer: {subq["Cleaned_answer"]}
                If correct, answer: <1>. Otherwise, answer: <0>.
                Think step by step, you need to first refer to the value in the code, and then round it base on image. Check if the answer is correct and expressed by natural language answers. If the answer is related to color, check if it's a natural language description. For example, answer for a red entity, '#f21707' is incorrect, 'red' is correct. If it's a numerical answer, a number written by digits like "123" is correct, but an english words like "one hundred twenty-three" will be incorrect.
                If the answer is a single number, we need to round it. We can tolerate a small difference after decimal point when verify if the answer is correct or not. For example, if the real answer should be 1.11, and the label in the image is approximated to 1.1, this should be correct, and should return <1>. But 10 and 11 indicate an unmatch, should return <0>.
                Be aware of some code for pie chart may contain the actual size of each group while the chart only has the percentage of each group among all groups. If the question is asking about the percentage, and the answer is about size. It should be considered as incorrect.
                Note that some of the question may be unanswerable, or some of the multi-choice question might not providing the correct answer as an option, in this case, the answer should be "unanswerable". If the given answer isn't unanswerable this case, you should return <0>.
                If the answer is asking which one is xxx?, only the answer chosen from the options given in the question should be considered as correct.
                Your answer should be either <1> or <0>, without any other text."""
        elif "web" in self.data_type:
            if code == "":
                prefix = "Given the following GUI: <image>\n"
                midfix = "you need to align the answer to the image."
            else:
                prefix = f"""
                    Given the following code used to render a GUI:
                    {code}
                    And the corresponding GUI: <image>\n"""
                midfix = "you need to first refer to the value in the code, and align it to the image."
            text_prompt = f"""
                        {prefix}
                        {psubq_string}
                        Check if the answer to the following question is correct:
                        Question: {subq["question"]}
                        Answer: {subq["Cleaned_answer"]}
                        If correct, answer: <1>. Otherwise, answer: <0>.
                        Think step by step, {midfix} Check if the answer is correct and expressed by natural language answers. If the answer is related to color, check if it's a natural language description. For example, answer for a red entity, '#f21707' is incorrect, 'red' is correct. If it's a numerical answer, a number written by digits like "123" is correct, but an english words like "one hundred twenty-three" will be incorrect.
                        Your answer should be either <1> or <0>, without any other text."""
        else:
            raise NotImplementedError(f"Data type {self.data_type} not supported yet. Please implement your own validation prompt.")
        if self.table:
            text_prompt = text_prompt.replace('code', 'table')
        image = decode_image(chart_path)
        inputs = self.prepare_input(text_prompt, image)
        output = self.generate([inputs], apply_tqdm=False)[0]
        try:
            m = re.search(r"<\s*([01])\s*>", output)
            match = m.group(1) if m else "0"
        except Exception:
            match = '0'
        if match == '0':
            if "chart" in self.data_type:
                text_prompt = f"""
                            Given the following code used to plot a chart:
                            {code}
                            And the chart ploted by the code: <image>
                            {psubq_string}
                            Answer the following question:
                            {subq["question"]}
                            Think step by step, and ensure to have natural language answers, avoid special characters. If the answer is related to color, convert it to natural language description of color. For example, if the raw answer contains ‘#f21707’, you should replace it by ‘red’. If it's a numerical answer, keep it as a number written by digits, do not write it as english words. For example, don't write "one hundred twenty-three" but "123".
                            If the answer is a single number, please round it and provide the number only without any units.
                            Be aware of some code for pie chart may contain the actual size of each group while the chart only has the percentage of each group among all groups. If the question is asking about the percentage, do the calculation based on the size. Do not answer the size directly.
                            If the answer is asking which one is xxx?, please provide the answer from the options given in the question.
                            Note that some of the question may be unanswerable, or some of the multi-choice question might not providing the correct answer as an option, in this case, the answer should be "unanswerable".
                            Return a concise final answer in the <answer>YOUR ANSWER<\\answer> format."""
            elif "web" in self.data_type:
                text_prompt = f"""
                            {prefix}
                            {psubq_string}
                            Answer the following question:
                            {subq["question"]}
                            Think step by step, {midfix} Check if the answer is correct and expressed by natural language answers. If the answer is related to color, check if it's a natural language description. For example, answer for a red entity, '#f21707' is incorrect, 'red' is correct. If it's a numerical answer, a number written by digits like "123" is correct, but an english words like "one hundred twenty-three" will be incorrect.
                            Return a concise final answer in the <answer>YOUR ANSWER<\\answer> format."""
            else:
                raise NotImplementedError(f"Data type {self.data_type} not supported yet. Please implement your own correction prompt.")
            if self.table:
                text_prompt = text_prompt.replace('code', 'table')
            image = decode_image(chart_path)
            inputs = self.prepare_input(text_prompt, image)
            output = self.generate([inputs], apply_tqdm=False)[0]
            output = output.strip()
            subq["gen_answer"] = f'{subq["Cleaned_answer"]}'
            subq["Cleaned_answer"] = parser_pred(output)
            return subq, False
        else:
            return subq, True

    def clean_answer(self, subq):
        text_prompt = f"""
            Given the following question and answer:
            Question: {subq["question"]}
            Answer: {subq["answer"]}
            Can you extract the final answer of the question from the provided answer?
            If the answer is related to color, convert it to natural language description of color. For example, if the raw answer contains '#f21707', you should replace it by 'red'. Also, convert all the numbers to arabic digital number, for example 'one hundred twenty-three' should be returned as '123', and remove the unit of this number. Keep the rest of the text answer as it is.
            Return the final answer in this format: <answer>your output<answer>."""
        inputs = self.prepare_input(text_prompt)
        output = self.generate([inputs], apply_tqdm=False)[0]
        output = output.strip()
        subq["Cleaned_answer"] = parser_pred(output)
        return subq

    def clean_each(self, data, code, chart_path):
        """
        QA = {"Question": "",
               "Answer": "",
               "Question_type": "",
               "image": path}
        """
        out = []
        error_log = {"image": chart_path,
                     "errors": [], }
        total_bad_count = 0
        QAs = self.extract_valid_entries(data["synQAs"])
        concise_questions_example = data["concise_questions_prompt"]
        
        error_str = ""
        if not os.path.exists(chart_path):
            error_str += f"No valid chart found at {chart_path}.\n"
        if QAs == {}:
            error_str += f"No valid QA entries found in: {data['synQAs']}\n"
        if error_str != "":
            error_log["errors"].append(error_str)
            return [], error_log, total_bad_count
        structure_string = "observation subquestions: "
        observation_q_count, reasoning_q_count = 0, 0
        task_string = ("""
                        Your task is to extract two types of outputs for each entry:
                        1. All observation subquestions (if present) mentioned in the "Question" field, along with their corresponding answers from the "Answer" field, and observation subquestion type.
                        2. The concise question from "Concise question" along with its final answer from "Final Answer", and the types of subquestions it's related. \
                        However, if the question only contains 1 subquestion, or the concise question is the same as the observation question, you can skip the observation_subquestions extraction and only returns concise question and final answer.
                        """)
        for fi, factor in enumerate(data["factors"]):
            if factor["type"] == "observation":
                observation_q_count += factor['count']
                structure_string += f"{factor['count']} {factor['factor']} questions, "
            elif factor["type"] == "reasoning":
                if reasoning_q_count == 0:
                    structure_string += "followed by reasoning subquestions:"
                    structure_string += f"{factor['count']} {factor['factor']} questions, whose answers are based on the previous observation questions; "
                else:
                    structure_string += f"and {factor['count']} {factor['factor']} questions, whose answers are based on the all the previous questions; "
                reasoning_q_count += factor['count']

        structure_string = structure_string.replace("observation questions", f"{observation_q_count} observation subquestions")
        structure_string = structure_string.replace("reasoning questions", f"{reasoning_q_count} reasoning subquestions")

        task_string = ("""
                        Your task is to extract three types of outputs for each entry:
                        1. All observation subquestions (if present) mentioned in the "Question" field, along with their corresponding answers from the "Answer" field, and observation subquestion type.
                        2. All reasoning subquestions (if present) mentioned in the "Question" field, along with their corresponding answers from the "Answer" field, and reasoning subquestion type..
                        3. The concise question from "Concise question" along with its final answer from "Final Answer", and the types of subquestions it's related.
                        """) if reasoning_q_count > 0 else task_string

        for qid, each in enumerate(QAs.values()):
            # call llm to extract code block if not found
            if any(key not in each for key in ["Question", "Answer", "Concise question", "Final Answer"]):
                error_log["errors"].append(f'Missing keys in QA entry: {each}\n')
                continue
            text_prompt = (f"""
                            You are given a string containing JSON-style question-answer entries. Each entry contains the following fields:

                            - "Question": a multi-part question that contains {structure_string}.
                            - "Answer": a step-by-step answer corresponding to the full question. Each step of the answer corresponds to each subquestion in order.
                            - "Concise question": a shorter, more focused version of the question.
                            - "Final Answer": the final answer to the concise question.
                            {task_string}
                            For the above questions and answers, please ensure to have natural language questions and answers, avoid special characters. For example, if the raw answer contains '#f21707', you should replace it by 'red'. Make sure the output is in valid JSON format.
                            Here are some examples of the concise questions:
                            {concise_questions_example}
                            """ +
                           """
                           Your output should be in the following JSON format:
                            ```json
                            {
                              "observation_subquestions": [
                                {
                                  "question": "<subquestion_1>",
                                  "answer": "<answer_for_subquestion_1>",
                                  "type": "<observation_subquestion_type_1>"
                                },
                                ...
                              ],
                              "reasoning_subquestions": [
                                {
                                  "question": "<subquestion_3>",
                                  "answer": "<answer_for_subquestion_3>",
                                  "type": "<reasoning_subquestion_type_3, observation_subquestion_type_1, observation_subquestion_type_2>"
                                },
                                ...
                              ],
                              "concise_question": {
                                "question": "<concise_question>",
                                "answer": "<final_answer>"
                                "type": "<all appeared types>"
                              }
                            }
                            ```
                            Use semantic understanding and cues in the text (e.g., "Step 1", "Step 2", etc.) to identify subquestions and map them to the relevant parts of the answer.
                            If it's a invalid entry (for example, the question is incomplete, or the corresponding answer is missing), return None.
                            Here are some examples of the input and expected output:\n
                            """ + CLEANUP_INCONTEXT_EXAMPLE[self.data_type]) + json.dumps(each, indent=2)
            inputs = self.prepare_input(text_prompt)
            output = self.generate([inputs], apply_tqdm=False)[0]
            out_dict = self.extract_and_fix_json(output)
            if not isinstance(out_dict, dict):
                error_log["errors"].append(f'LLM failed to deliver a valid json: {output}\n')
                continue
            # lower case keys for checking
            out_dict_lower = {k.lower(): v for k, v in out_dict.items()}
            loc_question_pool = {}
            if "observation_subquestions" in out_dict_lower:
                if isinstance(out_dict_lower["observation_subquestions"], dict):
                    out_dict_lower["observation_subquestions"] = [out_dict_lower["observation_subquestions"]]
                if isinstance(out_dict_lower["observation_subquestions"], list):
                    for subq in out_dict_lower["observation_subquestions"]:
                        if "question" not in subq or "answer" not in subq:
                            error_log["errors"].append(f'Missing keys in reasoning subquestion entry: {subq}\n')
                            continue
                        to_be_correct = False
                        if "type" in subq:
                            if isinstance(subq["type"], str):
                                to_be_correct = True
                            elif isinstance(subq["type"], list):
                                if len(subq["type"]) == 1:
                                    to_be_correct = True
                        else:
                            to_be_correct = True
                            subq["type"] = ["unknown"]


                        corrected_subq, bad_count = self.correct_factors(subq, code) if to_be_correct else (subq, 0)
                        if isinstance(corrected_subq, tuple):
                            corrected_subq = corrected_subq[0]
                        cleaned_subq = self.clean_answer(corrected_subq)
                        cleaned_subq, valid = self.validate_answer(cleaned_subq, code, chart_path)
                        if not valid:
                            error_log["errors"].append(f'First unmatch in validation A_chart for {subq}\n')
                            cleaned_subq, valid = self.validate_answer(cleaned_subq, code, chart_path)

                        total_bad_count += bad_count
                        if not valid:
                            total_bad_count += 1
                            error_log["errors"].append(f'A_code disagree. Discard {cleaned_subq}\n')
                            continue
                        try:
                            if cleaned_subq["question"] in loc_question_pool:
                                error_log["errors"].append(f'Duplicate subquestion detected and removed: {cleaned_subq["question"]}\n')
                                continue
                            loc_question_pool[cleaned_subq["question"]] = "1"
                            new_subq = {"Question": cleaned_subq["question"],
                                        "Answer": cleaned_subq["answer"],
                                        "Cleaned_answer": cleaned_subq["Cleaned_answer"],
                                        "Question_type": cleaned_subq["type"],
                                        "Question_group": "observation",
                                        "llm_type": cleaned_subq["type"] if cleaned_subq[
                                            "corrected_type"] else "identified as reasoning by LLM",
                                        "image": chart_path,
                                        "QA_id": qid}
                            out.append(new_subq) # identify the subq and complex q by QA_id and image
                        except Exception as e:
                            error_log["errors"].append(f'Error processing subquestion entry {subq}: {e}\n')
                            continue
            if "reasoning_subquestions" in out_dict_lower:
                if isinstance(out_dict_lower["reasoning_subquestions"], dict):
                    out_dict_lower["reasoning_subquestions"] = [out_dict_lower["reasoning_subquestions"]]
                if isinstance(out_dict_lower["reasoning_subquestions"], list):
                    for subq in out_dict_lower["reasoning_subquestions"]:
                        if isinstance(subq, tuple):
                            subq = subq[0]
                        if isinstance(subq, dict):
                            if "question" not in subq or "answer" not in subq:
                                error_log["errors"].append(f'Missing keys in reasoning subquestion entry: {subq}\n')
                                continue
                            cleaned_subq = self.clean_answer(subq)
                            corrected_subq = self.correct_question(cleaned_subq, code)
                            removeda_subq= self.remove_answer_in_question(corrected_subq)
                            for subq in [removeda_subq, corrected_subq]:
                                cleaned_subq, valid = self.validate_answer(subq, code, chart_path, out)
                                if not valid:
                                    error_log["errors"].append(f'First unmatch in validation A_chart for {subq}\n')
                                    cleaned_subq, valid = self.validate_answer(cleaned_subq, code, chart_path, out)
                                if not valid:
                                    error_log["errors"].append(f'A_code disagree. Discard {cleaned_subq}\n')
                                    continue
                                subq["type"] = ["unknown"] if "corrected_type" not in cleaned_subq else cleaned_subq["type"]
                                try:
                                    if cleaned_subq["question"] in loc_question_pool:
                                        error_log["errors"].append(
                                            f'Duplicate subquestion detected and removed: {cleaned_subq["question"]}\n')
                                        continue
                                    loc_question_pool[cleaned_subq["question"]] = "1"
                                    out.append({"Question": cleaned_subq["question"],
                                                "Answer": cleaned_subq["answer"],
                                                "Cleaned_answer": cleaned_subq["Cleaned_answer"],
                                                "Question_type": cleaned_subq["type"],
                                                "Question_group": "reasoning",
                                                "image": chart_path,
                                                "QA_id": qid})  # identify the subq and complex q by QA_id and image

                                except Exception as e:
                                    error_log["errors"].append(f'Error processing subquestion entry {subq}: {e}\n')
                                    continue
                        else:
                            print(f'subq is not a dict, skipping: {subq}\n\n')
            try:
                cleaned_q = self.clean_answer(out_dict_lower["concise_question"])
                cleaned_q, valid = self.validate_answer(cleaned_q, code, chart_path, out)
                if not valid:
                    error_log["errors"].append(f'Complex Q: First unmatch in validation A_chart for {cleaned_q}\n')
                    cleaned_q, valid = self.validate_answer(cleaned_q, code, chart_path, out)
                if not valid:
                    error_log["errors"].append(f'Complex Q: A_code disagree. Discard {cleaned_q}\n')
                    continue
                question_type = ""
                for f in data["factors"]:
                    question_type = f'{question_type}{f["factor"]}_{f["count"]}, '
                if cleaned_q["question"] in loc_question_pool:
                    error_log["errors"].append(
                        f'Duplicate subquestion detected and removed: {cleaned_q["question"]}\n')
                    continue
                loc_question_pool[cleaned_q["question"]] = "1"
                out.append({"Question": cleaned_q["question"],
                            "Answer": cleaned_q["answer"],
                            "Cleaned_answer": cleaned_q["Cleaned_answer"],
                            "Question_type": cleaned_q["type"],
                            "Question_group": "complex",
                            "image": chart_path,
                            "QA_id": qid})

            except Exception as e:
                error_log["errors"].append(f'Error processing concise_question entry {out_dict_lower}: {e}\n')
                continue
        return out, error_log, total_bad_count

    async def async_clean_each(self, sem, each, idx):
        async with sem:
            return await asyncio.to_thread(self.clean_each, each, each.get('newCode', None),
                                           each.get('chart_path', None))

    async def async_process_batch(self, data, start_idx, max_concurrent=20):
        sem = asyncio.Semaphore(max_concurrent)
        tasks = [
            self.async_clean_each(sem, each, i + start_idx)
            for i, each in enumerate(data)
        ]
        results = await asyncio.gather(*tasks)
        batch_results, error_logs, bad_counts = [], [], 0
        for out, err_log, bad_count in results:
            batch_results.extend(out)
            error_logs.append(err_log)
            bad_counts += bad_count
        return batch_results, error_logs, bad_counts

    def process_batch(self, data, start_idx):
        return asyncio.run(self.async_process_batch(data, start_idx))

    def run(self, resume=0):
        log_folder = f'{self.out_folder}_error_log'
        Path(log_folder).mkdir(parents=True, exist_ok=True)
        Path(self.out_folder).mkdir(parents=True, exist_ok=True)

        for i, filename in enumerate(self.input_files):
            print(f"Processing file {i + 1}/{len(self.input_files)}")
            with open(os.path.join(self.in_dir, filename), 'r') as f:
                data = json.load(f)
            batch_name = Path(filename).stem
            # get the parent directory of out_dir
            out_folder = Path(self.out_folder)
            chart_folder_name = out_folder.name.replace("QA", "chart")
            matches = re.findall(r'\d+', batch_name)
            start_idx = int(matches[0])
            end_idx = int(matches[1])
            if end_idx > resume:
                batch_results, error_logs, total_bad_count = self.process_batch(data, start_idx)
                with open(os.path.join(self.out_folder, f'{batch_name}.json'), 'w') as f:
                    json.dump(batch_results, f, indent=2)
                with open(os.path.join(log_folder, f'{batch_name}.json'), 'w') as f:
                    json.dump(error_logs, f, indent=2)
                with open(os.path.join(log_folder, f'{batch_name}.txt'), 'w') as f:
                    f.write(f"Total bad count: {total_bad_count}\n")

class SynQA_CoT(vllm_inference):
    def __init__(self, in_dir, input_files, out_folder, model="Qwen/Qwen2.5-VL-32B-Instruct", port='8000'):
        super().__init__(model=model, port=port)
        self.in_dir = in_dir
        self.input_files = input_files
        self.out_folder = out_folder

    def generate_CoT_answer(self, complex_q, prev_subqs):
        """2 ways:
        1. given prev_subqs, correct the step-by-step answer
        2. given prev_subqs, generate the step-by-step answer
        3. for each prev_subs, generate statement

        RM:
        for each subquestion in the list, given pred CoT and the question, check if the CoT has this question and answer, and is it correct. + final answer check by initial rm
        """

        subqs_string = '\n'.join([f"{idx+1}.{q['Question']} {q['Cleaned_answer']}" for idx, q in enumerate(prev_subqs)])

        text_prompt = f"""
                    You are given a complex question along with several related subquestions.
                    Each subquestion has its own answer. Your task is to generate a step-by-step chain-of-thought that exactly follows the order of the subquestions and their answers.

                    Requirements:
                    1. Each step in the chain-of-thought must directly correspond to one subquestion in the given order.
                    2. Use only the information provided in the subquestions and the complex question. Do not add any extra facts or assumptions.
                    3. The last step should answer the complex question using the provided subquestion answers.
                    4. The output should contain only the step-by-step chain-of-thought text, without any extra explanation or formatting beyond the steps themselves.

                    Example:
                    Input:
                    Subquestions:  
                    1. What is the percentage for RPA_deployment? 22.2%  
                    2. What is the percentage for RPA_training? 27.8%  
                    Complex Question:  
                    What is the combined percentage of RPA_deployment and RPA_training? 50.0%
                    Output:
                    To answer this question, let's break it down step by step:  
                    1. identify the percentage for RPA_deployment: 22.2%  
                    2. identify the percentage for RPA_training: 27.8%  
                    3. determine the combined percentage of RPA_deployment and RPA_training: 22.2% + 27.8% = 50.0%
                    The final answer is 50.0%.

                    Now, generate the step-by-step chain-of-thought based on the following subquestions and complex question:
                    Subquestions:  
                    {subqs_string}
                    Complex Question:
                    {complex_q["Question"]} {complex_q["Cleaned_answer"]}
                    """

        inputs = self.prepare_input(text_prompt)
        output = self.generate([inputs], apply_tqdm=False)[0]
        output = output.strip()

        complex_q["CoT"] = output # parser_pred(output)
        complex_q["Subquestions"] = prev_subqs
        return complex_q

    async def async_gen_each(self, sem, each, idx):
        async with sem:
            return await asyncio.to_thread(self.generate_CoT_answer, each["subq"], each["prev_subqs"])

    async def async_process_batch(self, data, start_idx, max_concurrent=20):
        sem = asyncio.Semaphore(max_concurrent)
        tasks = [
            self.async_gen_each(sem, each, i + start_idx)
            for i, each in enumerate(data)
        ]
        results = await asyncio.gather(*tasks)
        batch_results = []
        for out in results:
            batch_results.append(out)
        return batch_results

    def process_batch(self, data, start_idx):
        # match the qs
        curr_img, curr_qid = "", ""
        """
        out.append({"Question": cleaned_q["question"],
                            "Answer": cleaned_q["answer"],
                            "Cleaned_answer": cleaned_q["Cleaned_answer"],
                            "Question_type": cleaned_q["type"],
                            "Question_group": "complex",
                            "image": chart_path,
                            "QA_id": qid})
        """
        prev_subqs = []
        CoT_questions = []
        for each in data:
            if each["image"] != curr_img or each["QA_id"] != curr_qid:
                curr_img, curr_qid = each["image"], each["QA_id"]
                if each["Question_group"] != "complex":
                    prev_subqs = [each]
                else:
                    prev_subqs = []
                    continue
            else:
                if each["Question_group"] != "complex":
                    prev_subqs.append(each)
                elif each["QA_id"] == curr_qid and each["image"] == curr_img:
                    complex_q = each
                    CoT_questions.append({"subq": complex_q, "prev_subqs": prev_subqs})
        print(f'Found {len(CoT_questions)} complex questions to process. Processing...')
        return asyncio.run(self.async_process_batch(CoT_questions, start_idx))

    def run(self, resume=0):
        log_folder = f'{self.out_folder}_error_log'
        Path(log_folder).mkdir(parents=True, exist_ok=True)
        Path(self.out_folder).mkdir(parents=True, exist_ok=True)

        for i, filename in enumerate(self.input_files):
            print(f"Processing file {i + 1}/{len(self.input_files)}")
            with open(os.path.join(self.in_dir, filename), 'r') as f:
                data = json.load(f)
            batch_name = Path(filename).stem
            # get the parent directory of out_dir
            matches = re.findall(r'\d+', batch_name)
            start_idx = int(matches[0])
            end_idx = int(matches[1])
            if end_idx > resume:
                batch_results = self.process_batch(data, start_idx)
                print(f'Got {len(batch_results)} complex questions to write.')
                with open(os.path.join(self.out_folder, f'{batch_name}.json'), 'w') as f:
                    json.dump(batch_results, f, indent=2)

class SynQA(vllm_inference):
    def __init__(self, dataset, data_source, factors_dir, model, json_dir, batch_size, n_gpus, resume, datasize, port, factorset=None, observation=1, reasoning=0, k=10):
        super().__init__(model, port, n_gpus)
        self.data_source = data_source
        self.datasize = datasize
        self.k = k
        self.table = 'ChartQA_Dataset' in data_source
        self.dataset = dataset
        self.json_dir = json_dir
        self.num_data = len(dataset)
        self.batch_size = self.num_data if batch_size < 1 else batch_size
        self.resume = resume

        if factorset:
            self.fixed_factorset = factorset["factors"]
            self.observation = factorset["observation"]
            self.reasoning = factorset["reasoning"]
        else:
            self.fixed_factorset = None
            self.observation = observation
            self.reasoning = reasoning

        factor_filename = "subquestions_pool.json"
        reas_factor_filename = "reasoning_factor_pool.json"
        question_pool_filename = "subquestions_by_questions.json"
        reasoning_by_level = json.load(open(os.path.join(factors_dir, reas_factor_filename), 'r'))
        self.factors_pool = json.load(open(os.path.join(factors_dir, factor_filename), 'r'))
        self.question_pool = [each["query"] for each in
                              json.load(open(os.path.join(factors_dir, question_pool_filename)))]
        obs_list, reas_list = split_factors(self.factors_pool.keys())
        if self.reasoning <= 1:
            self.factor_lists = {"observation": obs_list,
                                 "reasoning_1": reas_list}
        else:
            self.factor_lists = {"observation": obs_list}
            for r_idx in range(self.reasoning):
                self.factor_lists[f"reasoning_{r_idx + 1}"] = list(set(reasoning_by_level[f"{r_idx + 1}"]))
                if r_idx == self.reasoning - 1:
                    self.factor_lists[f"reasoning_{r_idx + 1}"] = list(set(reasoning_by_level["tail"]))
            print(f'factor lists: {self.factor_lists}')

    def process_batch_Chart(self, dataset, code_path):
        self.results = []
        results = []

        for i, input in enumerate(dataset):
            if 'ChartQA_Dataset' in self.data_source:
                each = {
                    "chart_id": i,
                    "chart_path": input["image"],
                    "newCode": input["csv"],
                }
                results.append(each.copy())
                continue
            if 'chartcoder' in self.data_source.lower():
                chart_path = f'{LOCAL_PATH_TO_CHARTCODER}/ChartCoder/{input["image"]}'
            else:
                chart_path = input["image"]
            each = {
                "chart_id": i,
                "chart_path": chart_path,
                "newCode": input["conversations"][-1]["value"],
            }
            results.append(each.copy())
        # Save results to JSON file
        Path(code_path).parent.mkdir(parents=True, exist_ok=True)
        with open(code_path, "w") as f:
            json.dump(results, f, indent=2)

    def process_batch_synQA(self, dataset, factorset, raw_json_path):
        QA_input_list = []
        results = []
        structure_strings = []
        factor_example_strings = []
        QA_output_list = []
        filtered_factorset = []

        if not os.path.exists(raw_json_path):
            print(f"No raw data found for {raw_json_path}")

            # Generate QA based on new code
            obs_count = 0
            reas_count = 0
            concise_questions_example_list = []
            for sampled_factors, code_data in zip(factorset, dataset):
                chart_path = code_data["chart_path"]
                if code_data.get("newCode", None) is None:
                    print(f'Cant find code')
                    continue
                elif chart_path is None or not os.path.exists(chart_path):
                    print(f'cant find chart')
                    continue

                structure_string = "Each question must include exactly "
                factor_example_string = []
                res_factors = []
                for i, each in enumerate(sampled_factors):
                    if each["type"] == "observation":
                        obs_count += each["count"]
                    else:
                        reas_count += each["count"]
                    if len(sampled_factors) == 1:
                        structure_string += f'{each["count"]} {each["factor"]} subquestion.\n'
                    else:
                        res_factors.append(each["factor"])
                        if i < len(sampled_factors) - 1:
                            structure_string += f'{each["count"]} {each["factor"]} subquestions, '
                        else:
                            structure_string += f'and {each["count"]} {each["factor"]} subquestions.\n'
                    factor_string = f'{each["factor"]} Examples:\n' + '\n'.join(
                        random.sample(self.factors_pool[each["factor"]],
                                      k=min(self.k, len(self.factors_pool[each["factor"]]))))
                    factor_example_string.append(factor_string)
                if len(sampled_factors) > 1:
                    structure_string += f"Each identification question should ask about one and only one entity/concept, the following {', '.join(res_factors)} subquestions should be the question related and only related to the entities/concept mentioned in the previous subquestions.\n"
                sampled_factors_string = "\n\n".join(factor_example_string)
                structure_strings.append(structure_string)
                factor_example_strings.append(sampled_factors_string)
                filtered_factorset.append(sampled_factors)

                if "ChartQAPro" in raw_json_path:
                    concise_questions_example = """
                    1. Is the following statement True or False? gen x have experienced a steeper population increase than baby boomers did between 1990 and 2015.
                    2. If a multi-college district served 10,000 students, how many students were determined eligible using efc criteria?
                    3. Which is the correct answer to the following question: if a multi-college district served 10,000 students, how many students were determined eligible using efc criteria?\n\na- 5,900\nb- 8,100\nc- 6,000\nd- 5,300
                    4. What is the difference between the percentage of Technology and Finance?
                    A multiple-choice question should in this format "Which is the correct answer to the following question: .... a)... b)..., c)..., d).... It should contains at leats 4 options, and the answer should be one of the options. Some of the choice can be incorrect, but they should not be too similar to the correct answer.
                    A fact checking question should start with "Is the following statement True or False? ...". The answer should be True or False.
                    You can also use the format "If ... what is the answer to the question?" or "If ... what is the difference between ... and ...?", and regular question format like "What is ...?".
                    """
                    question_types = """one multi-choice question, one fact checking question, one hypothetical question starting with "If", and two regular questions like "What is ...?".
                    Be careful that do not introduce extra information which is not in the chart. The question should be answerable by the chart data."""
                elif "web" in raw_json_path.lower():
                    # random sample concise question
                    concise_questions_example = ""
                    for i, each in enumerate(random.sample(self.question_pool, k=5)):
                        concise_questions_example += f"{i + 1}. {each}\n"
                    question_types = """Be careful that do not introduce extra information which is not in the chart. The question should be answerable by the given screenshot."""
                else:
                    concise_questions_example = """
                    1. What is the difference between the percentage of Technology and Finance?
                    2. How many food item is shown in the bar graph?
                    3. Is the sum value of Madagascar more then Fiji?
                    """
                    question_types = """Be careful that do not introduce extra information which is not in the chart. The question should be answerable by the chart data."""

                QA_prompt = (f"""
                                Given the following chart:
        
                                "chart": <image>,
        
                                Your Task is to generate 5 sets of question-answer pairs for instruction tuning. In each set of QA pairs, \
                                you need to first identify {obs_count} entities, and then compose {reas_count} level of reasoning questions related to them. The 2-nd order reasoning questions should be based on the answers of the 1-st order reasoning questions, and so on.
                                Each question must meet ALL these conditions:
                                1. Content Source: Only use data present in the given chart.
                                2. Structure: {structure_string} The specific example of each subquestions type will be provided in following text.
                                3. Content: Each question must be based on the chart data, and can be answered using the natural language. Avoid asking about the size of an object which is not relevant to the data. (e.g. font size of a label).
                                4. Relavance: If there is reasoning subquestion, the reasoning subquestion must be operated on the entities or values identified in the observation subquestion. For example, if the observation subquestion asked about the value of A and B, and if you are asked to generate a calculation subquestion after them, it must be some calculation between A and B.  \
                                If there is multiple level of reasoning question, the later reasoning subquestions should be based on the answers of the previous subquestions. Do not ask irrelevant questions. For example, if the first subquestions is "what's the difference between A and B", an acceptable next level reasoning question should be "what's the difference between A and B compare to C". You should avoid an unacceptable question like "what's the difference between A and B and what's the difference between A and C".
                                5. Conciseness: After writing the detailed question, provide a natural concise version. This concise version should still looks like a question, and can be asked independently without the previous question. For example, if the detailed question asked about a new value if A is changed, the concise question can't be simply refer to new value, without mentioning it's the value depends on A being changed. 
                                    A explicit example: detailed question: "What is A, what is B, what is the new value of A+B if A is changed to 10, what is the difference between new value and C?" A bad concise question is: "What is the difference between new value and C?", because it does not mention A is changed to 10, and it does not mention A+B is the new value. A good concise question is "What is the difference between new value and C?" A correct concise question should be: What is the difference between the new value of A+B and C, if A is changed to 10?"
                                6. Answer: Provide a step-by-step reasoning for how you found the answer.
                                7. Final Answer: Provide just the concise final answer to the concise question, without any explanation or reasoning.
        
                                Reference Examples:
                                {sampled_factors_string}
                                
                                Here are some examples of the concise questions:
                                {concise_questions_example}
                                
                                Expected Output Format for the generated questions:
                                Use the following structure for each pair:
        
                                {{
                                  1: {{
                                    "Question": "<Full question with two identifications and one comparison>",
                                    "Concise question": "<Concise version of the question>",
                                    "Answer": "<Step-by-step reasoning and calculation>",
                                    "Final Answer": "<The final answer to the concise question>"
                                  }},
                                  2: {{
                                    "Question": "...",
                                    "Concise question": "...",
                                    "Answer": "...",
                                    "Final Answer": "..."
                                  }},
                                  ...
                                }}
        
                                Example (not actual data):
                                {{
                                  1: {{
                                    "Question": "What was the percentage for Technology, what was the percentage for Finance, and what is the difference between them?",
                                    "Concise question": "What is the difference between Technology and Finance's percentages?",
                                    "Answer": "Step 1: Technology's percentage is 23.7%. Step 2: Finance's percentage is 26.3%. Step 3: The difference is |23.7% - 26.3%| = 2.6%.",
                                    "Final Answer": "2.6%"
                                  }}
                                }}
        
                                Instructions:
                                1. Follow the example strictly. If the question contains reasoning subquestions, make sure it's relevant to the observation questions.
                                2. Use only the given data in chart.
                                3. Provide exactly 5 unique Q&A pairs. {question_types}
                                4. Validate each answer. The answer must be grounded to the data shown in the chart.
                                5. Each pair must include both detailed step-by-step reasoning and the final result.
        
                                Generate Now:
                                Please proceed with generating your 5 question-answer pairs now.
                                """)
                image = decode_image(code_data["chart_path"])
                QA_inputs = self.prepare_input(QA_prompt, image)
                QA_input_list.append(QA_inputs)
                QA_output_list.append(code_data)
                concise_questions_example_list.append(concise_questions_example)

            print(f"Generating QAs for {len(QA_input_list)} samples...")
            QA_outputs = self.generate(QA_input_list)
            for i, out_QA in enumerate(QA_outputs):
                each = {
                    **QA_output_list[i],
                    "factors": filtered_factorset[i],
                    "structure_string": structure_strings[i],
                    "factor_example_string": factor_example_strings[i],
                    "synQAs": out_QA,
                    "concise_questions_prompt": concise_questions_example_list[i],
                }
                results.append(each.copy())

            # Save results to JSON file
            with open(raw_json_path, "w") as f:
                json.dump(results, f, indent=2)

        # Clean up the QAs
        raw_QA_dir = str(os.path.dirname(raw_json_path))
        raw_QA_file = str(os.path.basename(raw_json_path))
        print(f'Cleaning up QA for {raw_QA_file}')
        cleaned_QA_dir = raw_QA_dir.replace("_raw_QA", "_QA")
        if not os.path.exists(os.path.join(cleaned_QA_dir, raw_QA_file)):
            print(f'Looking for Cleaned QA..\n{cleaned_QA_dir}/{raw_QA_file} does not exist, Cleaning QA...')
            run_QA = SynQA_cleanup(raw_QA_dir, [raw_QA_file], cleaned_QA_dir, table=self.table, model=self.model, port=self.port)
            run_QA.run()
        # CoT generate
        CoT_QA_dir = cleaned_QA_dir.replace("_QA", "_CoT_QA")
        if not os.path.exists(os.path.join(CoT_QA_dir, raw_QA_file)):
            print(f'Looking for CoT data...\n{CoT_QA_dir}/{raw_QA_file} does not exist, generating CoT QA...')
            run_CoT = SynQA_CoT(cleaned_QA_dir, [raw_QA_file], CoT_QA_dir, model=self.model, port=self.port)
            run_CoT.run()

    def run(self):
        print(f"Resuming from {self.resume}...")
        print(f"Total data size: {self.num_data}")
        for i in range(0, self.num_data, self.batch_size):
            end = min(i + self.batch_size, self.num_data)
            if end-1 < self.resume:
                continue
            if i >= self.datasize:
                break
            batch = [self.dataset[j] for j in range(i, end)]
            plot_code_path = f"{self.json_dir}_chart_plot_log/output_{i:04}_{end:04}.json"
            Path(plot_code_path).parent.mkdir(parents=True, exist_ok=True)

            print(f"Fetch Code/table for Chart: Processing batch {i // self.batch_size} with {len(batch)} samples.")
            self.process_batch_Chart(batch, plot_code_path)
            assert os.path.exists(plot_code_path), f'Batch {i} code plot log not found: {plot_code_path}'
            with open(plot_code_path, "r") as f:
                plot_code_data = json.load(f)
            if self.fixed_factorset:
                factorset = [self.fixed_factorset for _ in range(len(plot_code_data))]
            else:
                # Random Sample factors for each batch
                factorset = []
                for j in range(len(plot_code_data)):
                    local_factors = [{"factor": random.choice(self.factor_lists["observation"]), "count": self.observation, "type": "observation"},]

                    for r in range(self.reasoning):
                        local_factors.append(
                            {"factor": random.choice(self.factor_lists[f"reasoning_{r+1}"]), "count": 1,
                             "type": "reasoning"})
                    factorset.append(local_factors)
            raw_QA_path = f"{self.json_dir}_raw_QA/output_{i:04}_{end:04}.json"
            Path(raw_QA_path).parent.mkdir(parents=True, exist_ok=True)
            print(f"Gen QA: Processing batch {i // self.batch_size} with {len(batch)} samples.")
            self.process_batch_synQA(plot_code_data, factorset, raw_QA_path)

def main():
    parser = argparse.ArgumentParser(description="Evaluate ChartQAPro predictions.")
    parser.add_argument("--data_source", type=str, default=None)
    parser.add_argument("--test", action="store_true", default=False)
    parser.add_argument("--factor_dir", type=str, default=None)
    parser.add_argument("--visual_dir", type=str, default=None)
    parser.add_argument("--sampled_factors_path", type=str, default=None)
    parser.add_argument("--datasize", type=int, default=2000, help="Number of samples to generate.")
    parser.add_argument("--observation", type=int, default=1, help="Number of observation subquestions.")
    parser.add_argument("--reasoning", type=int, default=0, help="Number of reasoning subquestions.")
    parser.add_argument("--model", type=str, default="microsoft/phi-3.5-vision-instruct")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--out_folder", type=str, default="synQA_results")
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--resume_folder", type=str, default=None)
    parser.add_argument("--vllm_port", default='8000')

    args = parser.parse_args()

    if args.resume > 0:
        assert args.resume_folder is not None, "If resuming, please provide the resume_folder."
    if args.resume_folder is not None:
        date_str = args.resume_folder
    else:
        date_str = datetime.today().strftime('%Y%m%d%H')
    if args.test:
        args.out_folder += "_test"
    json_dir = f"{args.out_folder}/{args.factor_dir.split('/')[-2]}/{args.model.split('/')[-1]}/{date_str}"

    if 'ChartQA_Dataset' in args.data_source:
        dataset = []
        png_files = glob.glob(os.path.join(f'{args.data_source}/png', '*.png'))
        png_files.sort()
        for png_file in png_files:
            csv_data = pd.read_csv(png_file.replace('.png', '.csv').replace('/png', '/tables'))
            csv_string = csv_data.to_csv(index=False)
            dataset.append({
                "image": png_file,
                "csv": csv_string})
    elif 'multiui' in args.data_source.lower():
        dataset = []
        with open(os.path.join(args.data_source, "stage1_data.json"), 'r') as f:
            json_data1 = json.load(f)
        for each in json_data1:
            if 'webqa' in each['id'].lower():
                dataset.append({
                    "image": os.path.join(args.data_source, each["image"]),
                    "json": ""})
    else:
        dataset = json.load(open(args.data_source, 'r'))
    # sort the dataset by the 'id' field if it exists
    if isinstance(dataset, list) and 'ChartCoder' in args.data_source:
        dataset.sort(key=lambda x: x.get('id', 0))

    if args.sampled_factors_path:
        """
        fixed_factorset: a dict of {"observation": int, 
                                    "reasoning": int, 
                                    "factors": list of dicts}
        """
        fixed_factorset = json.load(open(args.sampled_factors_path, 'r'))
    else:
        fixed_factorset = None

    run = SynQA(
        dataset=dataset,
        data_source=args.data_source,
        factors_dir=args.factor_dir,
        model=args.model,
        json_dir=json_dir,
        batch_size=args.batch_size,
        n_gpus=args.gpus,
        resume=args.resume,
        datasize=args.datasize,
        port=args.vllm_port,
        factorset=fixed_factorset,
        observation=args.observation,  # default observation factor
        reasoning=args.reasoning,  # default reasoning factor
    )
    run.run()

if __name__ == "__main__":
    main()




