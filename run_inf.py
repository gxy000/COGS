import os
import re
import json
import torch
import argparse
import tempfile
import requests
import asyncio
import aiohttp
import time

from tqdm import tqdm
from huggingface_hub import hf_hub_download
from datetime import datetime, timedelta

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig, PaliGemmaForConditionalGeneration
from openai import OpenAI
from utils import image_to_base64

class vllm_inference():
    def __init__(self, model="Qwen/Qwen2.5-VL-72B-Instruct", port='8000', n_gpus=2):
        self.model = model
        self.port = port

        if any(k in self.model.lower() for k in ["qwen", "granite"]):
            # Set OpenAI's API key and API base to use vLLM's API server.
            openai_api_key = "EMPTY"
            openai_api_base = f"http://127.0.0.0:{self.port}/v1"

            self.client = OpenAI(
                api_key=openai_api_key,
                base_url=openai_api_base,
            )
        elif self.model == "microsoft/phi-3.5-vision-instruct":
            self.llm = LLM(
                model=self.model,
                trust_remote_code=True,
                tensor_parallel_size=n_gpus,
                dtype="auto",
                device="cuda"  # or omit to auto-detect
            )

            self.sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=1000,
                top_p=1.0,
                stop=[],
                skip_special_tokens=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model, trust_remote_code=True)
        elif "Pixtral-Large-Instruct-2411" in self.model:
            file_path = hf_hub_download(repo_id=self.model, filename="SYSTEM_PROMPT.txt")
            with open(file_path, "r") as file:
                system_prompt = file.read()
            today = datetime.today().strftime("%Y-%m-%d")
            yesterday = (datetime.today() - timedelta(days=1)).strftime("%Y-%m-%d")
            model_name = self.model.split("/")[-1]
            self.SYSTEM_PROMPT = system_prompt.format(name=model_name, today=today, yesterday=yesterday)

    def prepare_input(self, text_prompt, image=None, think=False):
        if "granite" in self.model.lower():
            text_prompt = text_prompt.replace("Image: \n<image>\n", "")
        content = [{"type": "text", "text": text_prompt},]
        if image is not None:
            content.append({"type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_to_base64(image)}"
                            }})
        if self.model == "microsoft/phi-3.5-vision-instruct":
            message = f'<|user|>\n<|image_1|>\n{text_prompt}<|end|>\n<|assistant|>\n'
            prompt = self.tokenizer.apply_chat_template(
                [
                    {"role": "user",
                     "content": message}
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            inputs = {"prompt": prompt,
                       "multi_modal_data": {"image": image}}
            return inputs
        elif "Pixtral" in self.model:
            if 'Pixtral-12B-2409' in self.model:
                messages = [
                    {
                        "role": "user",
                        "content": content,
                    },
                ]
            else:
                messages = [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": content,
                    },
                ]

            data = {"model": self.model, "messages": messages}

            return data
        else:
            messages = [
                {
                    "role": "user",
                    "content": content
                }
            ]
            if think:
                messages.insert(0, {"role": "system", "content": "You are a helpful assistant that helps people generate question and answer pair for tuning a large language model. \n"
                "You need to think step by step and then answer the question followed by user's instruction. Put your thinking process in <think></think> tags, before the answer.\n"})
            return messages

    async def async_generate(self, input_list, max_concurrent=20, apply_tqdm=True):
        sem = asyncio.Semaphore(max_concurrent)

        async def generate_one(input_data):
            async with sem:
                if self.model == "microsoft/phi-3.5-vision-instruct":
                    return await asyncio.to_thread(
                        lambda: self.llm.generate([input_data], sampling_params=self.sampling_params)[0].outputs[
                            0].text)

                elif "Pixtral" in self.model:
                    url = f"http://0.0.0.0:{self.port}/v1/chat/completions"
                    headers = {"Content-Type": "application/json", "Authorization": "Bearer token"}
                    async with aiohttp.ClientSession() as session:
                        # async with session.post(url, headers=headers, json=input_data) as response:
                        async with session.post(url, headers=headers, json={**input_data, "max_tokens": 5000}) as response:
                            response_json = await response.json()
                            return response_json["choices"][0]["message"]["content"]
                else:  # Qwen style
                    try:
                        return await asyncio.to_thread(
                            lambda: self.client.chat.completions.create(
                                model=self.model,
                                messages=input_data,
                                temperature=0.7,
                                top_p=0.9,
                                max_tokens=5000
                            ).choices[0].message.content
                        )
                    except Exception as e:
                        print(f"Error generating response: {e}")
                        return "Error in generation"

        iterator = tqdm(input_list, desc="Generating responses") if apply_tqdm else input_list
        results = await asyncio.gather(*(generate_one(x) for x in iterator))
        return results

    def _sequential_generate(self, input_list, apply_tqdm=True):
        outputs = []
        if self.model == "microsoft/phi-3.5-vision-instruct":
            outputs = self.llm.generate(input_list, sampling_params=self.sampling_params)
            return [output.outputs[0].text for output in outputs]
        elif "Pixtral" in self.model:
            url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
            headers = {"Content-Type": "application/json", "Authorization": "Bearer token"}

            iterator = tqdm(input_list, desc="Generating responses") if apply_tqdm else input_list
            for each in iterator:
                response = requests.post(url, headers=headers, data=json.dumps(each))
                answer = response.json()["choices"][0]["message"]["content"]
                outputs.append(answer)
        else:
            outputs = []
            iterator = tqdm(input_list, desc="Generating responses") if apply_tqdm else input_list
            for each in iterator:
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages = each,
                        temperature=0.7,
                        top_p=0.9,
                        max_tokens=3000
                    ).choices[0].message.content
                except Exception as e:
                    print(f"Error generating response: {e}")
                    response = "Error in generation"
                outputs.append(response)
        return outputs

    def generate(self, input_list, apply_tqdm=True, parallel=True):
        if "chartgemma" in self.model.lower():
            parallel = False
        if parallel:
            return asyncio.run(self.async_generate(input_list, apply_tqdm=apply_tqdm))
        else:
            return self._sequential_generate(input_list, apply_tqdm)