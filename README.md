# COGS: Composition-Grounded Instruction Synthesis for Visual Reasoning


This is an implementation of **COGS**, as described in the paper [Composition-Grounded Instruction Synthesis for Visual Reasoning].
![COGS](./fig/framework.jpg)

COGS is a data-efficient framework compositionally generates reasoning data to equip MLLM with complex visual reasoning in Chart and WebGUI understanding tasks. The repository includes:

* 🧩 Seed Data Decomposition in `question_decomp.py`.
* 📊 Question Generation via Factor Recomposition in `synData.py`.
* 📚 Data format convertion for SFT and RL training in `convert_data`.



## Getting Started

### Installation

Both seed data decomposition and question generation are based on vllm.
Create a [conda](https://conda.io/) environment and install vllm to use vllm serve:
```
pip install vllm>=0.8.5.post1
```

## Usage

### Inference
Start a vllm server follow the [official instructions](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen2.5-VL.html). 
Our current implementation support Qwen2.5VL, Pixtral, and granite. You can always add your desired model to `run_inf.vllm_inference`.
#### Chart
See [example](./examples/chart_example.sh) for decompose 33% of ChartQAPro data, and corresponding data synthesis and convertion.

#### WebGUI
see [example](./examples/webGUI_example.sh) for decompose 33% of WebGUI data, and corresponding data synthesis. The data convertion works the same as chart.



