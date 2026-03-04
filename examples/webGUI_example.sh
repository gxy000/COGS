python question_decomp.py \
--dataset VisualWebBench \
--model Qwen/Qwen2.5-VL-72B-Instruct \
--batch_size 100 \
--sample 33 \
--out_folder results_0924 \
--vllm_port 8000

python synData.py \
--data_source /PATH/TO/CHARTQA/MultiUI \
--factor_dir decompose_results/results_0924/VisualWebBench_33/Qwen2.5-VL-72B-Instruct \
--model Qwen/Qwen2.5-VL-72B-Instruct \
--batch_size 100 \
--observation 1 --reasoning 2 \
--datasize 10000 \
--out_folder synQA_results/results_MultiUI_0924_web_obs1res2 \
--vllm_port 8000