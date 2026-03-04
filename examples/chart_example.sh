python question_decomp.py \
--dataset ChartQAPro \
--model Qwen/Qwen2.5-VL-72B-Instruct \
--batch_size 100 \
--sample 33 \
--out_folder results_0924 \
--vllm_port 8000

python synData.py \
--data_source /PATH/TO/CHARTQA/ChartQA/ChartQA_Dataset/train \
--factor_dir decompose_results/results_0924/ChartQAPro/Qwen2.5-VL-72B-Instruct \
--model Qwen/Qwen2.5-VL-72B-Instruct \
--batch_size 20 \
--observation 2 --reasoning 1 \
--datasize 16000 \
--out_folder synQA_results/results_ChartQAtrain_0924_obs2res1 \
--vllm_port 8000

python -m convert_data.sft_data_preprocess --data_format qwen \
--dataset_size 0 --val_size 0 --testset_size 100 \
--files_offset 0 \
--num_files 5 \
--dataset_paths synQA_results/results_ChartQAtrain_0924_obs2res1/ChartQAPro_33/Qwen2.5-VL-72B-Instruct/2025092403 \
--out_dataname test1001 --CoT

python -m convert_data.verl_data_preprocess  --v1 \
--dataset_name 1001_test \
--dataset_dirs synQA_results/results_ChartQAtrain_0924_obs2res1/ChartQAPro_33/Qwen2.5-VL-72B-Instruct/2025092403 \
--num_files 30 \
--out_dataname 1001_test \
--dataset_size 20 --testset_size 5 \
--instruction chart --CoT