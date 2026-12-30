# A: 标准模型（在项目根目录执行）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340

# B: NGLA模型（仅加 --use_ngla，其余参数保持一致）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_ngla

# C: BA模型（仅加 --use_ba，其余参数保持一致；T 无关归约，无序列长度上限）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_ba

# D: 标准模型 + torch.compile（A/B 对照：standard-compile）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_compile 1

# E: BA模型 + torch.compile（A/B 对照：ba-compile）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_ba --use_compile 1

# F: WMB模型（仅加 --use_wmb，其余参数保持一致）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_wmb

# G: QK模型（仅加 --use_qk，其余参数保持一致）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_qk

# H: WMB模型 + torch.compile（A/B 对照：wmb-compile）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_wmb --use_compile 1

# I: QK模型 + torch.compile（A/B 对照：qk-compile）
cd trainer && python train_pretrain_new.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out --save_weight pretrain \
  --epochs 2 --batch_size 32 --learning_rate 5e-4 \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 340 --use_qk --use_compile 1
