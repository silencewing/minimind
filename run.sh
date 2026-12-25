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