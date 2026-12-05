import os
import sys

# 把项目根目录加入 sys.path，确保 model / dataset / trainer 等模块可被导入
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
__package__ = "trainer"

import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

# 导入 model/model_minimind.py 定义的模型（支持 NGLA）
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, model, optimizer, scaler, args, autocast_ctx,
                lm_config, start_step=0, wandb=None):
    """训练一个 epoch。所有依赖通过参数显式传入，避免依赖全局变量。"""
    start_time = time.time()
    model.train()

    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)

        with autocast_ctx:
            # MiniMindForCausalLM 内部计算因果 LM 损失（labels 传入时）
            out = model(input_ids, labels=labels)
            # aux_loss 已乘好系数（MoE 路由损失；NGLA 无 MoE 时为 0），直接相加
            loss = (out.loss + out.aux_loss) / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) '
                   f'loss: {loss.item() * args.accumulation_steps:.4f} '
                   f'time/step: {spend_time / max(step - start_step, 1):.2f}s')

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
                          epoch=epoch, step=step, save_dir=args.save_dir, scaler=scaler)
            Logger(f"Saved checkpoint to {args.save_dir}")

        del input_ids, labels, loss, out


def build_param_groups(model: nn.Module, lr: float,
                       weight_decay: float, embed_lr_mult: float):
    """构建三个 AdamW 参数组：
        1. 共享 embedding：低学习率（权重共享使梯度偏大），不做权重衰减；
        2. 矩阵权重（dim>=2）：正常权重衰减；
        3. RMSNorm 等 1D 参数：不做权重衰减。
    按 data_ptr 去重，避免 tied 的 lm_head 与 embedding 被重复加入。
    """
    embed, decay, nodecay = [], [], []
    seen = set()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.data_ptr() in seen:   # tied weights 去重
            continue
        seen.add(p.data_ptr())
        if n.endswith('embed_tokens.weight'):
            embed.append(p)
        elif n.endswith('weight') and p.dim() >= 2:
            decay.append(p)
        else:
            nodecay.append(p)
    return [
        {'params': embed, 'weight_decay': 0.0, 'lr': lr * embed_lr_mult},
        {'params': decay, 'weight_decay': weight_decay},
        {'params': nodecay, 'weight_decay': 0.0},
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind (NGLA) Pretraining Pipeline")

    # 实验设置
    parser.add_argument("--save_dir", type=str, default="../out", help="保存目录")
    parser.add_argument('--save_weight', default='pretrain_minimind', type=str, help="权重前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="学习率")

    # 设备与精度配置
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"], help="混合精度类型 (默认: bfloat16)")

    # 模型配置参数
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度 (默认:768)")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="层数 (默认:8)")
    parser.add_argument('--num_attention_heads', default=8, type=int, help="注意力头数 (默认:8)")
    parser.add_argument('--num_key_value_heads', default=4, type=int, help="KV 头数 (默认:4)")
    parser.add_argument('--head_dim', default=None, type=int, help="每头维度 (默认: hidden_size/num_attention_heads)")
    parser.add_argument('--intermediate_size', default=None, type=int, help="FFN 中间维度 (默认: auto)")
    parser.add_argument('--vocab_size', default=6400, type=int, help="词表大小 (默认:6400)")

    # NGLA 配置
    parser.add_argument('--use_ngla', action='store_true', help="是否使用 NGLA (替代标准注意力)")
    parser.add_argument('--ngla_state_dim', default=None, type=int, help="NGLA state 维度 (默认: head_dim)")

    # MoE 配置（仅 --use_moe 时生效）
    parser.add_argument('--use_moe', action='store_true', help="是否使用 MoE")
    parser.add_argument('--num_experts', default=4, type=int, help="MoE 专家数")
    parser.add_argument('--num_experts_per_tok', default=1, type=int, help="每 token 激活专家数")
    parser.add_argument('--moe_intermediate_size', default=None, type=int, help="MoE FFN 中间维度 (默认: intermediate_size)")

    # 训练控制参数
    parser.add_argument('--max_seq_len', default=512, type=int, help="最大序列长度")
    parser.add_argument('--seed', default=42, type=int, help="随机种子")
    parser.add_argument("--accumulation_steps", default=1, type=int, help="梯度累积步数")
    parser.add_argument("--weight_decay", default=0.01, type=float, help="权重衰减（仅作用于矩阵权重组）")
    parser.add_argument("--embed_lr_mult", default=0.3, type=float,
                        help="共享 embedding 参数组的学习率倍率（权重共享使其梯度偏大）")
    parser.add_argument('--grad_clip', default=1.0, type=float, help="梯度裁剪阈值")
    parser.add_argument('--log_interval', default=10, type=int, help="日志打印间隔 step")
    parser.add_argument('--save_interval', default=200, type=int, help="权重保存间隔 step")
    parser.add_argument('--num_workers', default=0, type=int, help="DataLoader 工作进程数")
    parser.add_argument('--from_resume', default=0, type=int, help="是否从 checkpoint 恢复 (0/1)")
    parser.add_argument('--use_wandb', action='store_true', help="是否启用 swanlab/wandb 日志")
    parser.add_argument('--use_compile', default=0, type=int, help="是否启用 torch.compile (0/1)")

    # 输入数据配置
    parser.add_argument('--data_path', default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    parser.add_argument('--tokenizer_path', default="../model", help="tokenizer 路径")

    args = parser.parse_args()

    # 路径解析策略：
    #   1. 用户显式传入的相对路径（如 ./dataset/xxx）按 CWD 解析
    #   2. 默认值（如 ../model）按脚本目录解析（保持向后兼容）
    script_dir = os.path.dirname(os.path.abspath(__file__))

    def _resolve(p: str, default: str) -> str:
        if os.path.isabs(p):
            return p
        if p == default:
            # 默认值：相对脚本目录解析
            return os.path.abspath(os.path.join(script_dir, p))
        # 用户传入的路径：先按 CWD 解析，若不存在再回退到脚本目录
        cwd_resolved = os.path.abspath(p)
        if os.path.exists(cwd_resolved) or os.path.exists(os.path.dirname(cwd_resolved)):
            return cwd_resolved
        return os.path.abspath(os.path.join(script_dir, p))

    args.data_path = _resolve(args.data_path, "../dataset/pretrain_t2t_mini.jsonl")
    args.tokenizer_path = _resolve(args.tokenizer_path, "../model")
    args.save_dir = _resolve(args.save_dir, "../out")

    # ========== 1. 初始化环境（分布式 DDP/单机 FP16 可选）==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数（MiniMindConfig 验证）==========
    os.makedirs(args.save_dir, exist_ok=True)

    head_dim = args.head_dim if args.head_dim is not None else args.hidden_size // args.num_attention_heads
    ngla_state_dim = args.ngla_state_dim if args.ngla_state_dim is not None else head_dim

    # 可选字段仅在显式指定时传入，否则让 MiniMindConfig 使用默认值
    config_kwargs = dict(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        head_dim=head_dim,
        vocab_size=args.vocab_size,
        use_ngla=args.use_ngla,
        ngla_state_dim=ngla_state_dim,
        use_moe=args.use_moe,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
    )
    if args.intermediate_size is not None:
        config_kwargs['intermediate_size'] = args.intermediate_size
    if args.moe_intermediate_size is not None:
        config_kwargs['moe_intermediate_size'] = args.moe_intermediate_size

    lm_config = MiniMindConfig(**config_kwargs)

    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight,
                             save_dir=args.save_dir) if args.from_resume == 1 else None

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配置 wandb 日志记录（可选）==========
    wandb = None
    if args.use_wandb and is_main_process():
        try:
            import swanlab as wandb
            wandb_id = ckp_data.get('wandb_id') if ckp_data else None
            resume = 'must' if wandb_id else None
            wandb_run_name = f"MiniMind-NGLA-{args.epochs}-LR-{args.learning_rate}"
            wandb.init(project="MiniMind", name=wandb_run_name, id=wandb_id, resume=resume)
        except ImportError:
            pass

    # ========== 5. 定义模型 ==========
    model = MiniMindForCausalLM(lm_config).to(args.device)

    # ========== 6. 加载 tokenizer + 数据集 ==========
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)

    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)

    # 数据加载策略：DistributedSampler/随机洗牌（单机）
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device_type == "cuda"),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device_type == "cuda" and args.dtype == "bfloat16"))
    param_groups = build_param_groups(
        model, args.learning_rate, args.weight_decay, args.embed_lr_mult,
    )
    optimizer = optim.AdamW(param_groups, lr=args.learning_rate, betas=(0.9, 0.95))

    # ========== 7. 从 ckp 恢复状态（自动续训）==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model_dtype = next(model.parameters()).dtype
        model_state = {k: v.to(model_dtype) for k, v in ckp_data['model'].items()}
        model.load_state_dict(model_state)
        optimizer.load_state_dict(ckp_data['optimizer'])
        if 'scaler' in ckp_data:
            scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 8. 编译优化 + DDP 包装==========
    if args.use_compile == 1:
        model = torch.compile(model, mode="reduce-overhead")

    if dist.is_initialized():
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            find_unused_parameters=True,
        )

    # ========== 9. 开始训练（epoch 级主循环）==========
    iters = len(train_loader)
    for epoch in range(start_epoch, args.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)

        setup_seed(args.seed + epoch)

        if start_step > 0 and epoch == start_epoch:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 从 step {start_step + 1} 开始')
            # 简单实现：跳过前 start_step 个 batch
            train_epoch(epoch, train_loader, iters - start_step, model, optimizer, scaler,
                        args, autocast_ctx, lm_config, start_step=start_step, wandb=wandb)
        else:
            train_epoch(epoch, train_loader, iters, model, optimizer, scaler,
                        args, autocast_ctx, lm_config, start_step=0, wandb=wandb)
        start_step = 0  # 仅第一个 epoch 跳过

    # ========== 10. 清理分布式进程==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
