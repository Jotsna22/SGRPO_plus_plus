"""Entry-point script for S-GRPO++ training."""

import argparse
import logging
import torch
import deepspeed
from s_grpo_plus_plus.config import SGRPOConfig
from s_grpo_plus_plus.simple_trainer import SimpleSGRPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def load_dataset_batches(domain: str, num_samples: int = 1000, hidden_size: int = 768):
    """This function is no longer used - data generation is handled by MathDataGenerator."""
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="S-GRPO++ Training")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-7B", help="Path to base model")
    parser.add_argument("--domain", type=str, default="math", choices=["math", "code"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ablation_preset", type=str, default="A7")  # A7 = full S-GRPO++
    parser.add_argument("--K", type=int, default=1)  # Reduced to 2 for memory efficiency
    parser.add_argument("--all_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=10)
    parser.add_argument("--log_file", type=str, default="sgrpo_log.jsonl")
    parser.add_argument("--phase1_steps", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--warmup_positive_samples", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--tau_init", type=float, default=0.0)
    parser.add_argument("--w1", type=float, default=0.7)
    parser.add_argument("--w2", type=float, default=0.3)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--prm_checkpoint", type=str, default=None)
    parser.add_argument("--max_cot_length_math", type=int, default=1024)  # Reduced from 2048
    parser.add_argument("--max_cot_length_code", type=int, default=2048)  # Reduced from 6144
    parser.add_argument("--code_exec_timeout", type=int, default=10)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    return parser.parse_args()


def main():
    args = parse_args()
    
    # DeepSpeed configuration
    ds_config = {
        "train_micro_batch_size_per_gpu": 0.5,
        "gradient_accumulation_steps": 1,  # Reduced from 2 to save memory
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": args.learning_rate}
        },
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 3,
            "allgather_partitions": True,
            "allgather_bucket_size": 2e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 2e8,
            "contiguous_gradients": True,
        }
    }
    
    try:
        # Load model and tokenizer
        logger.info(f"Loading model from {args.model_path}...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        
        # Enable gradient checkpointing to save memory
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=torch.bfloat16,  # Use dtype instead of torch_dtype
            attn_implementation="sdpa",  # Use SDPA instead of flash_attention_2
            use_cache=False,  # Disable KV cache to save memory
        )
        
        # Enable gradient checkpointing
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            logger.info("✓ Gradient checkpointing enabled")
        
        # Create config
        config = SGRPOConfig(
            model_path=args.model_path,
            domain=args.domain,
            seed=args.seed,
            ablation_preset=args.ablation_preset,
            K=args.K,
            all_steps=args.all_steps,
            save_steps=args.save_steps,
            log_file=args.log_file,
            phase1_steps=args.phase1_steps,
            warmup_steps=args.warmup_steps,
            warmup_positive_samples=args.warmup_positive_samples,
            alpha=args.alpha,
            tau_init=args.tau_init,
            w1=args.w1,
            w2=args.w2,
            beta=args.beta,
            prm_checkpoint=args.prm_checkpoint,
            max_cot_length_math=args.max_cot_length_math,
            max_cot_length_code=args.max_cot_length_code,
            code_exec_timeout=args.code_exec_timeout,
        )
        
        # Log configuration
        logger.info(f"🎯 S-GRPO++ Configuration:")
        logger.info(f"   Ablation Preset: {config.ablation_preset}")
        logger.info(f"   Confidence Probe: {config.use_confidence_probe}")
        logger.info(f"   Continuous Reward: {config.use_continuous_reward}")
        logger.info(f"   Serial Rollout: {config.use_serial_rollout}")
        
        # Initialize DeepSpeed
        logger.info("Initializing DeepSpeed...")
        engine, optimizer, _, _ = deepspeed.initialize(
            config=ds_config,
            model=model,
            model_parameters=model.parameters()
        )
        
        # Create trainer
        trainer = SimpleSGRPOTrainer(
            model=engine,
            tokenizer=tokenizer,
            config=config,
            optimizer=None  # DeepSpeed handles optimization
        )
        
        # Start training
        logger.info("Starting S-GRPO++ training...")
        trainer.train()
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
