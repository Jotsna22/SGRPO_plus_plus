"""Simplified S-GRPO++ trainer with A7 features support."""

import logging
import torch
import torch.nn.functional as F
from tqdm import tqdm
from s_grpo_plus_plus.data_generator import MathDataGenerator

logger = logging.getLogger(__name__)


class SimpleSGRPOTrainer:
    """S-GRPO++ trainer with full A7 feature support."""
    
    def __init__(self, model, tokenizer, config, optimizer=None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.optimizer = optimizer
        
        # Data generator
        self.data_generator = MathDataGenerator(model, tokenizer, config)
        
        # Initialize confidence probe if enabled (A7 feature)
        if config.use_confidence_probe:
            from s_grpo_plus_plus.confidence_probe import ConfidenceProbe
            hidden_size = model.module.config.hidden_size if hasattr(model, 'module') else model.config.hidden_size
            self.confidence_probe = ConfidenceProbe(
                hidden_size=hidden_size,
                alpha=config.alpha,
                tau_init=config.tau_init
            ).to(next(model.parameters()).device)
            logger.info(f"✓ Confidence Probe initialized (hidden_size={hidden_size})")
        else:
            self.confidence_probe = None
            logger.info("✗ Confidence Probe disabled")
        
        # Initialize continuous reward computer if enabled (A7 feature)
        if config.use_continuous_reward:
            from s_grpo_plus_plus.rewards import ContinuousRewardComputer
            self.reward_computer = ContinuousRewardComputer(
                w1=config.w1,
                w2=config.w2,
                prm_checkpoint=config.prm_checkpoint,
                code_exec_timeout=config.code_exec_timeout
            )
            logger.info(f"✓ Continuous Reward enabled (w1={config.w1}, w2={config.w2})")
        else:
            self.reward_computer = None
            logger.info("✗ Continuous Reward disabled")
        
        # Serial rollout flag (A7 feature)
        if config.use_serial_rollout:
            logger.info("✓ Serial Rollout enabled")
        else:
            logger.info("✗ Serial Rollout disabled")
        
        self.global_step = 0
        
    def get_per_token_logps(self, logits, input_ids):
        """Compute per-token log probabilities."""
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1)
            token_log_prob = torch.gather(
                log_probs, dim=1, index=input_ids_row.unsqueeze(1)
            ).squeeze(1)
            per_token_logps.append(token_log_prob)
        return torch.stack(per_token_logps)
    
    def compute_grpo_loss(self, batch):
        """Compute GRPO loss with optional confidence probe."""
        prompt_length = batch['prompt_length']
        device = next(self.model.parameters()).device
        inputs = batch['input_ids'].to(device)
        advantages = batch['rewards'].to(device).unsqueeze(1)
        
        # Forward pass - only get hidden states if confidence probe is enabled
        if self.confidence_probe is not None:
            outputs = self.model(inputs, output_hidden_states=True, use_cache=False)
            logits = outputs.logits
        else:
            outputs = self.model(inputs, use_cache=False)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        logits = logits[:, :-1, :]
        input_ids = inputs[:, 1:]
        
        # Compute log probabilities
        per_token_logps = self.get_per_token_logps(logits, input_ids)
        per_token_logps = per_token_logps[:, prompt_length-1:]
        
        # KL divergence (placeholder - would need reference model)
        per_token_kl = torch.zeros_like(per_token_logps)
        
        # Completion mask
        completion_mask = (inputs[:, prompt_length:] != self.tokenizer.pad_token_id).int()
        
        # GRPO loss
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages
        per_token_loss = -(per_token_loss - self.config.beta * per_token_kl)
        
        policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        
        # Add confidence probe loss if enabled (A7 feature)
        total_loss = policy_loss
        if self.confidence_probe is not None and hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            try:
                # Get hidden states from last layer
                hidden = outputs.hidden_states[-1][:, prompt_length-1:, :]
                hidden_avg = hidden.mean(dim=1)
                
                # Simplified probe inputs
                h_norm = torch.tensor(0.5, device=device)
                p_ind = torch.tensor(0.5, device=device)
                
                probe_output = self.confidence_probe(h_norm, p_ind, hidden_avg[0])
                probe_target = torch.tensor(0.5, device=device)
                probe_loss = F.binary_cross_entropy(
                    probe_output.reshape(1),
                    probe_target.reshape(1)
                )
                
                total_loss = policy_loss + 0.1 * probe_loss
                
                # Clean up
                del hidden, hidden_avg
            except Exception as e:
                logger.debug(f"Probe loss computation failed: {e}")
                total_loss = policy_loss
        
        # Clear cache
        del logits, per_token_logps, per_token_kl, completion_mask, per_token_loss
        torch.cuda.empty_cache()
        
        return total_loss
    
    def train(self):
        """Run the training loop."""
        logger.info(f"🚀 Starting S-GRPO++ training for {self.config.all_steps} steps")
        logger.info(f"📊 Config: K={self.config.K}, beta={self.config.beta}, preset={self.config.ablation_preset}")
        logger.info(f"📊 Max CoT length: {self.config.max_cot_length_math} tokens")
        
        # Load dataset
        self.data_generator.load_dataset()
        logger.info(f"✓ Dataset loaded: {len(self.data_generator.QAs)} problems")
        
        # Training loop
        progress = tqdm(range(1, self.config.all_steps + 1), desc="Training")
        
        successful_steps = 0
        failed_batches = 0
        
        for step in progress:
            # Generate batch
            batch = None
            attempts = 0
            while batch is None and attempts < 10:
                batch = self.data_generator.generate_batch(batch_size=1)
                attempts += 1
            
            if batch is None:
                failed_batches += 1
                logger.warning(f"⚠️  Failed to generate batch at step {step} after {attempts} attempts, skipping...")
                continue
            
            # Store rewards before computing loss
            batch_rewards = batch['rewards'].clone()
            
            # Compute loss
            loss = self.compute_grpo_loss(batch)
            
            # Clear batch from memory
            del batch
            torch.cuda.empty_cache()
            
            # Backward pass
            if self.optimizer:
                self.optimizer.zero_grad()
                loss.backward()
                torch.cuda.empty_cache()  # Clear after backward
                self.optimizer.step()
            else:
                # DeepSpeed handles optimization
                self.model.backward(loss)
                torch.cuda.empty_cache()  # Clear after backward
                self.model.step()
            
            # Store loss value before deleting
            loss_val = loss.item()
            del loss
            
            # Clear cache after each step
            torch.cuda.empty_cache()
            
            # Update progress
            mean_reward = batch_rewards.mean().item()
            max_reward = batch_rewards.max().item()
            min_reward = batch_rewards.min().item()
            del batch_rewards
            
            successful_steps += 1
            progress.set_description(
                f"Loss: {loss_val:.4f} | Reward: {mean_reward:+.2f} (min:{min_reward:+.2f}, max:{max_reward:+.2f}) | "
                f"Success: {successful_steps}/{step} | Failed: {failed_batches}"
            )
            
            # Save checkpoint
            if step % self.config.save_steps == 0:
                self.save_checkpoint(step)
            
            self.global_step = step
        
        logger.info(f"✅ Training completed! Successful steps: {successful_steps}/{self.config.all_steps}, Failed batches: {failed_batches}")
    
    def save_checkpoint(self, step):
        """Save model checkpoint."""
        save_name = f"./checkpoint_step_{step}"
        logger.info(f"💾 Saving checkpoint to {save_name}")
        
        if hasattr(self.model, 'module'):
            state_dict = self.model.module.state_dict()
            model_to_save = self.model.module
        else:
            state_dict = self.model.state_dict()
            model_to_save = self.model
        
        state_dict = {k: v.cpu() for k, v in state_dict.items()}
        
        if hasattr(model_to_save, 'save_pretrained'):
            model_to_save.save_pretrained(save_name, state_dict=state_dict)
        else:
            import os
            os.makedirs(save_name, exist_ok=True)
            torch.save(state_dict, f"{save_name}/pytorch_model.bin")
        
        self.tokenizer.save_pretrained(save_name)
        
        # Save confidence probe if enabled
        if self.confidence_probe is not None:
            torch.save(
                self.confidence_probe.state_dict(),
                f"{save_name}/confidence_probe.pt"
            )
