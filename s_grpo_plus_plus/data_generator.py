"""Data generation and reward computation for S-GRPO++ training."""

import re
import random
import torch
from typing import List, Dict, Any
from transformers import GenerationConfig


class MathDataGenerator:
    """Generates training samples for math domain using DeepMath-103K."""
    
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.dataset = None
        self.QAs = []
        
        # System prompt for math reasoning
        self.system_prompt = """You are a helpful assistant. A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>."""
        
        # Generation config
        self.generation_config = GenerationConfig(
            max_new_tokens=self.config.max_cot_length_math,
            do_sample=True,
            temperature=0.9,
            num_return_sequences=self.config.K,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        
    def load_dataset(self):
        """Load DeepMath-103K dataset."""
        from datasets import load_dataset
        self.dataset = load_dataset("zwhe99/DeepMath-103K", split="train")
        self.QAs = [
            {'Q': x, 'A': y} 
            for x, y in zip(self.dataset['question'], self.dataset['final_answer'])
        ]
        
    def gen_answers(self, prompts: List[str]) -> List[str]:
        """Generate K answers for each prompt."""
        tip_text = []
        for x in prompts:
            tip_text.append(self.tokenizer.apply_chat_template([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": x}
            ], tokenize=False, add_generation_prompt=True))
        
        tip_inputs = self.tokenizer(
            tip_text, 
            return_tensors="pt", 
            padding=True, 
            padding_side="left", 
            add_special_tokens=False
        )
        
        prompt_length = tip_inputs["input_ids"].shape[-1]
        if prompt_length > 400:  # max_prompt_length
            return []
        
        tip_inputs = {k: v.to(self.model.device) for k, v in tip_inputs.items()}
        
        with torch.inference_mode():
            tip_completion_ids = self.model.generate(**tip_inputs, generation_config=self.generation_config)
        
        completion_ids = tip_completion_ids[:, prompt_length:]
        answers = [self.tokenizer.decode(x).replace('<|endoftext|>', '') for x in completion_ids]
        
        # Clear GPU cache
        del tip_inputs, tip_completion_ids, completion_ids
        torch.cuda.empty_cache()
        
        return answers
    
    def reward_correct(self, item: Dict, answer: str) -> float:
        """Compute correctness reward."""
        try:
            from math_verify import parse, verify, ExprExtractionConfig
            
            pattern = r'\d+\.\d+|\d+/\d+|\d+'
            nums = re.findall(pattern, answer)
            if len(nums) == 0:
                return -1.0
            
            lastnum = nums[-1]
            ans = parse(lastnum, extraction_config=[ExprExtractionConfig()])
            ground_truth = parse(item["A"], extraction_config=[ExprExtractionConfig()])
            return 1.0 if verify(ans, ground_truth) else -1.0
        except:
            # Fallback: simple string matching
            pattern = r'\d+\.\d+|\d+/\d+|\d+'
            nums = re.findall(pattern, answer)
            if len(nums) == 0:
                return -1.0
            lastnum = nums[-1]
            return 1.0 if lastnum.strip() == str(item["A"]).strip() else -1.0
    
    def reward_format(self, item: Dict, answer: str) -> float:
        """Compute format reward."""
        pattern = r"^<think>.*?</think><answer>.*?</answer>$"
        return 1.25 if re.match(pattern, answer, re.DOTALL | re.VERBOSE) else -1.0
    
    def generate_batch(self, batch_size: int = 1) -> Dict[str, Any]:
        """Generate a training batch with prompts, completions, and rewards."""
        if not self.QAs:
            self.load_dataset()
        
        inputs = random.sample(self.QAs, batch_size)
        prompts = [x["Q"] for x in inputs]
        answers = self.gen_answers(prompts)
        
        if len(answers) == 0:
            return None
        
        # Compute rewards
        rewards = []
        for i, inp in enumerate(inputs):
            for a in answers[i * self.config.K:(i + 1) * self.config.K]:
                rewards.append(self.reward_correct(inp, a) + self.reward_format(inp, a))
        
        # Tokenize prompts and outputs
        prompts_text = [
            self.tokenizer.apply_chat_template([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": x}
            ], tokenize=False, add_generation_prompt=True) 
            for x in prompts
        ]
        
        prompt_inputs = self.tokenizer(
            prompts_text, 
            return_tensors="pt", 
            padding=True, 
            padding_side="left", 
            add_special_tokens=False
        )["input_ids"]
        
        output_ids = self.tokenizer(
            answers, 
            return_tensors="pt", 
            padding=True, 
            padding_side="right", 
            add_special_tokens=False
        )["input_ids"]
        
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        
        # Check if rewards have variance
        if (rewards_tensor.max() - rewards_tensor.min()).item() < 0.01:
            return None
        
        # Normalize rewards
        rewards_tensor = (rewards_tensor - rewards_tensor.mean()) / (rewards_tensor.std() + 1e-4)
        
        # Merge prompt and completion
        rep = output_ids.shape[0] // prompt_inputs.shape[0]
        prompt_length = prompt_inputs.shape[1]
        Qrep = prompt_inputs.repeat(1, rep).view(-1, prompt_length)
        merged_ids = torch.cat([Qrep, output_ids], dim=1)
        
        return {
            "input_ids": merged_ids,
            "prompt_length": prompt_length,
            "rewards": rewards_tensor,
            "answers": answers,
        }
