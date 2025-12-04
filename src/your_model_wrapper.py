"""
Model wrapper for TinyLlama with LoRA adapter (pre-trained)
Simplified version using only pre-built models
"""
import sys
import io
import time
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from config import (
    MODEL_NAME,
    LORA_ADAPTER_PATH,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    DEVICE
)


class FinanceLLMModel:
    """Financial LLM with pre-trained LoRA adapter"""
    
    def __init__(self):
        """Initialize with pre-trained models"""
        print(f"Loading model: {MODEL_NAME}")
        self.device = DEVICE
        
        # Create offload directory for CPU offloading
        offload_dir = Path(__file__).parent.parent / "models" / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model with CPU offloading support
        # Use float16 for faster inference (2x speed improvement)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=dtype,
                device_map="auto",
                offload_folder=str(offload_dir),
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            print(f"Model loaded with {dtype}")
        except Exception as e:
            print(f"Error loading with offload: {e}")
            print("Trying without device_map...")
            # Fallback: load to CPU with float32
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            self.model = self.model.to(DEVICE)
        
        # Enable BetterTransformer for faster inference if available
        try:
            self.model = self.model.to_bettertransformer()
            print("✓ BetterTransformer enabled (faster inference)")
        except Exception:
            print("BetterTransformer not available, using standard model")
        
        # Load LoRA adapter if available
        if LORA_ADAPTER_PATH.exists():
            print(f"Loading LoRA adapter: {LORA_ADAPTER_PATH}")
            try:
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(LORA_ADAPTER_PATH),
                    device_map="auto",
                    offload_folder=str(offload_dir)
                )
            except Exception as e:
                print(f"Error loading LoRA with offload: {e}")
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(LORA_ADAPTER_PATH)
                )
        else:
            print("Warning: LoRA adapter not found, using base model only")
        
        self.model.eval()
        print("✓ Model loaded successfully")
    
    def generate_answer(
        self,
        prompt: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P
    ) -> str:
        """
        Generate answer using the model
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            
        Returns:
            Generated answer
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True
        ).to(self.device)
        
        input_length = inputs['input_ids'].shape[1]
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=TOP_K,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Extract only generated text
        answer = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True
        ).strip()
        
        return answer


# Global instance
_model = None

def get_model():
    """Get or create model instance"""
    global _model
    if _model is None:
        _model = FinanceLLMModel()
    return _model

