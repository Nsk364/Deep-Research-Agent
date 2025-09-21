from .config import TRANSFORMER_MODEL_NAME, TRANSFORMER_CACHE_DIR, TRANSFORMER_DEVICE, TRANSFORMER_MAX_LENGTH, TRANSFORMER_TEMPERATURE
"""
Local transformer model integration for text generation and reasoning.

This module provides offline text generation capabilities using local
transformer models from Hugging Face, with fallback options for different
resource constraints.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json

try:
    import torch
    from transformers import (
        AutoTokenizer, 
        AutoModelForCausalLM, 
        GenerationConfig,
        pipeline
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    torch = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    GenerationConfig = None
    pipeline = None


class LocalTransformerModel:
    """Local transformer model for text generation and reasoning."""
    
    # Model configurations with fallback chain
    MODEL_CONFIGS = {
        "microsoft/DialoGPT-medium": {
            "type": "conversational",
            "size": "medium",
            "memory_gb": 2,
            "description": "Conversational model, good for dialogue"
        },
        "distilgpt2": {
            "type": "causal",
            "size": "small", 
            "memory_gb": 1,
            "description": "Small, fast model for basic text generation"
        },
        "gpt2": {
            "type": "causal",
            "size": "medium",
            "memory_gb": 2,
            "description": "Standard GPT-2 model"
        }
    }
    
    def __init__(self, 
            model_name: str = None,
            cache_dir: str = None,
            device: str = None,
            max_length: int = None,
            temperature: float = None):
        """
        Initialize local transformer model.
        
        Args:
            model_name: Name of the model to load
            cache_dir: Directory to cache models
            device: Device to use ('cpu', 'cuda', or auto-detect)
            max_length: Maximum generation length
            temperature: Generation temperature
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers and torch are required. Install with: "
                "pip install torch transformers"
            )

        # Use config defaults if not provided
        self.model_name = model_name or TRANSFORMER_MODEL_NAME
        self.cache_dir = Path(cache_dir) if cache_dir else Path(TRANSFORMER_CACHE_DIR)
        self.device = device or TRANSFORMER_DEVICE or ("cuda" if torch and hasattr(torch, 'cuda') and torch.cuda.is_available() else "cpu")
        self.max_length = max_length or TRANSFORMER_MAX_LENGTH
        self.temperature = temperature or TRANSFORMER_TEMPERATURE

        self.logger = logging.getLogger(__name__)

        # Initialize model components
        self.tokenizer = None
        self.model = None
        self.generation_config = None
        self.pipeline = None

        # Offline model presence check
        model_dir = self.cache_dir / self.model_name.replace('/', '_')
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Transformer model '{self.model_name}' not found locally at '{model_dir}'. "
                "Please download the model manually using 'from transformers import AutoModelForCausalLM, AutoTokenizer; AutoModelForCausalLM.from_pretrained(<model_name>); AutoTokenizer.from_pretrained(<model_name>)' on a machine with internet access, then copy the model folder to this path for offline use."
            )
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load the transformer model and tokenizer."""
        try:
            self.logger.info(f"Loading model: {self.model_name}")
            
            # Create cache directory
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir),
                padding_side='left'  # For generation
            )
            
            # Add pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir),
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                low_cpu_mem_usage=True
            )
            
            # Move to device
            self.model.to(self.device)
            self.model.eval()
            
            # Set up generation config
            self.generation_config = GenerationConfig(
                max_length=self.max_length,
                temperature=self.temperature,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            # Create pipeline for easier use
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            self.logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            self._try_fallback_models()
    
    def _try_fallback_models(self):
        """Try loading fallback models if primary model fails."""
        fallback_models = ["distilgpt2", "gpt2"]
        
        for fallback_model in fallback_models:
            if fallback_model == self.model_name:
                continue  # Skip if it's the same model that failed
                
            try:
                self.logger.info(f"Trying fallback model: {fallback_model}")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    fallback_model,
                    cache_dir=str(self.cache_dir)
                )
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    fallback_model,
                    cache_dir=str(self.cache_dir),
                    torch_dtype=torch.float32,  # Use float32 for fallback
                    low_cpu_mem_usage=True
                )
                
                self.model.to(self.device)
                self.model.eval()
                
                # Update generation config
                self.generation_config = GenerationConfig(
                    max_length=min(self.max_length, 256),  # Reduce for fallback
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                
                self.pipeline = pipeline(
                    "text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    device=0 if self.device == "cuda" else -1
                )
                
                self.model_name = fallback_model
                self.logger.info(f"Fallback model loaded: {fallback_model}")
                return
                
            except Exception as e:
                self.logger.warning(f"Fallback model {fallback_model} failed: {e}")
                continue
        
        raise RuntimeError("Failed to load any transformer model")
    
    def generate_response(self, 
                         prompt: str, 
                         context: List[str] = None,
                         max_new_tokens: int = 150) -> str:
        """
        Generate response for a given prompt.
        
        Args:
            prompt: Input prompt
            context: Optional context information
            max_new_tokens: Maximum new tokens to generate
            
        Returns:
            Generated response text
        """
        if not prompt.strip():
            return "Please provide a valid prompt."
        
        try:
            # Prepare input with context
            full_prompt = self._prepare_prompt(prompt, context)
            
            # Generate response using pipeline
            outputs = self.pipeline(
                full_prompt,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                return_full_text=False,
                clean_up_tokenization_spaces=True
            )
            
            if outputs and len(outputs) > 0:
                generated_text = outputs[0]['generated_text']
                
                # Clean up the response
                response = self._clean_response(generated_text, prompt)
                return response
            else:
                return "Unable to generate response."
                
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            return f"Error generating response: {str(e)}"
    
    def analyze_complexity(self, query: str) -> float:
        """
        Analyze query complexity using the model.
        
        Args:
            query: Query to analyze
            
        Returns:
            Complexity score between 0 and 1
        """
        # Simple heuristic-based complexity analysis
        # In a more advanced implementation, this could use the model
        
        complexity = 0.0
        
        # Length factor
        word_count = len(query.split())
        complexity += min(word_count / 20, 0.3)
        
        # Question complexity
        question_words = ['what', 'how', 'why', 'compare', 'explain', 'analyze']
        complex_words = sum(1 for word in question_words if word in query.lower())
        complexity += complex_words * 0.1
        
        # Multiple concepts
        if ' and ' in query or ' vs ' in query or ' versus ' in query:
            complexity += 0.2
        
        return min(complexity, 1.0)
    
    def synthesize_information(self, 
                             sources: List[str], 
                             query: str = None) -> str:
        """
        Synthesize information from multiple sources.
        
        Args:
            sources: List of source texts
            query: Optional query for context
            
        Returns:
            Synthesized response
        """
        if not sources:
            return "No sources provided for synthesis."
        
        try:
            # Prepare synthesis prompt
            synthesis_prompt = self._prepare_synthesis_prompt(sources, query)
            
            # Generate synthesis
            response = self.generate_response(
                synthesis_prompt,
                max_new_tokens=200
            )
            
            return response
            
        except Exception as e:
            self.logger.error(f"Synthesis failed: {e}")
            return "Unable to synthesize information from sources."
    
    def _prepare_prompt(self, prompt: str, context: List[str] = None) -> str:
        """Prepare prompt with context."""
        if context:
            context_text = "\n".join(context[:3])  # Limit context
            full_prompt = f"Context: {context_text}\n\nQuestion: {prompt}\nAnswer:"
        else:
            full_prompt = f"Question: {prompt}\nAnswer:"
        
        return full_prompt
    
    def _prepare_synthesis_prompt(self, sources: List[str], query: str = None) -> str:
        """Prepare prompt for information synthesis."""
        # Limit and clean sources
        clean_sources = []
        for source in sources[:3]:  # Limit to 3 sources
            clean_source = source[:200] + "..." if len(source) > 200 else source
            clean_sources.append(clean_source)
        
        sources_text = "\n\n".join(f"Source {i+1}: {source}" for i, source in enumerate(clean_sources))
        
        if query:
            prompt = f"Based on the following sources, answer the question: {query}\n\n{sources_text}\n\nSynthesis:"
        else:
            prompt = f"Synthesize the following information:\n\n{sources_text}\n\nSummary:"
        
        return prompt
    
    def _clean_response(self, response: str, original_prompt: str) -> str:
        """Clean and format the generated response."""
        # Remove the original prompt if it appears in response
        if original_prompt in response:
            response = response.replace(original_prompt, "").strip()
        
        # Remove common artifacts
        response = response.replace("Question:", "").replace("Answer:", "").strip()
        
        # Split into sentences and take the first few
        sentences = response.split('.')
        clean_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:
                clean_sentences.append(sentence)
                if len(clean_sentences) >= 3:  # Limit to 3 sentences
                    break
        
        if clean_sentences:
            return '. '.join(clean_sentences) + '.'
        else:
            return response[:200] + "..." if len(response) > 200 else response
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_length': self.max_length,
            'temperature': self.temperature,
            'cache_dir': str(self.cache_dir),
            'model_config': self.MODEL_CONFIGS.get(self.model_name, {})
        }
    
    def load_model_offline(self, model_path: str) -> bool:
        """
        Load model from local path.
        
        Args:
            model_path: Path to local model directory
            
        Returns:
            True if successful, False otherwise
        """
        try:
            model_path = Path(model_path)
            
            if not model_path.exists():
                self.logger.error(f"Model path does not exist: {model_path}")
                return False
            
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForCausalLM.from_pretrained(str(model_path))
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model.to(self.device)
            self.model.eval()
            
            self.logger.info(f"Model loaded from local path: {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model from {model_path}: {e}")
            return False
    
    def save_model(self, save_path: str) -> bool:
        """
        Save model to local path.
        
        Args:
            save_path: Path to save model
            
        Returns:
            True if successful, False otherwise
        """
        try:
            save_path = Path(save_path)
            save_path.mkdir(parents=True, exist_ok=True)
            
            self.tokenizer.save_pretrained(str(save_path))
            self.model.save_pretrained(str(save_path))
            
            # Save model info
            model_info = self.get_model_info()
            with open(save_path / "model_info.json", 'w') as f:
                json.dump(model_info, f, indent=2)
            
            self.logger.info(f"Model saved to: {save_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            return False


def create_local_transformer(model_name: str = "distilgpt2",
                           cache_dir: str = None,
                           device: str = None) -> LocalTransformerModel:
    """
    Factory function to create a local transformer model.
    
    Args:
        model_name: Name of the model to load
        cache_dir: Cache directory for models
        device: Device to use
        
    Returns:
        LocalTransformerModel instance
    """
    return LocalTransformerModel(
        model_name=model_name,
        cache_dir=cache_dir,
        device=device
    )