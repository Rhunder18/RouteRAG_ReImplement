from typing import List
import json
import torch
import gc
import xgrammar as xgr
from tqdm import tqdm

from .base import LLMConfig
from ..utils.llm_utils import TextChatMessage, get_pydantic_model
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

from transformers import PreTrainedTokenizer, AutoModelForCausalLM, AutoTokenizer

def convert_text_chat_messages_to_strings(messages: List[TextChatMessage], tokenizer: PreTrainedTokenizer, add_assistant_header=True) -> List[str]:
    return tokenizer.apply_chat_template(conversation=messages, tokenize=False)

def convert_text_chat_messages_to_input_string(messages: List[TextChatMessage], tokenizer: PreTrainedTokenizer, add_assistant_header=True) -> str:
    prompt = tokenizer.apply_chat_template(
        conversation=messages,
        chat_template=None,
        tokenize=False,
        add_generation_prompt=True,
        continue_final_message=False,
        tools=None,
        documents=None,
    )
    return prompt

class TransformersOffline:

    def _init_llm_config(self) -> None:
        self.llm_config = LLMConfig()

    def __init__(self, global_config, cache_dir=None, cache_filename=None, max_model_len=4096, **kwargs):
        model_name = kwargs.get('model_name', global_config.llm_name)
        if model_name is None:
            model_name = 'meta-llama/Llama-3.1-8B-Instruct'
        model_name = model_name.removeprefix("Transformers/")
        import os
        self.model_name = model_name
        self.model = kwargs.get("model") or AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', torch_dtype=torch.bfloat16)
        self.tokenizer = kwargs.get("tokenizer") or AutoTokenizer.from_pretrained(model_name)
        if not getattr(self.model.config, "is_encoder_decoder", False):
            if self.tokenizer.padding_side != "left":
                self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
        tok_info = xgr.TokenizerInfo.from_huggingface(
            self.tokenizer, vocab_size=self.model.config.vocab_size
        )
        self._xgr_compiler = xgr.GrammarCompiler(tok_info, max_threads=8)
        self._grammar_cache = {} 
        
        if cache_filename is None:
            cache_filename = f'{model_name.replace("/", "_")}_cache.sqlite'
        if cache_dir is None:
            cache_dir = os.path.join(global_config.save_dir, "llm_cache")
        self.cache_file_name = os.path.join(cache_dir, cache_filename)
        
    def close(self):
        """Release model, tokenizer and cached GPU memory."""
        self.model = None
        self.tokenizer = None

        # Release Python objects whose reference count reached zero.
        gc.collect()

        # Release unused cached CUDA memory.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def _get_grammar(self, json_template):
        pyd_cls = get_pydantic_model(json_template)
        schema_str = json.dumps(pyd_cls.model_json_schema(), sort_keys=True)
        if schema_str not in self._grammar_cache:
            self._grammar_cache[schema_str] = (
                pyd_cls,
                self._xgr_compiler.compile_json_schema(schema_str),
            )
        return self._grammar_cache[schema_str]

    @torch.inference_mode()
    def _generate_batch(self, prompts, max_tokens, compiled_grammar=None, batch_size=8, progress_desc="Generating"):
        # Sort theo độ dài để giảm padding
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results = [None] * len(prompts)

        with tqdm(total=len(prompts), desc=progress_desc, unit="prompt") as progress_bar:
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                inputs = self.tokenizer(
                    [prompts[i] for i in idx],
                    return_tensors="pt", padding=True,
                    add_special_tokens=False,
                ).to(self.model.device)

                gen_kwargs = {}
                if compiled_grammar is not None:
                    gen_kwargs["logits_processor"] = [xgr.contrib.hf.LogitsProcessor(compiled_grammar)]

                out = self.model.generate(
                    **inputs, max_new_tokens=max_tokens, do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id, **gen_kwargs,
                )
                texts = self.tokenizer.batch_decode(
                    out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
                )
                for i, t in zip(idx, texts):
                    results[i] = t
                progress_bar.update(len(idx))
        return results

    def batch_infer(self, messages_list, max_tokens=2048, json_template=None, batch_size=32, progress_desc="Generating"):
        prompts = [convert_text_chat_messages_to_input_string(m, self.tokenizer) for m in messages_list]

        if json_template is not None:
            pyd_cls, grammar = self._get_grammar(json_template)
            raw = self._generate_batch(prompts, max_tokens, grammar, batch_size, progress_desc)
            # giữ định dạng đầu ra giống outlines cũ
            all_responses = [pyd_cls.model_validate_json(r).model_dump_json() for r in raw]
        else:
            all_responses = self._generate_batch(prompts, max_tokens, None, batch_size, progress_desc)

        metadata = {
            "prompt_tokens": sum(len(self.tokenizer.encode(p)) for p in prompts),
            "completion_tokens": sum(len(self.tokenizer.encode(r)) for r in all_responses),
            "num_request": len(messages_list),
        }
        return all_responses, metadata
