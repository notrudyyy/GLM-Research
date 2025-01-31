from transformers import PreTrainedModel, AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration

def load_llm(
    model_path: str
) -> tuple[PreTrainedModel, AutoTokenizer]:
    if "t5" in model_path:
        llm_model = T5ForConditionalGeneration.from_pretrained(model_path)
    else:
        llm_model = AutoModelForCausalLM.from_pretrained(model_path)
    llm_tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm_tokenizer.pad_token = llm_tokenizer.eos_token

    if llm_tokenizer.pad_token is None:
        llm_tokenizer.add_special_tokens({"pad_token": "<PAD>"})

    llm_tokenizer.add_special_tokens({"additional_special_tokens": ["<GNN>"]})
    llm_model.resize_token_embeddings(len(llm_tokenizer))

    return llm_model, llm_tokenizer