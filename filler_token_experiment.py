import os
import torch
from torch.optim import AdamW

from new_pipeline.datasets import get_processed_cora
from new_pipeline.dataloader import get_llm_dataloaders
from new_pipeline.trainers import load_trainer, Trainer
from new_pipeline.prompt_modifiers import FillerTokens
from absl import app, flags
from new_pipeline.dataloader import LLMDataLoader

# Flags
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_string("method", "basic", "Method.")
flags.DEFINE_boolean("use_abstract", True, "Whether to use abstract.")
flags.DEFINE_integer("batch_size", 1, "Batch size.")
flags.DEFINE_integer("gnn_h_dim", 64, "GNN hidden dimension.")
flags.DEFINE_string("llm_name", "microsoft/Phi-3.5-mini-instruct", "LLM name.")
flags.DEFINE_float("gnn_lr", 0.001, "GNN learning rate.")
flags.DEFINE_integer("n_heads", 4, "Number of GNN heads.")
flags.DEFINE_float("llm_lr", 0.001, "LLM learning rate.")
flags.DEFINE_integer("n_gnn_epochs", 100, "Number of GNN epochs.")
flags.DEFINE_integer("n_llm_epochs", 5, "Number of LLM epochs.")
flags.DEFINE_integer("n_gnn_toks", 5, "Number of GNN tokens.")
flags.DEFINE_integer("gpu", 0, "GPU.")
flags.DEFINE_string("models_root", "./models/", "Models root.")
flags.DEFINE_string("datasets_root", "./datasets/", "Datasets root.")
flags.DEFINE_string("output_dir", "./output/", "Output directory.")
flags.DEFINE_string("hf_cache", "/scratch/akshit.sinha/hfcache/", "HF cache.")
flags.DEFINE_string(
    "projector_path",
    "./models/projector/basic_projector_cora_cls_seed_42_Phi-3.5-mini-instruct_n_gnn_toks_8.pth",
    "Projector path",
)
flags.DEFINE_enum("filler_token", "None", ["task", "text", "graph", "None"], "Filler token type.")
flags.DEFINE_integer("filler_token_id", 24, "Filler token id.")

FLAGS = flags.FLAGS


def main(argv):
    os.environ["HF_HOME"] = FLAGS.hf_cache

    # Set device
    device = torch.device(
        f"cuda:{FLAGS.gpu}" if torch.cuda.is_available() and FLAGS.gpu >= 0 else "cpu"
    )

    # Prepare data
    dataset = get_processed_cora(
        seed=FLAGS.seed,
        use_abstract=FLAGS.use_abstract,
        datasets_root=FLAGS.datasets_root,
    )

    trainer: Trainer = load_trainer(FLAGS.method)(
        dataset=dataset,
        llm_name=FLAGS.llm_name,
        device=device,
        args=FLAGS,
    )

    trainer.prepare_modality_encoders()

    # load projector
    trainer.graph_linear_encoder.projector.load_state_dict(
        torch.load(FLAGS.projector_path)
    )

    # Prepare data loaders
    train_loader, val_loader, test_loader = get_llm_dataloaders(
        modality_encoders=trainer.modality_encoders,
        dataset=dataset,
        batch_size=FLAGS.batch_size,
        llm_tokenizer=trainer.llm_tokenizer,
        shuffle=True,
        drop_last=False,
    )

    if FLAGS.filler_token == "None":
        # Evaluate
        acc = trainer.evaluate(test_loader)
        print(f"Test Accuracy: {acc}")
        return
    
    filler_tokenizer = FillerTokens(
        target_modalities=[FLAGS.filler_token], 
        filler_token_id=FLAGS.filler_token_id,
        llm=trainer.llm_model,
    )
    
    # Evaluate
    acc = trainer.evaluate(test_loader, prompt_modifier=filler_tokenizer)
    print(f"Test Accuracy: {acc}")

    # count = 5
    # for llm_data in test_loader:
    #     trainer.generate(llm_data.inputs_embeds)
    #     if count == 0:
    #         break
        
    #     print(llm_data.inputs_ids)

    #     # create a filler token data object
    #     filler_tokenizer(llm_data)
        
    #     print(llm_data.inputs_ids)
        
    #     count -= 1
        
    #     gen_tokens = trainer.generate(llm_data.inputs_embeds)
        
    #     print(gen_tokens)
        
    #     # decode the generated tokens
    #     decoded = trainer.llm_tokenizer.batch_decode(gen_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        
    #     print(decoded)
    

if __name__ == "__main__":
    app.run(main)
