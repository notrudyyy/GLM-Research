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
flags.DEFINE_integer("n_gnn_toks", 8, "Number of GNN tokens.")
flags.DEFINE_integer("gpu", 0, "GPU.")
flags.DEFINE_string("models_root", "./models/", "Models root.")
flags.DEFINE_string("datasets_root", "./datasets/", "Datasets root.")
flags.DEFINE_string("output_dir", "./output/", "Output directory.")
flags.DEFINE_string("hf_cache", "/scratch/akshit.sinha/hfcache/", "HF cache.")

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

    # Prepare data loaders
    train_loader, val_loader, test_loader = get_llm_dataloaders(
        modality_encoders=trainer.modality_encoders,
        dataset=dataset,
        batch_size=FLAGS.batch_size,
        llm_tokenizer=trainer.llm_tokenizer,
        shuffle=True,
        drop_last=False,
    )
    
    filler_tokeizer = FillerTokens(["text"], filler_token_id=0, llm=trainer.llm_model)
    
    for llm_data in train_loader:
        print(llm_data)
        
        # create a filler token data object
        filler_data = filler_tokeizer(llm_data)

    # Prepare test data loader with filler data

    test_loader_with_filler = []
    for llm_data in test_loader:
        filler_data = filler_tokeizer(llm_data)
        test_loader_with_filler.append(filler_data)
        
        llm_data.inputs_embeds

        

    test_loader_with_filler = LLMDataLoader(test_loader_with_filler, batch_size=FLAGS.batch_size, shuffle=False, drop_last=False)
    


    # Evaluate
    # trainer.evaluate(test_loader)
    # layer_names = trainer.get_model_layer_names()
    # for layer_name in layer_names:
    #     print(layer_name)

if __name__ == "__main__":
    app.run(main)