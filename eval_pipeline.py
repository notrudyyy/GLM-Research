from absl import flags, app
import os

# Define command-line flags
FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_string("model", "GLM", "Model to train.")
flags.DEFINE_string(
    "hfcache", "/scratch/akshit.sinha/hfcache", "Cache directory for HuggingFace."
)
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/akshit.sinha/", "Root directory for the dataset."
)
flags.DEFINE_string("warmstart", f"", "Continues the training with earlier chkpt.")
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
flags.DEFINE_float("learning_rate", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 1, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_epochs", 30, "Number of training epochs.")
flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")
flags.DEFINE_bool("save_model", True, "Set false to only do testing.")
flags.DEFINE_integer("start_seed", 0, "Start seed for reproducibility.")
flags.DEFINE_integer("end_seed", 1, "End seed for reproducibility.")
flags.DEFINE_string("save_dir", "saved_models", "Directory to save models.")

def main(_):
    # run train and then run evaluation for each seed
    flag_list = FLAGS.get_flags_for_module(__name__)
    
    for seed in range(FLAGS.start_seed, FLAGS.end_seed+1):
        train_cmd = f"python training.py --seed {seed}"
        test_cmd = f"python testing.py --seed {seed}"
        for flag in flag_list:
            if flag.name == "start_seed" or flag.name == "end_seed":
                continue
            print(flag.name, flag.value, flag.boolean)
            if flag.boolean:
                train_cmd += f" --{flag.name}" if flag.value else ""
                test_cmd += f" --{flag.name}" if flag.value else ""
            else:
                train_cmd += f" --{flag.name} {flag.value}"
                test_cmd += f" --{flag.name} {flag.value}"

        # run training
        print(train_cmd)
        os.system(train_cmd)
        # run testing
        print(test_cmd)
        os.system(test_cmd)

    
if __name__ == "__main__":
    app.run(main)