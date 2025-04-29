import os
import subprocess
import argparse
import yaml
from textwrap import dedent


def load_config(path):
    """Load YAML configuration from file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def compute_batch_size(dataset, llm, batch_cfg):
    """Compute batch size with support for default, dataset, LLM, and LLM-dataset overrides."""
    # Lookup priority: llm_dataset_overrides > llm_overrides > special_datasets > default
    return (
        batch_cfg.get('llm_dataset_overrides', {})
                 .get(llm, {})
                 .get(dataset,
                      batch_cfg.get('llm_overrides', {})
                               .get(llm,
                                    batch_cfg.get('special_datasets', {})
                                             .get(dataset,
                                                  batch_cfg.get('default', 4)
                                             )
                               )
                 )
    )


def render_sbatch_script(params, slurm_cfg):
    """Render an SBATCH script given experiment parameters and SLURM settings."""
    modules = '\n'.join(f"module load {m}" for m in slurm_cfg.get('modules', []))
    lines = [
        "#!/bin/bash",
        f"#SBATCH --time={slurm_cfg['time']}",
        f"#SBATCH --nodes={slurm_cfg['nodes']}",
        f"#SBATCH --ntasks-per-node={slurm_cfg['ntasks_per_node']}",
        f"#SBATCH --cpus-per-task={slurm_cfg['cpus_per_task']}",
        f"#SBATCH --gres=gpu:{slurm_cfg['gpu']}",
        f"#SBATCH --constraint={slurm_cfg['constraint']}",
        f"#SBATCH --partition={slurm_cfg['partition']}",
        f"#SBATCH -J {params['job_name']}",
        f"#SBATCH --mail-user={slurm_cfg['mail_user']}",
        f"#SBATCH --mail-type={slurm_cfg['mail_type']}",
        f"#SBATCH --account={slurm_cfg['account']}",
        f"#SBATCH --reservation={slurm_cfg['reservation']}",
        "",
        modules,
        "",
        "# Local libbz2 setup",
        "if [ ! -f $HOME/local_libs/libbz2.so.1.0 ]; then",
        "    mkdir -p $HOME/local_libs",
        "    ln -s /lib64/libbz2.so.1 $HOME/local_libs/libbz2.so.1.0",
        "fi",
        "export LD_LIBRARY_PATH=$HOME/local_libs:$LD_LIBRARY_PATH",
        "",
        "source ~/glm/bin/activate",
        f"cd {params['run_dir']}",
        "",
        f"SEEDS=({ ' '.join(map(str, params['seeds'])) })",
        "for seed in \"${SEEDS[@]}\"; do",
        f"    echo 'Running: dataset={params['dataset']}, llm={params['llm']}, method={params['method']}, seed=$seed, batch_size={params['batch_size']}'",
    ]

    method_cfg = params['method_cfg']
    # Echo-only methods
    if 'echo' in method_cfg:
        lines.append(f"    echo '{method_cfg['echo']}'")
    else:
        # Pretrain step
        if method_cfg.get('pretrain', False):
            lines.append(dedent(f"""
                python pretrain.py \
                    --llm_model_name \"{params['llm']}\" \
                    --save_dir \"{params['model_dir']}\" \
                    --root ~/datasets \
                    --dataset \"{params['dataset']}\" \
                    --method \"{params['method']}\" \
                    --seed \"$seed\" \
                > \"{params['log_dir']}/pretrain_{params['dataset']}_{params['llm']}_{params['method']}_$seed_{params['batch_size']}.txt\" 2>&1
            """))
        # Train step
        if method_cfg.get('train', True):
            lines.append(dedent(f"""
                python training.py \
                    --num_workers {slurm_cfg['cpus_per_task']} \
                    --llm_model_name \"{params['llm']}\" \
                    --save_dir \"{params['model_dir']}\" \
                    --root ~/datasets \
                    --dataset \"{params['dataset']}\" \
                    --method \"{params['method']}\" \
                    --seed \"$seed\" \
                    --num_gpus 1 \
                    --epochs {params.get('epochs', 10)} \
                    --batch_size {params['batch_size']} \
                    --wandb_project \"{params['train_wandb_project']}\" \
                > \"{params['log_dir']}/train_{params['dataset']}_{params['llm']}_{params['method']}_$seed_{params['batch_size']}.txt\" 2>&1
            """))
        # Evaluate step
        lines.append(dedent(f"""
            python training.py \
                --num_workers {slurm_cfg['cpus_per_task']} --evaluate \
                --llm_model_name \"{params['llm']}\" \
                --save_dir \"{params['model_dir']}\" \
                --root ~/datasets \
                --dataset \"{params['dataset']}\" \
                --method \"{params['method']}\" \
                --seed \"$seed\" \
                --num_gpus 1 \
                --wandb_project \"{params['eval_wandb_project']}\" \
            > \"{params['log_dir']}/evaluate_{params['dataset']}_{params['llm']}_{params['method']}_$seed_{params['batch_size']}.txt\" 2>&1
        """))

    lines.append("done")
    lines.append(f"echo 'Job {params['job_name']} completed.'")
    return '\n'.join(lines)


def submit_job(script_text):
    """Submit the SBATCH script via subprocess and report output."""
    result = subprocess.run(['sbatch'], input=script_text, text=True, capture_output=True)
    if result.returncode == 0:
        print(f"Submitted: {result.stdout.strip()}")
    else:
        print(f"Error ({result.returncode}): {result.stderr}")


def main():
    parser = argparse.ArgumentParser(description="Submit SBATCH jobs via YAML config.")
    parser.add_argument('config', help='Path to YAML config file')
    args = parser.parse_args()

    cfg = load_config(args.config)
    slurm = cfg['slurm']
    batch_cfg = cfg['batch_size']

    for dataset in cfg['datasets']:
        for llm in cfg['llms']:
            for method in cfg['methods']:
                # Prepare parameters
                params = {
                    'dataset': dataset,
                    'llm': llm,
                    'method': method,
                    'seeds': cfg['seeds'],
                    'job_name': f"{dataset}_{llm}_{method}",
                    'batch_size': compute_batch_size(dataset, llm, batch_cfg),
                    'log_dir': os.path.expanduser(cfg.get('log_dir', '~/logs')),
                    'model_dir': os.path.expanduser(cfg.get('model_dir', f"/scratch/{os.getenv('USER')}/models")),
                    'method_cfg': cfg.get('method_config', {}).get(method, {}),
                    'epochs': cfg.get('epochs', 10),
                    'train_wandb_project': cfg.get('train_wandb_project', 'training_glms'),
                    'eval_wandb_project': cfg.get('eval_wandb_project', 'evaluation_glms'),
                    'run_dir': os.path.expanduser(cfg.get('run_dir', '~/main_pipeline')),
                }
                os.makedirs(params['log_dir'], exist_ok=True)
                os.makedirs(params['model_dir'], exist_ok=True)

                script = render_sbatch_script(params, slurm)
                submit_job(script)

if __name__ == '__main__':
    main()
