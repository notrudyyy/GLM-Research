#!/usr/bin/env python3
"""
submit_probing_jobs.py

This script reads a YAML configuration and submits Slurm batch jobs
that run only the probing step (probing.py) for each combination of
parameters (dataset, llm, method, seed, trial).
"""
import os
import subprocess
import argparse
import yaml


def load_config(path):
    """Load YAML configuration from file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def render_sbatch_script(params, slurm_cfg):
    """Render an SBATCH script for a probing experiment."""
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={params['job_name']}",
        f"#SBATCH --time={slurm_cfg['time']}",
        f"#SBATCH --nodes={slurm_cfg['nodes']}",
        f"#SBATCH --ntasks-per-node={slurm_cfg['ntasks_per_node']}",
        f"#SBATCH --cpus-per-task={slurm_cfg['cpus_per_task']}",
        f"#SBATCH --gres=gpu:{slurm_cfg['gpu']}",
        f"#SBATCH --constraint={slurm_cfg['constraint']}",
        f"#SBATCH --partition={slurm_cfg['partition']}",
        # f"#SBATCH --mail-user={slurm_cfg['mail_user']}",
        # f"#SBATCH --mail-type={slurm_cfg['mail_type']}",
        f"#SBATCH --account={slurm_cfg['account']}",
        # f"#SBATCH --reservation={slurm_cfg['reservation']}",
        "",
    ]
    # Load modules
    for m in slurm_cfg.get('modules', []):
        lines.append(f"module load {m}")
    lines += [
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
        f"TRIALS=({' '.join(map(str, params['trials']))})",
        f"SEEDS=({' '.join(map(str, params['seeds']))})",
        "for trial in \"${TRIALS[@]}\"; do",
        "  for seed in \"${SEEDS[@]}\"; do",
        f'    echo "Probing: dataset={params["dataset"]}, llm={params["llm"]}, method={params["method"]}, trial=$trial, seed=$seed"',
        "    python probing.py " + "\\",
        f"      --dataset {params['dataset']} " + "\\",
        f"      --method {params['method']} " + "\\",
        f"      --llm_model_name {params['llm']} " + "\\",
        "      --num_gpus 1 " + "\\",
        f"      --seed $seed " + "\\",
        f"      --trial $trial " + "\\",
        f"      --root {params['dataset_dir']} " + "\\",
        f"      --save_dir {params['model_dir']} " + "\\",
        f"      --wandb_project {params['wandb_project']} " + "\\",
        f"    > {params['log_dir']}/probe_{params['dataset']}_{params['llm']}_{params['method']}_trial_$trial_seed_$seed.txt 2>&1",
        "  done",
        "done",
        f"echo 'Probing jobs for {params['job_name']} completed.'"
    ]
    return '\n'.join(lines)


def submit_job(script_text):
    """Submit an SBATCH script via stdin to sbatch."""
    result = subprocess.run(['sbatch'], input=script_text, text=True, capture_output=True)
    if result.returncode == 0:
        print(f"Submitted: {result.stdout.strip()}")
    else:
        print(f"Error ({result.returncode}): {result.stderr}")


def main():
    parser = argparse.ArgumentParser(description="Submit probing jobs via YAML config.")
    parser.add_argument('config', help='Path to YAML config file')
    args = parser.parse_args()

    cfg = load_config(args.config)
    slurm_cfg = cfg['slurm']

    os.makedirs(os.path.expanduser(cfg.get('log_dir', '~/logs')), exist_ok=True)
    os.makedirs(os.path.expanduser(cfg.get('model_dir', f"/scratch/{os.getenv('USER')}/models")), exist_ok=True)

    for dataset in cfg['datasets']:
        for llm in cfg['llms']:
            for method in cfg['methods']:
                params = {
                    'dataset': dataset,
                    'llm': llm,
                    'method': method,
                    'seeds': cfg['seeds'],
                    'trials': cfg.get('trials', [0]),
                    'job_name': f"probe_{dataset}_{llm}_{method}",
                    'log_dir': os.path.expanduser(cfg.get('log_dir', '~/logs')),
                    'model_dir': os.path.expanduser(cfg.get('model_dir', f"/scratch/{os.getenv('USER')}/models")),
                    'dataset_dir': os.path.expanduser(cfg.get('dataset_dir', f"/scratch/{os.getenv('USER')}/datasets")),
                    'run_dir': os.path.expanduser(cfg.get('run_dir', '~/main_pipeline')),
                    'wandb_project': cfg.get('wandb_project', 'probing-glms')
                }
                script = render_sbatch_script(params, slurm_cfg)
                submit_job(script)

if __name__ == '__main__':
    main()
