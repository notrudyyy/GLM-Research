import wandb
import pandas as pd
from pprint import pprint

# 1. Initialize the W&B API
api = wandb.Api()

# 2. Define your filters exactly as in the UI
filters = {
    "config.evaluate": True,
    "state": {"$nin": ["failed", "crashed"]},
    "config.dataset": {"$in": ["clegr-facts", "tiny-clegr-facts", "clegr-reasoning", "tiny-clegr-reasoning"]}
}

# 3. Fetch the runs matching those filters
runs = api.runs("notrudyyy-iiith/training-glms", filters=filters)

print(f"Found {len(runs)} runs matching the filters.")

# 4. Build a list of dicts, one per run
records = []
for run in runs:
    # get all the config values
    config = run.config
    method = config["method"]
    # get the dataset name
    dataset = config["dataset"]
    seed = config["seed"]
    
    # get the metrics
    metrics = run.summary
    overall_accuracy = metrics["overall"]["accuracy"]
    
    print(f"overall_accuracy: {overall_accuracy}")
    
    # get subgroup accuracies
    subgroup_accuracies = {}
    for key, value in metrics['by_subgroup'].items():
        subgroup_accuracies[key] = value
        
    pprint(subgroup_accuracies)

    # insert into records
    records.append({
        "method": method,
        "dataset": dataset,
        "seed": seed,
        "overall_accuracy": overall_accuracy,
        **subgroup_accuracies
    })
    

# # 5. Turn it into a DataFrame
df = pd.DataFrame(records)

# save to csv
df.to_csv("results.csv", index=False)

# # 6. (Optional) Inspect
print(df.head())
