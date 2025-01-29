import json
import os
from pprint import pprint
import time

class Logger():
    '''
    log structure:
    {
        results: {
            seed: {
                method: {
                    value1: value1,
                    value2: value2,
                },
                ...
            },
            ...
        },
        arguments: {
            arg1: arg1,
            arg2: arg2,
            ...
        }
    }
    '''
    
    def __init__(self, FLAGS, filename):
        os.makedirs(f'logs/{FLAGS.log_name}/{FLAGS.dataset}', exist_ok=True)
        self.filename = f"logs/{FLAGS.log_name}/{FLAGS.dataset}/{filename}.json"
        
        # we are appending to the file, so get the old logs to append to
        try:
            with open(self.filename, 'r') as f:
                self.logs = json.load(f)
        except:
            self.logs = {
                'results': {},
            }
        
    def log_result(self, seed, model, llm, result):
        '''
        log the result of a method
        
        seed: int, seed of the run
        model: str, gnn or glm
        llm: str, llm model name
        result: dict, values to log
        '''
        seed = str(seed)
        if seed not in self.logs['results']:
            print(f"seed {seed} not in logs")
            self.logs['results'][seed] = {}
            
        model_name = f"{model}_{llm}" if model == 'glm' else model
        
        if model not in self.logs['results'][seed]:
            print(f"model {model} not in logs")
            self.logs['results'][seed][model] = {}
            
        if model_name not in self.logs['results'][seed]:
            print(f"model {model_name} not in logs")
            self.logs['results'][seed][model_name] = {}
        
        print(f"logging {model_name} result for seed {seed} at location {self.filename}")
        for key, value in result.items():
            self.logs['results'][seed][model_name][key] = value
        
        with open(self.filename, 'w') as f:
            json.dump(self.logs, f, indent=4)