import json
import torch 
import os
import uuid
from transformers import pipeline
import re


def load_pipeline(model_name): 
    pipe = pipeline("text-generation", 
                model= model_name, #"meta-llama/Llama-3.1-8B-Instruct", # Qwen/Qwen2.5-7B-Instruct", 
                device_map = "auto",
                torch_dtype=torch.bfloat16)
    return pipe

def load_system_prompt(dataset_name, assignment=False):
    if assignment:
        with open(f"./prompts/system_assignment_{dataset_name}.txt", "r") as f:
            system_prompt = f.read()
    else:
        with open(f"./prompts/system_prompt_{dataset_name}.txt", "r") as f:
            system_prompt = f.read()
    return system_prompt

# save model output
def save_output(output, output_fpath_dir, output_id = None):
    if output_id is None:
        output_id = uuid.uuid1()
    output_fpath = os.path.join(output_fpath_dir, f"{output_id}.json")
    with open(output_fpath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent = 2)
    return output_id    

# save experiment config
def save_config(output_fpath_dir, output_id, config):
    output_config_fpath = os.path.join(output_fpath_dir, f"config_{output_id}.txt")
    with open(output_config_fpath, "w") as f:
        json.dump(config, f, indent=4)
    
