# Vijay Venkatesan

#!/usr/bin/env python
# coding: utf-8

# In[1]:

import os
os.environ["HF_HOME"] = "/scratch/venkatesan.vi/hf_cache"

import argparse
from dotenv import load_dotenv

load_dotenv("/scratch/venkatesan.vi/.env")

import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training 

# In[2]:

# In[3]:


from trl import SFTTrainer


# In[ ]:


import socket
print(socket.gethostname())


# In[ ]:


import torch
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
print(torch.__version__)


# In[ ]:


dataset_name = "knkarthick/samsum"
dataset = load_dataset(dataset_name, split="train")


# In[ ]:


dataset


# In[ ]:


# df.columns


# In[ ]:


model_id = "meta-llama/Llama-3.2-3B-Instruct"
# model_id = "unsloth/Llama-3.2-3B-Instruct"

# In[ ]:


from huggingface_hub import login

#login()
# login(skip_if_logged_in=False)


# In[ ]:


# tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# In[ ]:

bnb_config = BitsAndBytesConfig(
	load_in_4bit=True,
	bnb_4bit_quant_type="nf4",
	bnb_4bit_compute_dtype=torch.float16,
	bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True  
)

model = prepare_model_for_kbit_training(model)

model.config.torch_dtype = torch.float16
model.config.use_cache = False

# In[ ]:

def format_prompt(examples):
    instruction = "Summarize the following conversation."
    texts = []
    for dialogue, summary in zip(examples["dialogue"], examples["summary"]):
        text = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{instruction}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{dialogue}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{summary}<|eot_id|>"
        )
        texts.append(text)
    return {"text": texts}

# In[ ]:


dataset = dataset.map(format_prompt, batched=True)


# In[ ]:


dataset[0]


# In[ ]:


training_args = TrainingArguments(
    output_dir="/scratch/venkatesan.vi/llama_results",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    learning_rate=2e-04,
    num_train_epochs=1,
    logging_steps=10,
    save_strategy="steps",
    save_steps=50,
    fp16=True,    
    bf16=False,
    tf32=False,
    push_to_hub=False,
    report_to="none"
)

peft_config = LoraConfig(
	r=16,
	lora_alpha=32,
	target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
	lora_dropout=0.05,
	bias="none",
	task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)

# In[ ]:


trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    tokenizer=tokenizer,
    dataset_text_field="text",
    max_seq_length=512,
    packing=False
)


# In[ ]:


# import gc

# if 'trainer' in locals():
#     del trainer

# gc.collect()

# torch.cuda.empty_cache()

# if 'model' in locals():
#     model.zero_grad(set_to_none=True)

# print(torch.cuda.memory_allocated() / 1024**2)
# print(torch.cuda.memory_reserved() / 1024**2)


# In[ ]:


trainer.train()


# In[ ]:





