from fbri.package_managers.huggingface import hf_download_repo
hf_download_repo(repo="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", revision="main", output_dir=None)

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

model_name="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
model_path=f"/home/jovyan/huggingface/{model_name}/main"

tokenizer=AutoTokenizer.from_pretrained(model_path)
model=AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

import os
import sys

os.environ["USE_TF"]="0"
os.environ["USE_TORCH"]="1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"

import keras
keras.__version__="2.15.0"
sys.modules["tf_keras"]= keras

###############################
##       BOPOS ANALYSIS      ##

# Sampling for manual labeling

import json
import random
random.seed(42)

with open("commenti_micro_BoPos.json", "r") as f:
    micro_data=json.load(f)

with open("commenti_macro_BoPos.json","r") as f:
    macro_data=json.load(f)

clean_micro=[item for item in micro_data if isinstance(item,dict) and "text" in item]
clean_macro=[item for item in macro_data if isinstance(item,dict) and "text" in item]

sampled_micro=random.sample(clean_micro, 258)
sampled_macro=random.sample(clean_macro, 42)

for item in sampled_macro:
    item["label"]=None
    item["origin"]="macro"

for item in sampled_micro:
    item["label"]=None
    item["origin"]="micro"

combined_300=sampled_macro+sampled_micro
random.shuffle(combined_300)
output_file_path="BoPos_manually_labeled_300.json"
with open (output_file_path, "w") as f:
    json.dump(combined_300,f,indent=4)


# First fine-tune

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn as nn
from transformers import get_scheduler
from tqdm.auto import tqdm

with open("BoPos_manually_labeled_300.json", "r") as f:
    raw_data=json.load(f)

ordered_labels=[2,2,2,2,2,0,2,2,0,2,2,1,2,2,2,2,2,1,2,2,0,2,2,2,2,2,2,2,0,2,2,2,1,2,2,2,1,2,2,1,2,2,2,2,2,1,2,2,2,1,2,2,1,2,2,2,1,0,2,2,2,2,2,1,2,2,2,0,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,2,0,1,2,2,2,2,1,2,1,2,2,2,2,1,1,1,0,2,2,2,2,2,2,2,1,0,2,2,2,2,2,1,2,2,2,2,2,2,2,2,1,1,2,1,2,2,2,2,2,0,2,2,2,2,2,2,2,2,0,2,1,2,2,2,2,1,2,2,1,2,2,1,2,2,2,2,2,2,2,0,2,2,2,2,2,1,2,2,2,2,2,2,2,2,1,2,2,1,2,2,2,1,2,2,2,2,0,2,0,1,2,1,2,2,1,2,2,2,2,2,1,2,2,2,2,2,1,2,2,1,2,1,1,0,2,2,2,2,2,2,1,2,2,1,2,0,2,2,2,2,1,2,1,2,2,2,2,2,2,2,2,1,0,2,2,2,2,2,1,2,2,0,2,2,2,0,0,2,2,2,2,2,2,2,2,2,1,1,2,0,2,2,1,2,2,2,2,2,2,2,2,2,1,1,0,2,2,2,2,2,2,1,2,2,2,2]

text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

combined=list(zip(text1, clean_labels1))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
num_epochs = 6
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    name="linear", 
    optimizer=optimizer, 
    num_warmup_steps=0, 
    num_training_steps=num_training_steps
)

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
    
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_BoPos/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# First analysis

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "huggingface/finetuned_BoPos/final" 

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}

with open("commenti_macro_BoPos.json", "r") as f:
    data_macro = json.load(f)

with open ("commenti_micro_BoPos.json", "r") as f:
    data_micro = json.load(f)
    
combined_data= data_micro+data_macro

results = []

print(f"Running sentiment analysis on {len(combined_data)} comments...")
for item in tqdm(combined_data, desc="Analyzing"):
    if not isinstance(item, dict) or 'text' not in item:
        continue
        
    text = item['text']
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    top_prob, top_id = torch.max(probs, dim=-1)
    
    predicted_class_id = top_id.item()
    score = top_prob.item()
    
    predicted_label = id2label[predicted_class_id]
    
    item['predicted_sentiment'] = predicted_label
    item['confidence_score'] = score
    results.append(item)

output_filename = "BoPos_analyzed.json"
with open(output_filename, "w") as f:
    json.dump(results, f, indent=4)

# Second manual labeling on Negative and Neutral comments

with open("BoPos_analyzed.json", "r") as f:
    analyzed_data = json.load(f)
    
hard_comments = [
    item['text'] for item in analyzed_data 
    if item['predicted_sentiment'] in ['Neutral', 'Negative']
]

random.seed(42)
sample_to_label = random.sample(hard_comments, min(150, len(hard_comments)))

print(f"Total Neutral/Negative predictions found: {len(hard_comments)}")

for i, text in enumerate(sample_to_label):
    print(f"[{i}] {text}")

ordered_labels_2=[2,2,2,1,2,1,0,0,2,1,1,1,0,1,0,1,2,2,1,2,2,1,1,2,1,0,1,1,1,1,1,1,0,1,2,2,1,1,2,1,1,1,2,1,2,1,1,2,0,1,0,1,2,2,2,1,1,1,1,1,1,1,0,2,1,1,1,2,1,2,2,1,0,1,1,2,2,2,1,1,2,1,2,1,1,1,1,1,2,0,1,2,1,1,1,2,2,1,1,0,1,2,0,1,0,2,2,1,0,0,1,1,1,1,1,0,0,2,1,2,2,1,2,1,1,0,1,1,1,1,2,1,2,1,1,2,1,2,2,1,1,1,1,2,0,1,1,2,1,1]

# Second fine-tune, adding the manually labeled Negative/Neutral comments

with open("BoPos_manually_labeled_300.json", "r") as f:
    raw_data=json.load(f)

ordered_labels=[2,2,2,2,2,0,2,2,0,2,2,1,2,2,2,2,2,1,2,2,0,2,2,2,2,2,2,2,0,2,2,2,1,2,2,2,1,2,2,1,2,2,2,2,2,1,2,2,2,1,2,2,1,2,2,2,1,0,2,2,2,2,2,1,2,2,2,0,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,2,0,1,2,2,2,2,1,2,1,2,2,2,2,1,1,1,0,2,2,2,2,2,2,2,1,0,2,2,2,2,2,1,2,2,2,2,2,2,2,2,1,1,2,1,2,2,2,2,2,0,2,2,2,2,2,2,2,2,0,2,1,2,2,2,2,1,2,2,1,2,2,1,2,2,2,2,2,2,2,0,2,2,2,2,2,1,2,2,2,2,2,2,2,2,1,2,2,1,2,2,2,1,2,2,2,2,0,2,0,1,2,1,2,2,1,2,2,2,2,2,1,2,2,2,2,2,1,2,2,1,2,1,1,0,2,2,2,2,2,2,1,2,2,1,2,0,2,2,2,2,1,2,1,2,2,2,2,2,2,2,2,1,0,2,2,2,2,2,1,2,2,0,2,2,2,0,0,2,2,2,2,2,2,2,2,2,1,1,2,0,2,2,1,2,2,2,2,2,2,2,2,2,1,1,0,2,2,2,2,2,2,1,2,2,2,2]

text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

text2=sample_to_label
clean_labels2=ordered_labels_2
all_pairs = list(zip(text1, clean_labels1))+list(zip(text2,clean_labels2))

deduplicated={text:label for text,label in all_pairs}

final_texts=list(deduplicated.keys())
final_labels=list(deduplicated.values())

combined=list(zip(final_texts,final_labels))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
num_epochs = 6
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    name="linear", 
    optimizer=optimizer, 
    num_warmup_steps=0, 
    num_training_steps=num_training_steps
)

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
    
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_BoPos/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# Re-run code for the Sentiment Analysis


###############################
##     FITNESS ANALYSIS      ##

# Sampling for manual labeling

with open("commenti_micro_fitness.json", "r") as f:
    micro_data=json.load(f)

with open("commenti_macro_fitness.json","r") as f:
    macro_data=json.load(f)

clean_micro=[item for item in micro_data if isinstance(item,dict) and "text" in item]
clean_macro=[item for item in macro_data if isinstance(item,dict) and "text" in item]

sampled_micro=random.sample(clean_micro, 50)
sampled_macro=random.sample(clean_macro, 250)

for item in sampled_macro:
    item["label"]=None
    item["origin"]="macro"

for item in sampled_micro:
    item["label"]=None
    item["origin"]="micro"

combined_300=sampled_macro+sampled_micro
random.shuffle(combined_300)
output_file_path="fitness_manually_labeled_300.json"
with open (output_file_path, "w") as f:
    json.dump(combined_300,f,indent=4)

# First fine-tune

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn as nn
from transformers import get_scheduler
from tqdm.auto import tqdm

with open("fitness_manually_labeled_300.json", "r") as f:
    raw_data = json.load(f)

ordered_labels=[2,2,2,1,2,1,1,0,1,1,2,1,2,1,1,1,2,2,2,1,1,1,1,1,1,1,1,2,2,1,1,1,1,1,1,1,2,1,2,1,1,2,0,1,2,1,2,2,0,1,2,1,2,2,1,1,1,1,0,2,1,2,1,1,0,1,1,1,1,1,2,2,0,1,1,1,0,2,1,1,2,2,1,1,1,1,1,2,0,1,2,1,1,2,2,2,0,2,1,1,2,1,2,1,1,0,1,1,2,0,1,2,1,0,2,2,2,1,1,2,1,1,0,1,1,1,1,2,1,2,1,1,2,2,1,2,2,1,0,1,1,1,1,1,2,1,1,2,1,1,1,1,0,2,2,1,1,2,1,2,2,2,1,2,2,1,2,1,1,2,1,1,2,2,2,0,2,1,2,1,2,1,2,1,1,2,1,2,2,1,1,2,0,2,2,1,1,0,2,1,1,0,1,2,2,0,0,1,1,2,2,0,1,2,1,0,0,2,2,1,1,0,2,0,1,1,2,1,2,1,2,1,1,1,2,1,2,1,1,1,0,1,0,1,2,2,2,2,1,2,1,1,1,2,1,1,2,0,2,2,2,0,1,2,1,2,2,0,1,2,1,2,1,2,0,2,0,2,1,1,2,1,1,1,1,2,1,2,1,1,2,2,2,1,2,1,0,1,2,1,2]

text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

combined=list(zip(text1, clean_labels1))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=2e-5)
num_epochs = 4
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    name="linear", 
    optimizer=optimizer, 
    num_warmup_steps=0, 
    num_training_steps=num_training_steps
)

print(f"Starting training on {device}...")

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
    
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_fitness/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# First Analysis

device = torch.device("cpu")
model_path = "huggingface/finetuned_fitness/final" 

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}

with open("commenti_macro_fitness.json", "r") as f:
    data_macro = json.load(f)

with open ("commenti_micro_fitness.json", "r") as f:
    data_micro = json.load(f)
    
combined_data= data_micro+data_macro

results = []

print(f"Running sentiment analysis on {len(combined_data)} comments...")
for item in tqdm(combined_data, desc="Analyzing"):
    if not isinstance(item, dict) or 'text' not in item:
        continue
        
    text = item['text']
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    top_prob, top_id = torch.max(probs, dim=-1)
    
    predicted_class_id = top_id.item()
    score = top_prob.item()
    
    predicted_label = id2label[predicted_class_id]
    
    item['predicted_sentiment'] = predicted_label
    item['confidence_score'] = score
    results.append(item)

output_filename = "fitness_analyzed.json"
with open(output_filename, "w") as f:
    json.dump(results, f, indent=4)

# Second manual labeling on Negative and Neutral comments

with open("fitness_analyzed.json", "r") as f:
    analyzed_data = json.load(f)
    
hard_comments = [
    item['text'] for item in analyzed_data 
    if item['predicted_sentiment'] in ['Neutral', 'Negative']
]

random.seed(42)
sample_to_label = random.sample(hard_comments, min(150, len(hard_comments)))

print(f"Total Neutral/Negative predictions found: {len(hard_comments)}")

for i, text in enumerate(sample_to_label):
    print(f"[{i}] {text}")

ordered_labels_2=[1,2,1,1,1,1,1,1,0,2,2,1,1,2,2,2,1,0,1,0,1,0,1,0,0,1,1,1,0,1,1,1,1,0,1,1,2,1,1,2,1,1,1,1,2,1,1,1,1,1,1,1,1,1,0,2,2,2,1,1,1,1,1,2,1,1,2,2,1,2,1,1,1,1,1,1,2,2,1,1,1,2,1,1,0,1,2,1,1,2,1,1,1,1,1,1,1,1,2,1,1,2,2,2,1,2,1,0,1,1,1,1,2,1,1,1,2,0,1,1,2,1,2,1,1,1,1,0,1,1,2,2,1,1,2,1,2,2,0,2,1,1,1,1,1,1,1,1,1,1]

# Second fine-tune, adding the manually labeled Negative/Neutral comments

with open("fitness_manually_labeled_300.json", "r") as f:
    raw_data = json.load(f)

ordered_labels=[2,2,2,1,2,1,1,0,1,1,2,1,2,1,1,1,2,2,2,1,1,1,1,1,1,1,1,2,2,1,1,1,1,1,1,1,2,1,2,1,1,2,0,1,2,1,2,2,0,1,2,1,2,2,1,1,1,1,0,2,1,2,1,1,0,1,1,1,1,1,2,2,0,1,1,1,0,2,1,1,2,2,1,1,1,1,1,2,0,1,2,1,1,2,2,2,0,2,1,1,2,1,2,1,1,0,1,1,2,0,1,2,1,0,2,2,2,1,1,2,1,1,0,1,1,1,1,2,1,2,1,1,2,2,1,2,2,1,0,1,1,1,1,1,2,1,1,2,1,1,1,1,0,2,2,1,1,2,1,2,2,2,1,2,2,1,2,1,1,2,1,1,2,2,2,0,2,1,2,1,2,1,2,1,1,2,1,2,2,1,1,2,0,2,2,1,1,0,2,1,1,0,1,2,2,0,0,1,1,2,2,0,1,2,1,0,0,2,2,1,1,0,2,0,1,1,2,1,2,1,2,1,1,1,2,1,2,1,1,1,0,1,0,1,2,2,2,2,1,2,1,1,1,2,1,1,2,0,2,2,2,0,1,2,1,2,2,0,1,2,1,2,1,2,0,2,0,2,1,1,2,1,1,1,1,2,1,2,1,1,2,2,2,1,2,1,0,1,2,1,2]

text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

text2=sample_to_label
clean_labels2=ordered_labels_2
all_pairs = list(zip(text1, clean_labels1))+list(zip(text2,clean_labels2))

deduplicated={text:label for text,label in all_pairs}

final_texts=list(deduplicated.keys())
final_labels=list(deduplicated.values())

combined=list(zip(final_texts,final_labels))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=2e-5)
num_epochs = 4
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    name="linear", 
    optimizer=optimizer, 
    num_warmup_steps=0, 
    num_training_steps=num_training_steps
)

print(f"Starting training on {device}...")

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
    
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_fitness/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# Re-run code for the Sentiment Analysis


###############################
##       FOOD ANALYSIS       ##

# Sampling for manual labeling

with open("commenti_micro_food.json", "r") as f:
    micro_data=json.load(f)

with open("commenti_macro_food.json","r") as f:
    macro_data=json.load(f)

clean_micro=[item for item in micro_data if isinstance(item,dict) and "text" in item]
clean_macro=[item for item in macro_data if isinstance(item,dict) and "text" in item]

sampled_micro=random.sample(clean_micro, 15)
sampled_macro=random.sample(clean_macro,285)

for item in sampled_macro:
    item["label"]=None
    item["origin"]="macro"

for item in sampled_micro:
    item["label"]=None
    item["origin"]="micro"

combined_300=sampled_macro+sampled_micro
random.shuffle(combined_300)
output_file_path="Food_manually_labeled_300.json"
with open (output_file_path, "w") as f:
    json.dump(combined_300,f,indent=4)

# First fine-tune

with open("Food_manually_labeled_300.json", "r") as f:
   raw_data=json.load(f)

ordered_labels=[2,2,2,2,1,1,2,2,2,2,1,2,2,2,2,2,1,1,1,2,2,2,2,1,1,2,2,1,2,2,2,1,1,2,2,2,2,2,2,1,2,2,2,1,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,1,2,2,2,1,2,1,2,2,2,2,1,2,2,2,2,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,2,1,2,2,2,2,1,2,1,2,2,1,2,2,2,2,1,2,2,2,2,2,2,2,2,1,2,2,2,0,2,1,2,2,2,2,2,2,1,2,2,2,2,2,2,2,2,2,1,1,2,2,1,1,1,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,1,2,2,2,2,1,2,1,2,2,2,2,2,2,2,2,2,2,2,2,1,2,1,1,1,2,0,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,2,2,2,2,2,2,1,2,1,1,2,1,2,2,2,2,2,1,1,2,2,2,2,2,2,2,2,2,2,1,2,2,2,1,1,2,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2,2,1,2,1,2,2,1,2,2,2,2,2,2,2,2,1,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2]

text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

combined=list(zip(text1, clean_labels1))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt")
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=2e-5)
num_epochs = 6
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

print(f"Starting training on {device}...")

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
    
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_food/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# First analysis

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "huggingface/finetuned_food/final" 

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}

with open("commenti_macro_food.json", "r") as f:
    data_macro = json.load(f)

with open ("commenti_micro_food.json", "r") as f:
    data_micro = json.load(f)
    
combined_data= data_micro+data_macro

results = []

print(f"Running sentiment analysis on {len(combined_data)} comments...")
for item in tqdm(combined_data, desc="Analyzing"):
    if not isinstance(item, dict) or 'text' not in item:
        continue
        
    text = item['text']
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    top_prob, top_id = torch.max(probs, dim=-1)
    
    predicted_class_id = top_id.item()
    score = top_prob.item()
    
    predicted_label = id2label[predicted_class_id]
    
    item['predicted_sentiment'] = predicted_label
    item['confidence_score'] = score
    results.append(item)

output_filename = "food_analyzed.json"
with open(output_filename, "w") as f:
    json.dump(results, f, indent=4)

# Second manul labeling on Negative and Neutral comments

with open("food_analyzed.json", "r") as f:
    analyzed_data = json.load(f)

hard_comments = [
    item['text'] for item in analyzed_data 
    if item['predicted_sentiment'] in ['Neutral', 'Negative']
]

random.seed(42)
sample_to_label = random.sample(hard_comments, min(150, len(hard_comments)))

print(f"Total Neutral/Negative predictions found: {len(hard_comments)}")

for i, text in enumerate(sample_to_label):
    print(f"[{i}] {text}")

ordered_labels_2=[2,1,2,1,1,1,0,1,1,1,2,2,0,1,1,0,1,1,2,1,2,1,2,1,1,1,1,1,2,2,1,2,2,1,1,1,2,1,1,2,1,1,2,1,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,1,1,1,2,1,2,2,1,1,2,1,1,2,1,2,1,1,1,1,2,1,2,1,1,1,1,1,2,1,1,0,1,1,1,1,1,2,1,1,1,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,1,1,2,1,2,1,1,1,1,1,2,1,1,1,2,2,1,1,1,1,2,1,1,2]

# Second fine-tune, adding manually labeled Negative/Neutral comments

with open("Food_manually_labeled_300.json", "r") as f:
    raw_data=json.load(f)

ordered_labels=[2,2,2,2,1,1,2,2,2,2,1,2,2,2,2,2,1,1,1,2,2,2,2,1,1,2,2,1,2,2,2,1,1,2,2,2,2,2,2,1,2,2,2,1,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,1,2,2,2,1,2,1,2,2,2,2,1,2,2,2,2,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,2,1,2,2,2,2,1,2,1,2,2,1,2,2,2,2,1,2,2,2,2,2,2,2,2,1,2,2,2,0,2,1,2,2,2,2,2,2,1,2,2,2,2,2,2,2,2,2,1,1,2,2,1,1,1,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,1,2,2,2,2,1,2,1,2,2,2,2,2,2,2,2,2,2,2,2,1,2,1,1,1,2,0,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,2,2,2,2,2,2,1,2,1,1,2,1,2,2,2,2,2,1,1,2,2,2,2,2,2,2,2,2,2,1,2,2,2,1,1,2,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2,2,1,2,1,2,2,1,2,2,2,2,2,2,2,2,1,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2]

text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

text2=sample_to_label
clean_labels2=ordered_labels_2
all_pairs = list(zip(text1, clean_labels1))+list(zip(text2,clean_labels2))

deduplicated={text:label for text,label in all_pairs}

final_texts=list(deduplicated.keys())
final_labels=list(deduplicated.values())

combined=list(zip(final_texts,final_labels))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt")
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=2e-5)
num_epochs = 6
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

print(f"Starting training on {device}...")

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
    
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_food/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# Re-run code for the Sentiment Analysis

###############################
##     FASHION ANALYSIS      ##

# Sampling for manual labeling

with open("commenti_micro_fashion.json", "r") as f:
    micro_data=json.load(f)

with open("commenti_macro_fashion.json","r") as f:
    macro_data=json.load(f)

clean_micro=[item for item in micro_data if isinstance(item,dict) and "text" in item]
clean_macro=[item for item in macro_data if isinstance(item,dict) and "text" in item]

sampled_micro=random.sample(clean_micro, 207)
sampled_macro=random.sample(clean_macro,93)

for item in sampled_macro:
    item["label"]=None
    item["origin"]="macro"

for item in sampled_micro:
    item["label"]=None
    item["origin"]="micro"

combined_300=sampled_macro+sampled_micro
random.shuffle(combined_300)
output_file_path="Fashion_manually_labeled_300.json"
with open (output_file_path, "w") as f:
    json.dump(combined_300,f,indent=4)

# First fine-tune

with open("Fashion_manually_labeled_300.json", "r") as f:
    raw_data=json.load(f)

ordered_labels=[1,2,1,2,2,2,2,2,2,1,2,2,2,2,2,1,2,1,2,2,0,2,2,1,2,2,2,2,2,1,1,2,2,2,1,2,2,2,2,2,2,1,2,2,2,2,1,2,0,2,2,2,1,2,2,1,2,2,1,2,1,2,2,2,2,1,2,2,2,2,2,1,2,2,2,2,1,2,2,2,1,0,2,1,2,2,2,2,2,1,2,1,2,2,2,2,2,2,2,1,2,2,2,2,1,2,2,0,1,2,1,1,1,0,2,2,2,2,1,2,2,2,1,1,1,2,1,2,2,2,2,2,2,2,2,0,2,2,0,2,2,2,2,2,2,2,2,2,2,2,1,1,0,2,2,1,1,1,2,1,2,1,1,2,0,1,2,1,2,2,2,2,2,2,2,2,1,2,2,2,2,1,1,2,2,2,2,1,2,2,2,1,1,2,2,2,1,2,2,2,2,1,2,1,2,2,1,2,2,2,2,2,0,2,2,2,2,2,1,2,2,2,0,2,2,2,2,1,2,2,1,2,2,2,1,2,2,2,2,2,2,2,2,1,2,2,1,1,2,1,2,0,2,2,2,2,2,1,2,1,1,0,2,2,2,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,1,2,2,2,1,2,2,2,1,0,1,1,2]
text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

combined=list(zip(text1, clean_labels1))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt")
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=1e-5)
num_epochs = 6
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

print(f"Starting training on {device}...")

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
        
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_fashion/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# First Analysis

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "huggingface/finetuned_fashion/final" 

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}

with open("commenti_macro_fashion.json", "r") as f:
    data_macro = json.load(f)

with open ("commenti_micro_fashion.json", "r") as f:
    data_micro = json.load(f)
    
combined_data= data_micro+data_macro

results = []

print(f"Running sentiment analysis on {len(combined_data)} comments...")
for item in tqdm(combined_data, desc="Analyzing"):
    if not isinstance(item, dict) or 'text' not in item:
        continue
        
    text = item['text']
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    top_prob, top_id = torch.max(probs, dim=-1)
    
    predicted_class_id = top_id.item()
    score = top_prob.item()
    
    predicted_label = id2label[predicted_class_id]
    
    item['predicted_sentiment'] = predicted_label
    item['confidence_score'] = score
    results.append(item)

output_filename = "fashion_analyzed.json"
with open(output_filename, "w") as f:
    json.dump(results, f, indent=4)

# Second manual labeling on Negative and Neutral comments

with open("fashion_analyzed.json", "r") as f:
    analyzed_data = json.load(f)

hard_comments = [
    item['text'] for item in analyzed_data 
    if item['predicted_sentiment'] in ['Neutral', 'Negative']
]

random.seed(42)
sample_to_label= random.sample(hard_comments, min(150, len(hard_comments)))

print(f"Total Neutral/Negative predictions found: {len(hard_comments)}")

for i, text in enumerate(sample_to_label):
    print(f"[{i}] {text}")

ordered_labels_2=[0,2,2,2,2,2,2,1,1,1,1,2,2,2,2,0,2,2,2,2,2,1,0,2,2,1,2,2,2,1,2,1,1,1,2,0,0,2,1,2,0,1,1,2,1,2,1,2,1,2,0,2,2,1,1,2,2,2,2,2,1,2,1,1,1,1,2,2,2,2,1,1,1,2,2,2,2,2,2,0,2,0,1,1,2,1,2,1,1,2,0,2,1,2,2,1,1,1,2,2,2,2,2,1,2,2,2,2,1,1,2,2,2,1,2,1,1,2,1,2,2,1,1,1,1,1,2,0,1,1,2,2,2,2,1,2,1,2,2,1,1,0,2,1,0,2,2,1,2,0]

# Second fine-tune, adding manually labeled Negative/Neutral comments

with open("Fashion_manually_labeled_300.json", "r") as f:
    raw_data=json.load(f)

ordered_labels=[1,2,1,2,2,2,2,2,2,1,2,2,2,2,2,1,2,1,2,2,0,2,2,1,2,2,2,2,2,1,1,2,2,2,1,2,2,2,2,2,2,1,2,2,2,2,1,2,0,2,2,2,1,2,2,1,2,2,1,2,1,2,2,2,2,1,2,2,2,2,2,1,2,2,2,2,1,2,2,2,1,0,2,1,2,2,2,2,2,1,2,1,2,2,2,2,2,2,2,1,2,2,2,2,1,2,2,0,1,2,1,1,1,0,2,2,2,2,1,2,2,2,1,1,1,2,1,2,2,2,2,2,2,2,2,0,2,2,0,2,2,2,2,2,2,2,2,2,2,2,1,1,0,2,2,1,1,1,2,1,2,1,1,2,0,1,2,1,2,2,2,2,2,2,2,2,1,2,2,2,2,1,1,2,2,2,2,1,2,2,2,1,1,2,2,2,1,2,2,2,2,1,2,1,2,2,1,2,2,2,2,2,0,2,2,2,2,2,1,2,2,2,0,2,2,2,2,1,2,2,1,2,2,2,1,2,2,2,2,2,2,2,2,1,2,2,1,1,2,1,2,0,2,2,2,2,2,1,2,1,1,0,2,2,2,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,2,2,2,2,1,1,2,2,2,1,2,2,2,1,0,1,1,2]
text1=[item["text"] for item in raw_data][:len(ordered_labels)]
clean_labels1=ordered_labels

text2=sample_to_label
clean_labels2=ordered_labels_2

all_pairs = list(zip(text1, clean_labels1))+list(zip(text2,clean_labels2))

deduplicated={text:label for text,label in all_pairs}

final_texts=list(deduplicated.keys())
final_labels=list(deduplicated.values())

combined=list(zip(final_texts,final_labels))
random.seed(42)
random.shuffle(combined)

split_idx = int(len(combined) * 0.8)
train_data = combined[:split_idx]
test_data = combined[split_idx:]

class TextClassificationDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=128):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        text, label = self.data_list[idx]
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt")
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

tokenizer = AutoTokenizer.from_pretrained(model_path)

train_dataset = TextClassificationDataset(train_data, tokenizer)
eval_dataset = TextClassificationDataset(test_data, tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

total_train=len(train_data)
train_labels_only=[label for _, label in train_data]

neg_count=train_labels_only.count(0)
neu_count=train_labels_only.count(1)
pos_count=train_labels_only.count(2)

w_neg=total_train/(3*neg_count) if neg_count>0 else 1.0
w_neu=total_train/(3*neu_count) if neu_count>0 else 1.0
w_pos=total_train/(3*pos_count) if pos_count>0 else 1.0

calculated_weights=[w_neg, w_neu, w_pos]
class_weights=torch.tensor(calculated_weights,dtype=torch.float).to(device)
loss_fct= nn.CrossEntropyLoss(weight=class_weights)

train_dataloader = DataLoader(train_dataset, batch_size=20, shuffle=True)
eval_dataloader = DataLoader(eval_dataset, batch_size=20)

optimizer = AdamW(model.parameters(), lr=1e-5)
num_epochs = 6
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

print(f"Starting training on {device}...")

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch + 1} / {num_epochs} ---")

    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        logits=outputs.logits
        loss=loss_fct(logits, batch["labels"])
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()        
    avg_train_loss = total_train_loss / len(train_dataloader)
        
    model.eval()
    total_eval_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}        
        with torch.no_grad():
            outputs = model(**batch)            
        logits=outputs.logits
        loss = loss_fct(logits,batch["labels"])
        total_eval_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        correct_predictions += (predictions == batch["labels"]).sum().item()
        total_predictions += batch["labels"].size(0)
        
    avg_eval_loss = total_eval_loss / len(eval_dataloader)
    accuracy = correct_predictions / total_predictions
    
    print(f"Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_eval_loss:.4f} | Accuracy: {accuracy:.4f}")

output_dir = f"huggingface/finetuned_fashion/final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

# Re-run code for the Sentiment Analysis
