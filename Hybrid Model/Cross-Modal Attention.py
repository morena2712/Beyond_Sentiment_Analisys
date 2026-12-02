import json
import pandas as pd
import torch
import gc
from transformers import AutoTokenizer, AutoModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Estrazione testuale in esecuzione su: {device}")

MODEL_PATHS = {
    "bopos": "huggingface/finetuned_BoPos/final",
    "fashion": "huggingface/finetuned_fashion/final",
    "fitness": "huggingface/finetuned_fitness/final",
    "food": "huggingface/finetuned_food/final"
}

def extract_text_features(text, tokenizer, model):
    if pd.isna(text) or not str(text).strip():
        return torch.zeros(128, 768), torch.zeros(768)
        
    inputs = tokenizer(
        str(text), 
        return_tensors="pt", 
        truncation=True, 
        padding="max_length", 
        max_length=128
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state

    v_seq = hidden_states.squeeze(0).cpu()
    v_cls = hidden_states[0, 0, :].cpu()
    return v_seq, v_cls

def encode_sentiment(sentiment_str, confidence):
    conf = float(confidence) if not pd.isna(confidence) else 0.0
    if sentiment_str == "Negative":
        return torch.tensor([conf, 0.0, 0.0], dtype=torch.float32)
    elif sentiment_str == "Positive":
        return torch.tensor([0.0, 0.0, conf], dtype=torch.float32)
    else:
        return torch.tensor([0.0, conf, 0.0], dtype=torch.float32)


extracted_text_dataset = []

for domain, model_path in MODEL_PATHS.items():
    domain_df = df_master[df_master["domain"] == domain]
    if domain_df.empty:
        continue
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        text_model = AutoModel.from_pretrained(model_path).to(device)
        text_model.eval()
    except Exception as e:
        continue
    
    for idx, row in domain_df.iterrows():
        v_comm_seq, v_comm_cls = extract_text_features(row["comment_text"], tokenizer, text_model)
      
        _, v_capt_cls = extract_text_features(row["caption"], tokenizer, text_model)

        v_sent = encode_sentiment(row["predicted_sentiment"], row["confidence_score"])
        
        extracted_text_dataset.append({
            "post_id": str(row["post_id"]),
            "comment_id": str(row["comment_id"]),
            "domain": domain,
            "influencer_type": row["influencer_type"],
            "comment_text": row["comment_text"],
            "predicted_sentiment": row["predicted_sentiment"],
            
            "v_comm_seq": v_comm_seq,
            "v_comm_cls": v_comm_cls,
            "v_capt_cls": v_capt_cls,
            "v_sent": v_sent
        })
        
    del text_model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

save_path = "text_features_cache.pt"
torch.save(extracted_text_dataset, save_path)
