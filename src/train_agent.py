import pandas as pd
import numpy as np
import re
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from sklearn.metrics import accuracy_score, f1_score


train_path = "data/train.csv"
df = pd.read_csv(train_path)

def build_prompt(row):
    prompt = f"Topic: {row['topic']}\n"
    prompt += f"Question: {row['problem_statement']}\nOptions:\n"
    for i in range(1, 6):
        opt_col = f"answer_option_{i}"
        if opt_col in row and pd.notna(row[opt_col]):
            prompt += f"{i}. {row[opt_col]}\n"
    prompt += "\nExplain your reasoning and then give the final correct option number."
    return prompt.strip()

def make_target_text(row):
    reasoning = row["solution"] if "solution" in row and pd.notna(row["solution"]) else ""
    return f"Option {row['correct_option_number']}. Reasoning: {reasoning}"

df["input_text"] = df.apply(build_prompt, axis=1)
df["target_text"] = df.apply(make_target_text, axis=1)

dataset = Dataset.from_pandas(df[["input_text", "target_text"]])
dataset = dataset.train_test_split(test_size=0.1, seed=42)
train_data, val_data = dataset["train"], dataset["test"]

print(f"✅ Loaded {len(train_data)} training and {len(val_data)} validation samples.")

model_name = "google/flan-t5-base"  
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def preprocess(examples):
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=512,
        truncation=True
    )
    labels = tokenizer(
        examples["target_text"],
        max_length=128,
        truncation=True
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_train = train_data.map(preprocess, batched=True)
tokenized_val = val_data.map(preprocess, batched=True)
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)


training_args = Seq2SeqTrainingArguments(
    output_dir="models/agent_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    num_train_epochs=3,
    predict_with_generate=True,
    generation_max_length=100,
    save_total_limit=2,
    fp16=True,
    logging_dir="./logs",
    logging_steps=50,
    report_to="none",
)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    labels = np.where(labels < 0, tokenizer.pad_token_id, labels)
    predictions = np.where(predictions < 0, tokenizer.pad_token_id, predictions)

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    def extract_option_num(text):
        match = re.search(r"(\d+)", text)
        return match.group(1) if match else ""

    pred_nums = [extract_option_num(p) for p in decoded_preds]
    label_nums = [extract_option_num(l) for l in decoded_labels]

    valid_pairs = [(p, l) for p, l in zip(pred_nums, label_nums) if p and l]
    if not valid_pairs:
        return {"accuracy": 0.0, "f1": 0.0}

    y_pred, y_true = zip(*valid_pairs)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    print("\n--- Sample Validation Predictions ---")
    for i in range(min(3, len(y_pred))):
        print(f"Pred: {decoded_preds[i][:80]} | True: {decoded_labels[i][:80]}")
    print("-------------------------------------")

    return {"accuracy": acc, "f1": f1}


trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

trainer.save_model("models/agent_model")
tokenizer.save_pretrained("models/agent_model")
print("\n✅ Model trained and saved at models/agent_model")


print("\n🔹 Generating validation predictions for inspection...")
preds = trainer.predict(tokenized_val)
safe_labels = np.where(preds.label_ids < 0, tokenizer.pad_token_id, preds.label_ids)
safe_preds = np.where(preds.predictions < 0, tokenizer.pad_token_id, preds.predictions)
decoded_preds = tokenizer.batch_decode(safe_preds, skip_special_tokens=True)
decoded_labels = tokenizer.batch_decode(safe_labels, skip_special_tokens=True)

val_results = pd.DataFrame({
    "input_text": val_data["input_text"],
    "true_answer": decoded_labels,
    "predicted_answer": decoded_preds
})
val_results.to_csv("validation_results.csv", index=False)
print("✅ Validation results saved to validation_results.csv")
