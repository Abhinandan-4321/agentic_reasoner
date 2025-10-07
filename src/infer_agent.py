import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_path = "models/agent_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

df_test = pd.read_csv("data/test.csv")

def build_prompt(row):
    prompt = f"Topic: {row['topic']}\n"
    prompt += f"Question: {row['problem_statement']}\nOptions:\n"
    for i in range(1, 6):
        opt_col = f"answer_option_{i}"
        if opt_col in row and pd.notna(row[opt_col]):
            prompt += f"{i}. {row[opt_col]}\n"
    return prompt.strip()

preds = []
for _, row in df_test.iterrows():
    prompt = build_prompt(row)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_new_tokens=10)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    preds.append(answer)

df_test["predicted_option"] = preds
df_test.to_csv("output.csv", index=False)
print("✅ Predictions saved to output.csv")
