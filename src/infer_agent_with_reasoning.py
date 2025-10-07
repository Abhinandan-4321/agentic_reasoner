import re
import pandas as pd
from tqdm import tqdm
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
    prompt += (
        "\nExplain your reasoning step-by-step, "
        "and then give the final correct option number as 'Option X'."
    )
    return prompt.strip()

predicted_options = []
reasoning_texts = []

print("🔹 Generating predictions with reasoning...")
for _, row in tqdm(df_test.iterrows(), total=len(df_test)):
    prompt = build_prompt(row)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_new_tokens=150)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Extract predicted option number (handle various answer phrasings)
    match = re.search(r"option\s*(\d)", response.lower())
    if not match:
        match = re.search(r"answer\s*[:\-]?\s*(\d)", response.lower())
    if not match:
        match = re.search(r"\b(\d)\b", response)
    predicted_option = match.group(1) if match else ""

    predicted_options.append(predicted_option)
    reasoning_texts.append(response)

output_df = pd.DataFrame({
    "topic": df_test["topic"],
    "problem_statement": df_test["problem_statement"],
    "solution": reasoning_texts,
    "correct option": predicted_options,
})

output_path = "output.csv"
output_df.to_csv(output_path, index=False)
print(f"\n✅ Output file saved as {output_path} in expected format.")
print("📄 Preview:\n", output_df.head())
