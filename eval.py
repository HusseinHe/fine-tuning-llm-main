import json
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# Load model and tokenizer
model_name = "openchat/openchat-3.5-1210"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model: {model_name} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32, device_map="auto")

generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if device == "cuda" else -1)

# Scoring prompt template
def build_prompt(query, ground_truth, llm_response):
    return f"""You are a strict evaluator. Based on the user query, the ground truth answer, and the LLM response, evaluate the LLM response using two criteria: Helpfulness and Accuracy.

Each score must be 0, 0.5, or 1, based on the following:

- Helpfulness
  - 0: The response is off-topic, misleading, or not useful.
  - 0.5: The response addresses the query but is partially helpful or incomplete.
  - 1: The response fully addresses the query and provides helpful information.

- Accuracy
  - 0: The response contains factual errors or contradicts the ground truth.
  - 0.5: The response is partially accurate but contains some minor mistakes or vague statements.
  - 1: The response is completely accurate and factually consistent with the ground truth.

---

Query:  
{query}

Ground Truth Answer:  
{ground_truth}

LLM Response:  
{llm_response}

---

Now evaluate:

Helpfulness:  
Accuracy:"""

# Load input data
with open("eval_DPO.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Process each sample
results = []
for idx, item in enumerate(data):
    prompt = build_prompt(item["messages"], item["ground_truth"], item["llm_response"])
    print(f"Evaluating sample {idx + 1}/{len(data)}...")

    response = generator(prompt, max_new_tokens=100, do_sample=False)[0]['generated_text']
    
    # Extract scores
    lines = response.split("\n")
    helpfulness = accuracy = None
    for line in lines:
        if "Helpfulness" in line:
            try:
                helpfulness = float(line.strip().split(":")[-1])
            except:
                helpfulness = None
        elif "Accuracy" in line:
            try:
                accuracy = float(line.strip().split(":")[-1])
            except:
                accuracy = None

    results.append({
        "query": item["messages"],
        "llm_response": item["llm_response"],
        "ground_truth": item["ground_truth"],
        "helpfulness_score": helpfulness,
        "accuracy_score": accuracy
    })

# Save output
with open("evaluated_responses.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("✅ Evaluation complete. Results saved to 'evaluated_responses.json'")
