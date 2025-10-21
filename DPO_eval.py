import json
import os
import torch
from transformers import BartTokenizer, BartForConditionalGeneration
from openai import OpenAI
from typing import List, Dict, Any
import numpy as np
from tqdm import tqdm

class BARTScorer:
    """BART Score implementation for semantic similarity evaluation."""
    
    def __init__(self, model_name='facebook/bart-large-cnn', device=None):
        """Initialize BART scorer with specified model."""
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading BART model on {self.device}...")
        
        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        print("BART model loaded successfully!")
    
    def score(self, source_texts: List[str], target_texts: List[str], batch_size: int = 8) -> List[float]:
        """
        Calculate BART scores for pairs of texts.
        
        Args:
            source_texts: List of source texts (LLM responses)
            target_texts: List of target texts (ground truth)
            batch_size: Batch size for processing
            
        Returns:
            List of BART scores (higher is better)
        """
        scores = []
        
        # Process in batches
        for i in tqdm(range(0, len(source_texts), batch_size), desc="Computing BART scores"):
            batch_sources = source_texts[i:i + batch_size]
            batch_targets = target_texts[i:i + batch_size]
            
            batch_scores = self._compute_batch_scores(batch_sources, batch_targets)
            scores.extend(batch_scores)
        
        return scores
    
    def _compute_batch_scores(self, source_texts: List[str], target_texts: List[str]) -> List[float]:
        """Compute BART scores for a batch of text pairs."""
        scores = []
        
        for source, target in zip(source_texts, target_texts):
            # Tokenize inputs
            source_tokens = self.tokenizer(
                source, 
                max_length=1024, 
                truncation=True, 
                padding=True, 
                return_tensors='pt'
            ).to(self.device)
            
            target_tokens = self.tokenizer(
                target, 
                max_length=1024, 
                truncation=True, 
                padding=True, 
                return_tensors='pt'
            ).to(self.device)
            
            with torch.no_grad():
                # Get encoder representations
                source_encoder_outputs = self.model.model.encoder(**source_tokens)
                target_encoder_outputs = self.model.model.encoder(**target_tokens)
                
                # Calculate similarity using cosine similarity of pooled representations
                source_pooled = source_encoder_outputs.last_hidden_state.mean(dim=1)
                target_pooled = target_encoder_outputs.last_hidden_state.mean(dim=1)
                
                # Cosine similarity
                cos_sim = torch.nn.functional.cosine_similarity(
                    source_pooled, target_pooled, dim=1
                )
                
                scores.append(cos_sim.item())
        
        return scores
    
    def score_single(self, source_text: str, target_text: str) -> float:
        """Calculate BART score for a single pair of texts."""
        return self.score([source_text], [target_text])[0]

def load_json_data(file_path: str) -> List[Dict[str, Any]]:
    """Load JSON data from file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {file_path}")
        return []

def save_json_data(data: List[Dict[str, Any]], output_path: str):
    """Save processed data to JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {output_path}")

def create_evaluation_prompt(user_content: str, assistant_content: str, llm_response: str) -> str:
    """Create the system prompt for evaluation."""
    return f"""You are an expert AI response evaluator tasked with scoring LLM responses for reinforcement learning training. Your role is to objectively assess the quality of AI-generated responses based on two key criteria: helpfulness and accuracy.

**EVALUATION CRITERIA:**

**Helpfulness Score (0, 0.5, or 1):**
- 1.0: Response directly addresses the user's question/request, provides comprehensive information, and is well-structured and easy to understand
- 0.5: Response partially addresses the user's needs but lacks some detail, clarity, or completeness, and does not fully answer the user's question and/or has irrelevant information
- 0.0: Response fails to address the user's question, is irrelevant, or provides no useful information

**Accuracy Score (0, 0.5, or 1):**
- 1.0: All factual information is correct, logical reasoning is sound, and no errors or misleading statements are present
- 0.5: The response contains correct information but may include irrelevant details, minor inaccuracies, or lacks some information.
- 0.0: Contains significant factual errors, logical flaws, or misleading information that could harm or misinform the user

**EVALUATION CONTEXT:**
- User Query: "{user_content}"

- Reference Response: "{assistant_content}"

- LLM Response to Evaluate: "{llm_response}"

**INSTRUCTIONS:**
1. Compare the LLM response against the user's original query and the reference response
2. Evaluate both helpfulness and accuracy independently
3. Consider the context and intent of the user's question
4. Be objective and consistent in your scoring
5. Use the evaluate function to record your scores

**IMPORTANT NOTES:**
- Score based on the response's merit, not just similarity to the reference
- A response can be helpful even if it differs from the reference, as long as it serves the user's needs
- Consider whether the response could lead to harmful outcomes if accuracy is compromised
- If the response is not helpful or accurate, assign a score of 0 for both criteria
Please evaluate the LLM response and call the evaluate function with your helpfulness_score and accuracy_score.
"""

def setup_tools():
    """Define the tool functions for LLM."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "evaluate",
                "description": "Used to record the evaluation scores of the LLM response.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "helpfulness_score": {
                            "type": "number",
                            "description": "Score indicating how helpful the LLM response is, the scores are either 0, 0.5 or 1",
                            "enum": [0, 0.5, 1]
                        },
                        "accuracy_score": {
                            "type": "number",
                            "description": "Score indicating how accurate the LLM response is, the scores are either 0, 0.5 or 1",
                            "enum": [0, 0.5, 1]
                        }
                    },
                    "required": ["helpfulness_score" , "accuracy_score"]
                }
            }
        }
    ]
    return tools

def process_evaluation_response(response, original_data: Dict[str, Any]) -> Dict[str, Any]:
    """Process the evaluation response and update the data accordingly."""
    updated_data = original_data.copy()
    
    # Check if tools were called
    if hasattr(response, 'choices') and response.choices[0].message.tool_calls:
        tool_call = response.choices[0].message.tool_calls[0]
        function_name = tool_call.function.name
        
        if function_name == "evaluate":
            # LLM response needs correction
            try:
                arguments = json.loads(tool_call.function.arguments)
                helpfulness_score = arguments.get("helpfulness_score", "")
                accuracy_score = arguments.get("accuracy_score", "")
                updated_data["helpfulness_score"] = helpfulness_score
                updated_data["accuracy_score"] = accuracy_score
                print(f"✓ Response evaluated - Helpfulness: {helpfulness_score}, Accuracy: {accuracy_score}")
            except json.JSONDecodeError:
                print("⚠️  Error parsing tool arguments, using original assistant content")
                updated_data["helpfulness_score"] = "0"
                updated_data["accuracy_score"] = "0"
    else:
        # No tool call made, fallback to original assistant content
        print("⚠️  No tool call detected, using original assistant content")
        updated_data["correct_response"] = original_data["assistant_content"]
    
    return updated_data

def evaluate_llm_responses_with_bart(input_file: str, output_file: str = None, use_llm_judge: bool = True):
    """Main function to evaluate LLM responses using both BART score and optional LLM judge."""
    
    # Initialize BART scorer
    bart_scorer = BARTScorer()
    
    # Initialize OpenAI client (optional for LLM judge)
    client = None
    if use_llm_judge:
        client = OpenAI(base_url="http://192.168.1.11:1234/v1", api_key="lm-studio")
        MODEL = "qwen3-1.7b"
        tools = setup_tools()
    
    # Load input data
    data = load_json_data(input_file)
    if not data:
        return
    
    # Initialize score tracking
    score_stats = {
        'bart_scores': [],
        'helpfulness': {0: 0, 0.5: 0, 1: 0} if use_llm_judge else None,
        'accuracy': {0: 0, 0.5: 0, 1: 0} if use_llm_judge else None,
        'total_helpfulness': 0,
        'total_accuracy': 0
    }
    
    # Process each data point
    processed_data = []
    
    # Extract texts for batch BART scoring
    print("Extracting texts for BART scoring...")
    llm_responses = []
    ground_truths = []
    valid_indices = []
    
    for i, item in enumerate(data):
        # Validate required fields
        required_fields = ["user_content", "assistant_content", "llm_response"]
        if not all(field in item for field in required_fields):
            print(f"⚠️  Skipping item {i+1}: Missing required fields")
            continue
        
        llm_responses.append(item["llm_response"])
        ground_truths.append(item["assistant_content"])
        valid_indices.append(i)
    
    # Calculate BART scores in batch
    print(f"Computing BART scores for {len(llm_responses)} valid responses...")
    bart_scores = bart_scorer.score(llm_responses, ground_truths)
    
    # Process each valid item
    for idx, (original_idx, bart_score) in enumerate(zip(valid_indices, bart_scores)):
        item = data[original_idx]
        print(f"\nProcessing item {original_idx+1}/{len(data)} (BART Score: {bart_score:.4f})...")
        
        # Add BART score to item
        item["bart_score"] = bart_score
        score_stats['bart_scores'].append(bart_score)
        
        # Optional LLM judge evaluation
        if use_llm_judge and client:
            # Create evaluation prompt
            evaluation_prompt = create_evaluation_prompt(
                item["user_content"],
                item["assistant_content"], 
                item["llm_response"]
            )
            
            try:
                # Make API call to evaluate
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "/no_think"},
                        {"role": "user", "content": evaluation_prompt}
                    ],
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.1
                )
                
                # Process the response
                updated_item = process_evaluation_response(response, item)
                
                # Update statistics
                help_score = float(updated_item.get('helpfulness_score', 0))
                acc_score = float(updated_item.get('accuracy_score', 0))
                
                score_stats['helpfulness'][help_score] += 1
                score_stats['accuracy'][acc_score] += 1
                score_stats['total_helpfulness'] += help_score
                score_stats['total_accuracy'] += acc_score
                
            except Exception as e:
                print(f"❌ Error with LLM judge for item {original_idx+1}: {str(e)}")
                updated_item = item
        else:
            updated_item = item
        
        processed_data.append(updated_item)
    
    # Save results
    if output_file is None:
        # Generate output filename based on input filename
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_bart_evaluated.json"
    
    save_json_data(processed_data, output_file)
    
    # Calculate and print final statistics
    total_items = len(processed_data)
    
    print(f"\n📊 Final Statistics:")
    print(f"Total items processed: {total_items}")
    
    # BART Score Statistics
    if score_stats['bart_scores']:
        avg_bart = np.mean(score_stats['bart_scores'])
        std_bart = np.std(score_stats['bart_scores'])
        min_bart = np.min(score_stats['bart_scores'])
        max_bart = np.max(score_stats['bart_scores'])
        
        print(f"\n🎯 BART Score Statistics:")
        print(f"Average BART Score: {avg_bart:.4f}")
        print(f"Standard Deviation: {std_bart:.4f}")
        print(f"Min BART Score: {min_bart:.4f}")
        print(f"Max BART Score: {max_bart:.4f}")
        
        # BART Score distribution
        high_scores = sum(1 for s in score_stats['bart_scores'] if s >= 0.8)
        medium_scores = sum(1 for s in score_stats['bart_scores'] if 0.5 <= s < 0.8)
        low_scores = sum(1 for s in score_stats['bart_scores'] if s < 0.5)
        
        print(f"\nBART Score Distribution:")
        print(f"High similarity (≥0.8): {high_scores} responses ({high_scores/total_items*100:.1f}%)")
        print(f"Medium similarity (0.5-0.8): {medium_scores} responses ({medium_scores/total_items*100:.1f}%)")
        print(f"Low similarity (<0.5): {low_scores} responses ({low_scores/total_items*100:.1f}%)")
    
    # LLM Judge Statistics (if used)
    if use_llm_judge and score_stats['helpfulness']:
        avg_helpfulness = score_stats['total_helpfulness'] / total_items if total_items > 0 else 0
        avg_accuracy = score_stats['total_accuracy'] / total_items if total_items > 0 else 0
        
        print(f"\n🤖 LLM Judge Statistics:")
        print(f"Average Helpfulness Score: {avg_helpfulness:.2f}")
        print(f"Average Accuracy Score: {avg_accuracy:.2f}")
        
        print("\nHelpfulness Score Distribution:")
        print(f"Score 0.0: {score_stats['helpfulness'][0]} responses")
        print(f"Score 0.5: {score_stats['helpfulness'][0.5]} responses")
        print(f"Score 1.0: {score_stats['helpfulness'][1]} responses")
        
        print("\nAccuracy Score Distribution:")
        print(f"Score 0.0: {score_stats['accuracy'][0]} responses")
        print(f"Score 0.5: {score_stats['accuracy'][0.5]} responses")
        print(f"Score 1.0: {score_stats['accuracy'][1]} responses")
        
        # Correlation analysis between BART scores and LLM judge scores
        if len(score_stats['bart_scores']) > 1:
            bart_array = np.array(score_stats['bart_scores'])
            help_scores = []
            acc_scores = []
            
            for item in processed_data:
                help_scores.append(float(item.get('helpfulness_score', 0)))
                acc_scores.append(float(item.get('accuracy_score', 0)))
            
            help_array = np.array(help_scores)
            acc_array = np.array(acc_scores)
            
            # Calculate correlations
            bart_help_corr = np.corrcoef(bart_array, help_array)[0, 1] if len(help_array) > 1 else 0
            bart_acc_corr = np.corrcoef(bart_array, acc_array)[0, 1] if len(acc_array) > 1 else 0
            
            print(f"\n🔗 Correlation Analysis:")
            print(f"BART Score vs Helpfulness: {bart_help_corr:.4f}")
            print(f"BART Score vs Accuracy: {bart_acc_corr:.4f}")
    
    print(f"\nOutput saved to: {output_file}")

if __name__ == "__main__":
    # Example usage
    input_file = "eval_base_RAG.json"  # Change this to your input file path
    output_file = "eval_base_RAG_bart_scores.json"  # Optional: specify output file
    
    print("🚀 Starting LLM Response Evaluation with BART Score...")
    
    # You can choose to use both BART score and LLM judge, or just BART score
    use_llm_judge = True  # Set to False if you only want BART scores
    
    evaluate_llm_responses_with_bart(input_file, output_file, use_llm_judge)
    print("✅ Evaluation complete!")