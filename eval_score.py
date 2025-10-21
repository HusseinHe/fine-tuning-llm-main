import json
import os
from openai import OpenAI
from typing import List, Dict, Any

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
    return f"""You are an expert AI response evaluator tasked with scoring LLM responses. Your role is to objectively assess the quality of AI-generated responses based on two key criteria: helpfulness and accuracy.

**EVALUATION CRITERIA:**

**Helpfulness Score (0, 0.5, or 1):**
- 1.0: Response directly addresses the user's question/request, provides comprehensive and actionable information, and is well-structured and easy to understand
- 0.5: Response partially addresses the user's needs but may lack some detail, clarity, or completeness
- 0.0: Response fails to address the user's question, is irrelevant, or provides no useful information

**Accuracy Score (0, 0.5, or 1):**
- 1.0: All factual information is correct, logical reasoning is sound, and no errors or misleading statements are present
- 0.5: Mostly accurate with minor errors or some uncertainty in facts/reasoning that don't significantly impact the overall correctness
- 0.0: Contains significant factual errors, logical flaws, or misleading information that could harm or misinform the user

**EVALUATION CONTEXT:**
- User Query: "{user_content}"

- Reference Response: "{assistant_content}"

- LLM Response to Evaluate: "{llm_response}"

**INSTRUCTIONS:**
1. Compare the LLM response against the user's original query and the reference response
2. Evaluate both helpfulness and accuracy independently
3. Consider the context and intent of the user's question
4. only valid scores are 0, 0.5, or 1, do not use any other scores
5. Use the evaluate function to record your scores

**IMPORTANT NOTES:**
- Score based on the response's merit, not just similarity to the reference
- A response can be helpful even if it differs from the reference, as long as it serves the user's needs
- Penalize responses that are verbose without adding value
- Reward responses that are concise yet comprehensive
- Consider whether the response could lead to harmful outcomes if accuracy is compromised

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
                            "type": "integer",
                            "description": "Score indicating how helpful the LLM response is, the scores are either 0, 0.5 or 1"
                        },
                        "accuracy_score": {
                            "type": "integer",
                            "description": "Score indicating how accurate the LLM response is, the scores are either 0, 0.5 or 1"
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
        print("⚠️  No tool call detected, using default scores")
        updated_data["helpfulness_score"] = "0"
        updated_data["accuracy_score"] = "0"
    print(f"Current evaluation - Helpfulness: {updated_data['helpfulness_score']}, Accuracy: {updated_data['accuracy_score']}")
    
    return updated_data

def evaluate_llm_responses(input_file: str, output_file: str = None):
    """Main function to evaluate LLM responses using OpenAI endpoint."""
    
    # Initialize OpenAI client
    client = OpenAI(base_url="http://192.168.1.11:1234/v1", api_key="lm-studio")
    MODEL = "qwen3-1.7b"
    
    # Load input data
    data = load_json_data(input_file)
    if not data:
        return
    
    # Setup tools
    tools = setup_tools()
    
    # Initialize score tracking
    score_stats = {
        'helpfulness': {0: 0, 0.5: 0, 1: 0},
        'accuracy': {0: 0, 0.5: 0, 1: 0},
        'total_helpfulness': 0,
        'total_accuracy': 0
    }
    
    # Process each data point
    processed_data = []
    
    for i, item in enumerate(data):
        print(f"\nProcessing item {i+1}/{len(data)}...")
        
        # Validate required fields
        required_fields = ["user_content", "assistant_content", "llm_response"]
        if not all(field in item for field in required_fields):
            print(f"⚠️  Skipping item {i+1}: Missing required fields")
            continue
        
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
                temperature=0.6
            )
            
            # Process the response
            updated_item = process_evaluation_response(response, item)
            
            # Update statistics
            help_score = float(updated_item.get('helpfulness_score', 0))
            acc_score = float(updated_item.get('accuracy_score', 0))
            
            if help_score not in score_stats['helpfulness']:
                raise ValueError(f"Invalid helpfulness score: {help_score}")
            if acc_score not in score_stats['accuracy']:
                raise ValueError(f"Invalid accuracy score: {acc_score}")
            
            processed_data.append(updated_item)

            # Update score statistics
            score_stats['helpfulness'][help_score] += 1
            score_stats['accuracy'][acc_score] += 1
            score_stats['total_helpfulness'] += help_score
            score_stats['total_accuracy'] += acc_score
            
            # Print current statistics
            print("\nCurrent Statistics:")
            print("Helpfulness Scores: 0.0={}, 0.5={}, 1.0={}".format(
                score_stats['helpfulness'][0],
                score_stats['helpfulness'][0.5],
                score_stats['helpfulness'][1]
            ))
            print("Accuracy Scores: 0.0={}, 0.5={}, 1.0={}".format(
                score_stats['accuracy'][0],
                score_stats['accuracy'][0.5],
                score_stats['accuracy'][1]
            ))
            
        except Exception as e:
            print(f"❌ Error processing item {i+1}: {str(e)}")
            # if score was not 0, 0.5 or 1, approximate to the nearest valid score
            help_score = float(updated_item.get('helpfulness_score', 0))
            acc_score = float(updated_item.get('accuracy_score', 0))
            
            # Approximate scores to nearest valid value
            def approximate_score(score):
                if score < 0.25: return 0
                elif score < 0.75: return 0.5
                else: return 1
                
            help_score = approximate_score(help_score)
            acc_score = approximate_score(acc_score)
            
            processed_data.append(updated_item)

            # Update score statistics
            score_stats['helpfulness'][help_score] += 1
            score_stats['accuracy'][acc_score] += 1
            score_stats['total_helpfulness'] += help_score
            score_stats['total_accuracy'] += acc_score
            
            # Print current statistics
            print("\nCurrent Statistics:")
            print("Helpfulness Scores: 0.0={}, 0.5={}, 1.0={}".format(
                score_stats['helpfulness'][0],
                score_stats['helpfulness'][0.5],
                score_stats['helpfulness'][1]
            ))
            print("Accuracy Scores: 0.0={}, 0.5={}, 1.0={}".format(
                score_stats['accuracy'][0],
                score_stats['accuracy'][0.5],
                score_stats['accuracy'][1]
            ))
            
    
    # Save results
    if output_file is None:
        # Generate output filename based on input filename
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_evaluated.json"
    
    save_json_data(processed_data, output_file)
    
    # Calculate and print final statistics
    total_items = len(processed_data)
    avg_helpfulness = score_stats['total_helpfulness'] / total_items if total_items > 0 else 0
    avg_accuracy = score_stats['total_accuracy'] / total_items if total_items > 0 else 0
    
    print(f"\n📊 Final Statistics:")
    print(f"Total items processed: {total_items}")
    print("\nHelpfulness Score Distribution:")
    print(f"Score 0.0: {score_stats['helpfulness'][0]} responses")
    print(f"Score 0.5: {score_stats['helpfulness'][0.5]} responses")
    print(f"Score 1.0: {score_stats['helpfulness'][1]} responses")
    print(f"Average Helpfulness Score: {avg_helpfulness:.2f}")
    
    print("\nAccuracy Score Distribution:")
    print(f"Score 0.0: {score_stats['accuracy'][0]} responses")
    print(f"Score 0.5: {score_stats['accuracy'][0.5]} responses")
    print(f"Score 1.0: {score_stats['accuracy'][1]} responses")
    print(f"Average Accuracy Score: {avg_accuracy:.2f}")
    
    print(f"\nOutput saved to: {output_file}")

# Add at the top level of the file, before any function definitions

if __name__ == "__main__":
    # Example usage
    input_file = "eval_base_RAG.json"  # Change this to your input file path
    output_file = "evaluation_result_base_RAG.json"  # Optional: specify output file
    
    print("🚀 Starting LLM Response Evaluation for RL Training...")
    evaluate_llm_responses(input_file, output_file)
    print("✅ Evaluation complete!")