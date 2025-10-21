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
    return f"""You are an expert evaluator for LLM responses. Your task is to evaluate whether the new LLM response is correct based on the original user message and the reference assistant response.
    
**Original User Message:**
{user_content}

**Reference Assistant Response (Ground Truth):**
{assistant_content}

**New LLM Response to Evaluate:**
{llm_response}

**Instructions:**
- Compare the new LLM response against the reference assistant response
- Consider correctness, completeness, and appropriateness
- Use the available tools based on your evaluation:

**Available Tools:**
1. `correct`: Use this if the LLM response is correct and acceptable. This moves to the next data point without changes, it doesn't have to be a perfect match for the response the be correct, but the facts that are mentioned in the LLM response must be correct.
2. `incorrect`: Use this if the LLM response is incorrect. Provide the correct answer based on the reference assistant response, Rafactor the LLM response to make it factually correct and aligned with the reference assistant response.

Please evaluate the LLM response and use the appropriate tool."""

def setup_tools():
    """Define the tool functions for LLM."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "correct",
                "description": "Use when the LLM response is correct and acceptable. Moves to next data point.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "incorrect",
                "description": "Use when the LLM response is incorrect.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "correct_answer": {
                            "type": "string",
                            "description": "The correct answer based on the reference assistant response, refactor the LLM response to make it factually correct and aligned with the reference assistant response."
                        }
                    },
                    "required": ["correct_answer"]
                }
            }
        }
    ]
    return tools

def process_evaluation_response(response, original_data: Dict[str, Any]) -> Dict[str, Any]:
    """Process the evaluation response and update the data accordingly."""
    global correct_count, corrected_count  # Add at start of function
    updated_data = original_data.copy()
    
    # Check if tools were called
    if hasattr(response, 'choices') and response.choices[0].message.tool_calls:
        tool_call = response.choices[0].message.tool_calls[0]
        function_name = tool_call.function.name
        
        if function_name == "correct":
            # LLM response is correct, use it as the correct response
            print("✓ Response marked as correct")
            correct_count += 1
            
        elif function_name == "incorrect":
            # LLM response needs correction
            try:
                arguments = json.loads(tool_call.function.arguments)
                correct_answer = arguments.get("correct_answer", "")
                updated_data["correct_response"] = correct_answer
                print("✏️  Response corrected")
                corrected_count += 1
            except json.JSONDecodeError:
                print("⚠️  Error parsing tool arguments, using original assistant content")
                updated_data["correct_response"] = ""
    else:
        # No tool call made, fallback to original assistant content
        print("⚠️  No tool call detected, using original assistant content")
        updated_data["correct_response"] = original_data["assistant_content"]
    
    print(f"Current stats - Correct: {correct_count}, Corrected: {corrected_count}")
    return updated_data

def evaluate_llm_responses(input_file: str, output_file: str = None):
    """Main function to evaluate LLM responses using OpenAI endpoint."""
    global correct_count, corrected_count
    correct_count = 0
    corrected_count = 0
    
    # Initialize OpenAI client
    client = OpenAI(base_url="http://192.168.1.11:1234/v1", api_key="lm-studio")
    MODEL = "qwen3-1.7b"
    
    # Load input data
    data = load_json_data(input_file)
    if not data:
        return
    
    # Setup tools
    tools = setup_tools()
    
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
                    {"role": "system", "content": "You are an expert LLM response evaluator."},
                    {"role": "user", "content": evaluation_prompt}
                ],
                tools=tools,
                tool_choice="auto",
                temperature=0.1
            )
            
            # Process the response
            updated_item = process_evaluation_response(response, item)
            processed_data.append(updated_item)
            
        except Exception as e:
            print(f"❌ Error processing item {i+1}: {str(e)}")
            # Fallback: use original assistant content
            item["correct_response"] = item["assistant_content"]
            processed_data.append(item)
    
    # Save results
    if output_file is None:
        # Generate output filename based on input filename
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_evaluated.json"
    
    save_json_data(processed_data, output_file)
    
    # Print summary
    print(f"\n📊 Processing Summary:")
    print(f"Total items processed: {len(processed_data)}")
    print(f"Correct responses: {correct_count}")
    print(f"Corrected responses: {corrected_count}")
    print(f"Output saved to: {output_file}")

# Add at the top level of the file, before any function definitions
correct_count = 0
corrected_count = 0

if __name__ == "__main__":
    # Example usage
    input_file = "eval.json"  # Change this to your input file path
    output_file = "eval2.json"  # Optional: specify output file
    
    print("🚀 Starting LLM Response Evaluation for RL Training...")
    evaluate_llm_responses(input_file, output_file)
    print("✅ Evaluation complete!")