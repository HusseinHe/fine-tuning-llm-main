import json
import os
from openai import OpenAI
from typing import List, Dict, Any
from RAG.Search_vector_index import search as RAG_search

rag_prompt = """
use retrieved context and your knowledge to answer the following question: 

**Instructions:**
- Prioritize information from the provided context when answering
- If context is relevant, base your answer primarily on it
- Add your general knowledge only to supplement or clarify
- If context is irrelevant or empty, use your general knowledge
- Always be clear about your information sources
- Keep responses accurate, complete, and helpful
"""

def load_json_data(file_path: str) -> List[List[Dict[str, str]]]:
    """Load JSON data from file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {file_path}")
        return []

def save_results(results: List[Dict[str, str]], output_file: str):
    """Save results to JSON file."""
    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

def extract_content_by_role(conversation: List[Dict[str, str]], role: str) -> str:
    """Extract content from conversation by role."""
    for message in conversation:
        if message.get("role") == role:
            return message.get("content", "")
    return ""

def send_to_llm(client: OpenAI, model: str, user_content: str, system_content: str = None) -> str:
    """Send user content to LLM and get response."""
    try:
        messages = []
        
        # Add system message if available
        if system_content:
            messages.append({"role": "system", "content": system_content+ rag_prompt})
        
        # Add user message
        messages.append({"role": "user", "content": user_content})

        # add retrieved context if available
        result = RAG_search((user_content),3)
        messages.append({
            "role": "system",
            "content": f"**Context:**\n```{result}```",
        })
        
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.8,
        )
    
        return response.choices[0].message.content
    
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return f"Error: {str(e)}"

def process_conversations(input_file: str, output_file: str):
    """Main processing function."""
    
    # Initialize OpenAI client
    client = OpenAI(
        base_url="http://192.168.1.11:1234/v1", 
        api_key="lm-studio"
    )
    MODEL = "qwen2.5-3b"
    
    # Load data
    conversations = load_json_data(input_file)
    if not conversations:
        return
    
    results = []
    
    print(f"Processing {len(conversations)} conversations...")
    
    for i, conversation in enumerate(conversations):
        print(f"Processing conversation {i + 1}/{len(conversations)}")
        
        # Extract content by role
        system_content = extract_content_by_role(conversation, "system")
        user_content = extract_content_by_role(conversation, "user")
        assistant_content = extract_content_by_role(conversation, "assistant")
        
        if not user_content:
            print(f"Warning: No user content found in conversation {i + 1}")
            continue
        
        # Send to LLM
        llm_response = send_to_llm(client, MODEL, user_content, system_content)
        
        # Create result entry
        result = {
            "user_content": user_content,
            "assistant_content": assistant_content,
            "llm_response": llm_response
        }
        
        results.append(result)
        
        # Optional: Add a small delay to avoid rate limiting
        # time.sleep(0.1)
    
    # Save results
    save_results(results, output_file)
    print(f"Processing complete! Results saved to {output_file}")
    print(f"Processed {len(results)} conversations successfully.")

def main():
    """Main function with configuration."""
    
    # Configuration
    INPUT_FILE = "QA.json"  # Change this to your input file path
    OUTPUT_FILE = "eval_base_RAG.json"   # Change this to your desired output file path
    
    # Check if input file exists
    if not os.path.exists(INPUT_FILE):
        print(f"Please make sure the input file '{INPUT_FILE}' exists.")
        print("Update the INPUT_FILE variable with the correct path to your JSON file.")
        return
    
    # Process conversations
    process_conversations(INPUT_FILE, OUTPUT_FILE)

if __name__ == "__main__":
    main()