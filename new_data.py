import json

def filter_and_transform_data(input_file, output_file):
    """
    Read JSON file, filter data based on score criteria, and transform to new format.
    
    Args:
        input_file (str): Path to input JSON file
        output_file (str): Path to output JSON file
    """
    try:
        # Read the input JSON file
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Filter and transform the data
        filtered_data = []
        
        for item in data:
            # Check if item meets the criteria
            if (item.get('bart_score', 0) > 0.5 and 
                item.get('helpfulness_score', 0) == 1 and 
                item.get('accuracy_score', 0) == 1):
                
                # Transform to new format
                conversation = [
                    {
                        "content": "You are a helpful assistant designed to support students in the Faculty of Computer Science at Alexandria University.",
                        "role": "system"
                    },
                    {
                        "content": item.get('user_content', ''),
                        "role": "user"
                    },
                    {
                        "content": item.get('llm_response', ''),
                        "role": "assistant"
                    }
                ]
                
                filtered_data.append(conversation)
        
        # Save the filtered and transformed data
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(filtered_data, f, ensure_ascii=False, indent=2)
        
        print(f"Successfully processed {len(filtered_data)} conversations.")
        print(f"Data saved to {output_file}")
        
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.")
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in '{input_file}'.")
    except Exception as e:
        print(f"Error: {str(e)}")

# Usage example
if __name__ == "__main__":
    input_filename = "eval_base_RAG_bart_scores.json"  # Replace with your input file name
    output_filename = "newQA.json"  # Replace with desired output file name
    
    filter_and_transform_data(input_filename, output_filename)