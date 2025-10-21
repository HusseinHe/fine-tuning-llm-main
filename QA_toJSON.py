import json
import re

# System message for the assistant
System_message = "You are a helpful assistant designed to support students in the Faculty of Computer Science at Alexandria University."

# Function to read data from a file
def read_qa_data(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' does not exist.")
        return None
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return None

# Function to convert Q&A text to JSON format for fine-tuning
def convert_qa_to_json(qa_data):
    conversation = []
    
    # Split the data into pairs of Q and A based on patterns for "Q:" and "A:"
    qa_pairs = re.split(r'\n(?=Q:)', qa_data.strip())
    
    for pair in qa_pairs:
        lines = pair.splitlines()
        if len(lines) < 2:
            continue  # Skip if not a valid Q&A format
        
        # Extract question text
        question = lines[0][3:].strip()
        
        # Process answer lines, removing "A:" if it exists at the start of the first answer line
        answer_lines = []
        for line in lines[1:]:
            if line.startswith("A:"):
                answer_lines.append(line[2:].strip())  # Remove "A:" prefix
            elif line.strip():  # Handle any non-empty lines
                answer_lines.append(line.strip())
        
        # Join answer lines with "\n" to maintain line breaks
        answer = "\n".join(answer_lines)
        
        # Append to conversation
        conversation.append([
            {"content": System_message, "role": "system"},
            {"content": question, "role": "user"},
            {"content": answer, "role": "assistant"}
        ])
    
    return conversation

# Function to save the converted data to a JSON file
def save_to_json(data, output_file_path):
    try:
        with open(output_file_path, 'w', encoding='utf-8') as json_file:
            json.dump(data, json_file, ensure_ascii=False, indent=4)
        print(f"Converted data has been saved to '{output_file_path}'.")
    except Exception as e:
        print(f"An error occurred while writing the JSON file: {e}")

if __name__ == "__main__":
    # Specify the path to the Q&A data file and the output JSON file
    input_file_path = 'text/faculty rules full QA.txt'  # Change this to your actual input file path
    output_file_path = 'QA.json'  # Output JSON file

    # Read Q&A data from the file
    qa_data = read_qa_data(input_file_path)

    if qa_data:
        # Convert the data to the desired JSON format
        converted_data = convert_qa_to_json(qa_data)
        
        if converted_data:
            # Save the converted data to a JSON file
            save_to_json(converted_data, output_file_path)

            # Print the converted data to verify correctness
            # print(json.dumps(converted_data, indent=4))
