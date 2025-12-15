import json
import ollama
import os
from pypdf import PdfReader

# --- Configuration ---
# Ensure paths are relative to the script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_DOC = os.path.join(PROJECT_ROOT, 'data', 'documents', 'raw', 'rag.pdf')
OUTPUT_FILE = os.path.join(PROJECT_ROOT, 'python', 'training_data.jsonl')
CHUNK_SIZE = 1000 # Increased chunk size for better context

def read_pdf(file_path):
    """Reads a PDF and returns its text content."""
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
        return ""

def create_qa_pairs(document_content):
    """Splits content into chunks and generates Q&A pairs using Ollama."""
    print("Splitting document into chunks...")
    chunks = [document_content[i:i+CHUNK_SIZE] for i in range(0, len(document_content), CHUNK_SIZE)]
    
    qa_pairs = []
    print(f"Generating Q&A pairs for {len(chunks)} chunks...")
    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
            
        prompt = f"Based on the following text, generate a single, clear question that this text can answer. Do not add any preamble or explanation, just the question.\n\nText: \"{chunk}\"\n\nQuestion:"
        
        try:
            response = ollama.generate(model='llama3.2:3b', prompt=prompt, stream=False)
            question = response['response'].strip()

            # Simple validation to ensure a question was generated
            if '?' not in question:
                print(f"  - Skipping chunk {i+1} (no question generated).")
                continue

            qa_pairs.append({
                "instruction": question,
                "input": "",
                "output": chunk
            })
            print(f"  - Generated pair {len(qa_pairs)}/{len(chunks)}")
        except Exception as e:
            print(f"  - Error generating question for chunk {i+1}: {e}")

    return qa_pairs

def save_training_data(qa_pairs, output_file):
    """Saves the generated Q&A pairs to a JSONL file."""
    print(f"Saving {len(qa_pairs)} training pairs to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for pair in qa_pairs:
            f.write(json.dumps(pair) + '\n')
    print("Save complete.")

if __name__ == '__main__':
    print(f"Reading document: {INPUT_DOC}")
    doc_content = read_pdf(INPUT_DOC)
    if doc_content:
        qa_pairs = create_qa_pairs(doc_content)
        if qa_pairs:
            save_training_data(qa_pairs, OUTPUT_FILE)
            print(f"Successfully created {len(qa_pairs)} training pairs.")
        else:
            print("No Q&A pairs were generated.")
    else:
        print("Failed to read document content.")
