async function generateAnswer(question, relevantChunks) {    
    // Build context from chunks
    const context = relevantChunks
      .map((chunk, i) => `[${i + 1}] ${chunk.text}`)
      .join('\n\n');

    // Create prompt
    const prompt = `Context:\n${context}\n\nQuestion: ${question}\n\nAnswer based only on the context above:`;

    // Call Ollama
    const response = await fetch('http://127.0.0.1:11434/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'llama3.2:3b',
        prompt: prompt,
        stream: false
      })
    });

    const data = await response.json();
    return data.response;
  }

  module.exports = { generateAnswer };