// const ollama = require('ollama').default; // This is a Python library, not for Node.js
const { getTool, getAllTools } = require('./tools/toolRegistry');    

async function callOllama(prompt) {
  const response = await fetch('http://127.0.0.1:11434/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'llama3.2:3b',
      prompt: prompt,
      stream: false,
      format: 'json' // Ensure the output is a single JSON object
    })
  });
  if (!response.ok) {
    throw new Error(`Ollama API request failed with status ${response.status}`);
  }
  const data = await response.json();
  return data.response; // The actual JSON string response from the model
}

async function executeReasoningLoop(userInput, memory, filename, source, maxIterations = 3) { // Added source
  const tools = getAllTools();
  
  // Dynamically filter tool list based on source
  let availableTools = tools;
  if (source === 'db') {
    availableTools = tools.filter(tool => tool.name === 'rag_search' || tool.name === 'calculator');
  } else if (source === 'file') {
    availableTools = tools.filter(tool => tool.name === 'rag_search_from_file' || tool.name === 'calculator');
  }
  
  const toolList = availableTools.map(t => `- ${t.name}: ${t.description}`).join('\n');

  const systemPrompt = `You are an AI agent with access to these tools:
${toolList}

To use a tool, respond with valid JSON in this format:
{"tool": "tool_name", "input": "input_value"}

If you have a final answer and no tool is needed, respond with valid JSON in this format:
{"answer": "your response"}

Think step-by-step. You must always respond with a single, valid JSON object and nothing else.`;

  let iterations = 0;
  memory.addMessage('user', userInput);

  while (iterations < maxIterations) {
    const history = memory.getFormattedHistory();
    const prompt = `${systemPrompt}\n\nConversation History:\n${history}\n\nYour JSON response:`;

    // 1. Think: Ask LLM what to do next
    const llmResponse = await callOllama(prompt);
    
    // 2. Parse action
    let action;
    try {
      action = JSON.parse(llmResponse.trim());
      memory.addMessage('assistant', `Thinking: ${JSON.stringify(action)}`);
    } catch (e) {
      // If parsing fails, it's a malformed response. End the loop.
      const errorMessage = `Error: LLM returned malformed JSON. Response: ${llmResponse}`; 
      console.error(errorMessage);
      memory.addMessage('system', errorMessage);
      return errorMessage;
    }

    // 3. Act: Execute tool or return answer
    if (action.answer) {
      memory.addMessage('assistant', action.answer);
      return action.answer;
    }

    if (action.tool) {
      const tool = getTool(action.tool);
      // Check if the tool is actually available based on the source filter
      if (tool && availableTools.some(t => t.name === tool.name)) {
        // 4. Observe: Get tool result
        // Note: The tool's execute method handles filename itself if needed
        const result = await tool.execute(action.input, filename);   
        memory.addMessage('system', `Tool ${action.tool} result: ${result}`);
      } else {
        const errorMessage = `Error: Tool '${action.tool}' not found or not available for source '${source}'.`;
        memory.addMessage('system', errorMessage);
        console.error(errorMessage);
        return errorMessage; // Return error if tool not found or not allowed by source
      }
    } else {
        const errorMessage = `Error: Agent did not return a valid 'answer' or 'tool' action.`;
        memory.addMessage('system', errorMessage);
        console.error(errorMessage);
        return errorMessage;
    }

    iterations++;
  }

  return "Agent has exceeded the maximum number of reasoning iterations.";
}

module.exports = { executeReasoningLoop };