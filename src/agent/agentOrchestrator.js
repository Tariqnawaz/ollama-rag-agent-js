const { ConversationMemory } = require('./memory/conversationMemory');
const { executeReasoningLoop } = require('./reasoningLoop');

// Load all tools (ensure they are loaded once)
require('./tools/ragTool');
require('./tools/ragFileTool'); 
require('./tools/calculatorTool');

class Agent {
  constructor() {
    this.memory = new ConversationMemory();
  }

  async run(userInput, filename = 'rag.pdf', source) { // Accept source parameter
    this.memory.addMessage('user', userInput);

    const response = await executeReasoningLoop(
      userInput,
      this.memory,
      filename,
      source // Pass source to reasoning loop
    );

    return response;
  }
}

module.exports = { Agent };
