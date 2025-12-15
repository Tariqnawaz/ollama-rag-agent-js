class ConversationMemory {
    constructor(maxMessages = 10) {
      this.messages = [];
      this.maxMessages = maxMessages;
    }

    addMessage(role, content) {
      this.messages.push({ role, content });

      // Keep only last N messages
      if (this.messages.length > this.maxMessages) {
        this.messages = this.messages.slice(-this.maxMessages);        
      }
    }

    getHistory() {
      return this.messages;
    }

    getFormattedHistory() {
      return this.messages
        .map(m => `${m.role}: ${m.content}`)
        .join('\n');
    }

    clear() {
      this.messages = [];
    }
  }

  module.exports = { ConversationMemory };