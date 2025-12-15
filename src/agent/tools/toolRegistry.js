class Tool {
    constructor(name, description, executeFunc) {
      this.name = name;
      this.description = description;
      this.execute = executeFunc;
    }
  }

  const tools = new Map();

  function registerTool(name, description, executeFunc) {
    tools.set(name, new Tool(name, description, executeFunc));
  }

  function getTool(name) {
    return tools.get(name);
  }

  function getAllTools() {
    return Array.from(tools.values()).map(t => ({
      name: t.name,
      description: t.description
    }));
  }

  module.exports = { registerTool, getTool, getAllTools };