const { registerTool } = require('./toolRegistry');

  function calculate(expression) {
    try {
      // Safe eval for basic math
      const result = Function('"use strict"; return (' + expression + ')')();
      return `Result: ${result}`;
    } catch (error) {
      return `Error: ${error.message}`;
    }
  }

  registerTool(
    'calculator',
    'Perform math calculations. Input: math expression string (e.g., "50 * 0.95")',
    calculate
  );

  module.exports = { calculate };