const express = require('express');
const { Agent } = require('../agent/agentOrchestrator');

const router = express.Router();
const agentInstance = new Agent();

router.post('/chat', async (req, res) => {
  try {
    const { message, filename, source } = req.body; // Added source

    if (!message) {
      return res.status(400).json({ error: 'Message required' });    
    }

    const response = await agentInstance.run(message, filename || 'rag.pdf', source); // Pass source

    res.json({
      response,
      memory: agentInstance.memory.getHistory()
    });
  } catch (error) {
    console.error('API Error:', error);
    res.status(500).json({ error: error.message });
  }
});

router.post('/clear', (req, res) => {
  agentInstance.memory.clear();
  res.json({ message: 'Memory cleared' });
});

module.exports = router;