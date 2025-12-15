const express = require('express');
const { findRelevantFromDB, findRelevantFromFile } = require('../retrieval/retrievalService');   
const { generateAnswer } = require('../generation/generationService');

const router = express.Router();

router.post('/ask', async (req, res) => {
  try {
    const { question, filename, source = 'file' } = req.body; // Default to 'file'

    if (!question || !filename) {
      return res.status(400).json({ error: 'Question and filename are required.' });
    }

    let chunks;
    console.log(`Retrieving from source: ${source}`);

    if (source === 'db') {
      chunks = await findRelevantFromDB(question, filename, 3);
    } else {
      chunks = await findRelevantFromFile(question, filename, 3);
    }
    
    const answer = await generateAnswer(question, chunks);

    res.json({ 
      answer, 
      source: source,
      scores: chunks.map(c => c.score) 
    });
  } catch (error) {
    console.error('API Error:', error);
    res.status(500).json({ error: error.message });
  }
});

module.exports = router;
