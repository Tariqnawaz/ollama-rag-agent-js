const { findRelevant } = require('../src/retrieval/retrievalService');

  findRelevant('What is machine learning?', 'rag.pdf')
    .then(results => {
      console.log('Top 3 relevant chunks:\n');
      results.forEach((r, i) => {
        console.log(`${i + 1}. Score: ${r.score.toFixed(3)}`); 
        console.log(r.text.substring(0, 100) + '...\n');       
      });
    })
    .catch(console.error);