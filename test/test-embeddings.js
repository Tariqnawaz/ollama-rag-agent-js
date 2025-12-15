const { embed } = require('../src/embeddings/embeddingService');

  embed('machine learning').then(vector => {
    console.log('Vector length:', vector.length);
    console.log('First 10 values:', vector.slice(0, 10));  
  }).catch(console.error);