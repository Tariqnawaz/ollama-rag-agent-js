const { loadAllDocuments } = require('../src/documents/documentLoader');
  const { chunkText } = require('../src/chunking/chunkingService');

  loadAllDocuments().then(docs => {
    const chunks = chunkText(docs[0].text);
    console.log(`Created ${chunks.length} chunks`); 
    console.log('Chunk 1:', chunks[0]);
  }).catch(console.error);