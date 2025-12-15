const { chunkText } = require('../src/chunking/chunkingService');   
const { embed } = require('../src/embeddings/embeddingService');
const { storeChunks, initVectorStore } = require('../src/storage/vectorStore');
const { findRelevantFromDB } = require('../src/retrieval/retrievalService');    
const { loadDocument } = require('../src/documents/documentLoader');

async function test() {
  const filename = 'rag.pdf';
  
  // Initialize vector store
  await initVectorStore();

  // Load document content
  const docContent = await loadDocument(`data/documents/raw/${filename}`);

  // Re-index a small subset of the document for testing
  const allChunks = chunkText(docContent);
  const chunksToProcess = allChunks.slice(0, 10); // Process only the first 10 chunks
  console.log(`Processing ${chunksToProcess.length} chunks for testing...`);

  const embeddedChunks = (await Promise.all(
    chunksToProcess.map(async text => {
      const embedding = await embed(text);
      if (embedding) {
        return { text, embedding };
      }
      return null;
    })
  )).filter(Boolean);

  if (embeddedChunks.length === 0) {
    throw new Error('No chunks were successfully embedded.');
  }

  await storeChunks(embeddedChunks, filename);

  // Test retrieval
  const results = await findRelevantFromDB('What is machine learning?', filename, 3);
  console.log('Results:', results);
}

test().catch(console.error);