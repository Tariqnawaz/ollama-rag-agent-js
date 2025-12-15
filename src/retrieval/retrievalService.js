const { embed } = require('../embeddings/embeddingService');
const { retrieve } = require('../storage/vectorStore'); // LanceDB
const { loadEmbeddings } = require('../storage/storageService'); // File-based

// --- Helper for file-based retrieval ---
function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB) return 0;
  const dotProduct = vecA.reduce((sum, a, i) => sum + a * (vecB[i] || 0), 0);
  const magA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
  const magB = Math.sqrt(vecB.reduce((sum, b) => sum + (b || 0) * (b || 0), 0));
  if (magA === 0 || magB === 0) return 0;
  return dotProduct / (magA * magB);
}

// --- Retrieval Functions ---

/**
 * Finds relevant chunks by searching the LanceDB vector database.
 */
async function findRelevantFromDB(question, filename, topK = 3) {  
  const questionVector = await embed(question);
  return await retrieve(questionVector, filename, topK);
}

/**
 * Finds relevant chunks by loading embeddings from a JSON file.
 */
async function findRelevantFromFile(question, filename, topK = 3) {
  const questionVector = await embed(question);
  const data = await loadEmbeddings(filename);

  const scored = data.chunks.map(chunk => ({
    text: chunk.text,
    score: cosineSimilarity(questionVector, chunk.embedding) 
  }));

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

module.exports = { findRelevantFromDB, findRelevantFromFile };
