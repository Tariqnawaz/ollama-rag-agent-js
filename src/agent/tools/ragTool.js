const { findRelevantFromDB } = require('../../retrieval/retrievalService');
const { registerTool } = require('./toolRegistry');

async function ragSearch(question, filename = 'rag.pdf', topK = 3) {
  console.log(`Agent using RAG tool to search DB for: "${question}"`);
  const results = await findRelevantFromDB(question, filename, topK);
  
  if (!results || results.length === 0) {
    return "No relevant information found in the database.";
  }

  return results.map(r => r.text).join('\n\n');
}

registerTool(
  'rag_search',
  'Search local documents for information about a specific topic. Input is the question or topic to search for.',
  ragSearch
);

module.exports = { ragSearch };
