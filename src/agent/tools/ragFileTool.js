const { findRelevantFromFile } = require('../../retrieval/retrievalService');
const { registerTool } = require('./toolRegistry');

async function ragSearchFile(question, filename = 'rag.pdf', topK = 3) { 
  console.log(`Agent using RAG File tool to search for: "${question}"`);
  const results = await findRelevantFromFile(question, filename, topK);      
  
  if (!results || results.length === 0) {
    return "No relevant information found in the local file.";
  }

  return results.map(r => r.text).join('\n\n');
}

registerTool(
  'rag_search_from_file',
  'Search local JSON document files for information. Slower and less comprehensive than the database search. Input is the question or topic to search for.',
  ragSearchFile
);

module.exports = { ragSearchFile };
