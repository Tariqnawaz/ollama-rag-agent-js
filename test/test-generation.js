const { findRelevant } = require('../src/retrieval/retrievalService');
const { generateAnswer } = require('../src/generation/generationService');

async function askQuestion() {
  const question = 'What is machine learning?';

  // Find relevant chunks
  const chunks = await findRelevant(question, 'rag.pdf', 3);

  // Generate answer
  const answer = await generateAnswer(question, chunks);     

  console.log('Question:', question);
  console.log('\nAnswer:', answer);
}

askQuestion().catch(console.error);