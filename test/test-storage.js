const { loadAllDocuments } = require('../src/documents/documentLoader');
  const { chunkText } = require('../src/chunking/chunkingService'); 
  const { embed } = require('../src/embeddings/embeddingService');  
  const { saveEmbeddings } = require('../src/storage/storageService');

  async function indexDocument() {
    const docs = await loadAllDocuments();
    const chunks = chunkText(docs[0].text);

    console.log('Embedding chunks...');
    const embeddings = [];
    for (const chunk of chunks) {
      embeddings.push(await embed(chunk));
    }

    await saveEmbeddings(docs[0].filename, chunks, embeddings);
    console.log('Saved!');
  }

  indexDocument().catch(console.error);