const fs = require('fs').promises;
  const path = require('path');

  async function saveEmbeddings(filename, chunks, embeddings) {
    const data = {
      filename,
      chunks: chunks.map((text, i) => ({
        text,
        embedding: embeddings[i]
      }))
    };

    const outputPath = path.join(__dirname, '../../data/embeddings', `${filename}.json`);
    await fs.writeFile(outputPath, JSON.stringify(data, null, 2));
  }

  async function loadEmbeddings(filename) {
    const filePath = path.join(__dirname, '../../data/embeddings', `${filename}.json`);
    const content = await fs.readFile(filePath, 'utf-8');      
    return JSON.parse(content);
  }

  module.exports = { saveEmbeddings, loadEmbeddings };