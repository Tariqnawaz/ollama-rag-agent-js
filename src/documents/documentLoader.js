const fs = require('fs').promises;
  const path = require('path');
  const pdf = require('pdf-parse');

  // Load and extract text from a file
  async function loadDocument(filePath) {
    const ext = path.extname(filePath).toLowerCase();

    if (ext === '.txt') {
      return await fs.readFile(filePath, 'utf-8');
    }

    if (ext === '.pdf') {
      const buffer = await fs.readFile(filePath);
      const data = await pdf(buffer);
      return data.text;
    }

    throw new Error(`Unsupported file type: ${ext}`);
  }

  // Load all documents from raw folder
  async function loadAllDocuments() {
    const rawDir = path.join(__dirname, '../../data/documents/raw');     
    const files = await fs.readdir(rawDir);

    const documents = [];
    for (const file of files) {
      const filePath = path.join(rawDir, file);
      const text = await loadDocument(filePath);
      documents.push({ filename: file, text });
    }

    return documents;
  }

  module.exports = { loadDocument, loadAllDocuments };