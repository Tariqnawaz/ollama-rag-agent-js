// Split text into chunks with overlap
function chunkText(text, chunkSize = 500, overlap = 50) {
    const chunks = [];

    for (let i = 0; i < text.length; i += chunkSize - overlap) {
      const chunk = text.slice(i, i + chunkSize);   
      chunks.push(chunk);
    }

    return chunks;
  }

  module.exports = { chunkText };