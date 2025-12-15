const express = require('express');
const ragRoutes = require('./routes/ragRoutes');
const agentRoutes = require('./routes/agentRoutes');
const { initVectorStore } = require('./storage/vectorStore'); // Import initializer

const app = express();
app.use(express.json());

app.use('/api', ragRoutes);
app.use('/api/agent', agentRoutes);

// Initialize the vector store and then start the server
console.log('Initializing Vector Store...');
initVectorStore().then(() => {
    app.listen(3000, () => {
        console.log('RAG API and Agent server running on http://localhost:3000');
        console.log('Endpoints:');
        console.log('  - POST /api/ask (For RAG queries)');
        console.log('  - POST /api/agent/chat (For agent interaction)');
    });
}).catch(error => {
    console.error('Failed to initialize Vector Store and start server:', error);
    process.exit(1);
});
