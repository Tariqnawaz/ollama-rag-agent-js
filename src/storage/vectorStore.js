const lancedb = require('@lancedb/lancedb');
const path = require('path');

const DB_PATH = path.join(__dirname, '../../lancedb');
const TABLE_NAME = 'rag_documents';
let db = null;
let table = null;

async function initVectorStore() {
    try {
        db = await lancedb.connect(DB_PATH);
        const tables = await db.tableNames();
        if (tables.includes(TABLE_NAME)) {
            table = await db.openTable(TABLE_NAME);
        } else {
            const dummyData = [{
                embedding: Array(768).fill(0),
                text: 'dummy text',
                filename: 'dummy_file',
                position: 0
            }];
            table = await db.createTable(TABLE_NAME, dummyData);
        }
        console.log(`LanceDB table "${TABLE_NAME}" initialized.`);
    } catch (error) {
        console.error('Error initializing LanceDB:', error);
        throw error;
    }
}

async function storeChunks(embeddedChunks, filename) {
    if (!table) {
        await initVectorStore();
    }

    const data = embeddedChunks.map((chunk, i) => ({
        embedding: chunk.embedding,
        text: chunk.text,
        filename: filename,
        position: i
    }));

    try {
        await table.add(data);
        console.log(`Stored ${embeddedChunks.length} chunks for ${filename} in LanceDB.`);
    } catch (error) {
        console.error('Error storing chunks in LanceDB:', error);
        throw error;
    }
}

async function retrieve(queryEmbedding, filename, topK = 3) {
    if (!table) {
        await initVectorStore();
    }

    try {
        const results = await table
            .search(queryEmbedding)
            .where(`filename = '${filename}'`)
            .limit(topK)
            .toArray();

        // LanceDB returns distance in the '_distance' field.
        // Convert to similarity score (0 to 1, higher is better)
        return results.map(r => ({
            text: r.text,
            score: 1 / (1 + r._distance) // Use inverse distance as a similarity score
        }));
    } catch (error) {
        console.error('Error retrieving from LanceDB:', error);
        throw error;
    }
}

module.exports = { initVectorStore, storeChunks, retrieve };