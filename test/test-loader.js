const { loadAllDocuments } = require('../src/documents/documentLoader');

  loadAllDocuments().then(docs => {
    console.log(`Loaded ${docs.length} documents`);
    if (docs.length > 0) {
      console.log(docs[0].text.substring(0, 200));
    }
  }).catch(console.error);