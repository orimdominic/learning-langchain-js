import { PostgresRecordManager } from "@langchain/community/indexes/postgres";
import { RecursiveCharacterTextSplitter } from "@langchain/classic/text_splitter";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { PGVectorStore } from "@langchain/community/vectorstores/pgvector";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/huggingface_transformers";
import { index } from "@langchain/core/indexing";

const em = new HuggingFaceTransformersEmbeddings({
	model: "Xenova/all-MiniLM-L6-v2",
});

const loader = new TextLoader("./dec-of-indep.txt");
const content = await loader.load();
const splitter = new RecursiveCharacterTextSplitter({
	chunkSize: 1000,
	chunkOverlap: 200,
});
const docs = await splitter.splitDocuments(content);
const connStr =
	"postgresql+psycopg://postgres:postgres@localhost:5432/langchain";
const tbl_name = "decl_indep_embeddings";
const vstore = await PGVectorStore.initialize(em, {
	postgresConnectionOptions: {
		connectionString: connStr,
	},
	tableName: tbl_name,
	columns: {
		idColumnName: "id",
		vectorColumnName: "vector",
		contentColumnName: "content",
		metadataColumnName: "metadata",
	},
});
// record manager for indexing
const recMngrCfg = {
		postgresConnectionOptions: {
		connectionString: connStr,
	},
	tableName: "upsertion_records"
}
const recMngr= new PostgresRecordManager("test_namespace", recMngrCfg)
await recMngr.createSchema()
// attempt 1: index both documents
const attemptOne = await index({
	docsSource: docs,
	recordManager: recMngr,
	vectorStore: vstore,
	options: {
		// prevent duplicate documents by id from being indexed
		cleanup: "incremental",
		// the key in the metadata that will be used to identify the document
		sourceIdKey: "source"
	}
})
console.log(attemptOne)
// the second attempt will skip indexing because the identical documents already exist
const attemptTwo = await index({
	docsSource: docs,
	recordManager: recMngr,
	vectorStore: vstore,
	options: {
		// prevent duplicate documents by id from being indexed
		cleanup: "incremental",
		// the key in the metadata that will be used to identify the document
		sourceIdKey: "source"
	}
})
console.log(attemptTwo)

// await vstore.addDocuments(docs)

console.log(await vstore.similaritySearch("They too have been deaf to the voice of justice and of consanguinity"))
