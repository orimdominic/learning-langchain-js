import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { PGVectorStore } from "@langchain/community/vectorstores/pgvector";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/huggingface_transformers";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { RunnableLambda } from "@langchain/core/runnables";
import { StringOutputParser } from "@langchain/core/output_parsers";

loadEnvFile();

const em = new HuggingFaceTransformersEmbeddings({
	model: "Xenova/all-MiniLM-L6-v2",
});

const llm = new ChatAnthropic({
	model: "claude-sonnet-4-5",
	apiKey: process.env.ANTHROPIC_API_KEY,
	temperature: 0.2,
});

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

const template =
	ChatPromptTemplate.fromTemplate(`Answer the question based only on the context provided.
If you the answer is not in the context provided, respond with 'I cannot answer that based on the context I have'
Context: {context}

Question: {question}`);

const question = "How is he a tyrant?";
// {
// 	const chain = template.pipe(llm).pipe(new StringOutputParser());
// 	const retriever = vstore.asRetriever();
// 	const docs = await retriever.invoke(question);
// 	const result = await chain.invoke({ context: docs, question });
// 	console.log(result);
// }
// OR
{
	const lambdaFn = RunnableLambda.from(async function (q) {
		const retriever = vstore.asRetriever();
		const docs = await retriever.invoke(q);
		const prompt = await template.invoke({ context: docs, question: q });
		return await llm.pipe(new StringOutputParser()).invoke(prompt);
	});
	console.log(await lambdaFn.invoke(question));
}
