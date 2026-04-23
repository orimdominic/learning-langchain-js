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
	temperature: 0,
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

const qaTemplate =
	ChatPromptTemplate.fromTemplate(`Answer the question based only on the context provided.
If the answer is not in the context provided, respond with 'I cannot answer that based on the context I have'
Context: {context}

Question: {question}`);
// rewrite-retrieve-read: Rewrite the query in a way that will return better results
const rewriteTemplate =
	ChatPromptTemplate.fromTemplate(`Be as concise as possible.
What is a better search query for the given question?
Question: {question}.
End the query with **`);

const question = `Today I woke up and brushed my teeth, then I sat down to read
the news. What was the cause of the declaration of independence?`;

const rewriter = rewriteTemplate.pipe(llm).pipe(function (msg) {
	return msg.content.replaceAll('"', "").replaceAll("**", "");
});

const lambdaFn = RunnableLambda.from(async function (input) {
	const newQuery = await rewriter.invoke({ question: input });
	console.log("newQuery", newQuery);
	const docs = await vstore.asRetriever().invoke(newQuery);
	const prompt = await qaTemplate.invoke({ context: docs, question: input });
	return await llm.pipe(new StringOutputParser()).invoke(prompt);
});

console.log(await lambdaFn.invoke(question));
