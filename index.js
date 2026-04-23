import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { PGVectorStore } from "@langchain/community/vectorstores/pgvector";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/huggingface_transformers";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { Runnable, RunnableLambda } from "@langchain/core/runnables";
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

const question = `Today I woke up and brushed my teeth, then I sat down to read
the news. What was the cause of the declaration of independence?`;

const qaTemplate = ChatPromptTemplate.fromTemplate(
  `Answer the question based only on the context provided.
Be as concise as possible.
Context: {context}

Question: {question}`,
);
// In Hypothetical Document Embeddings, you as the LLM to generate a document based
// on the user's query, and then you embed the response to create a vector.
// Then you use that vector document to search for vector representations similar to
// it in the datastore
const hypothesisTemplate = ChatPromptTemplate.fromTemplate(
  `Write a passage to answer the question: {question}
Passage:`,
);
const generateDoc = hypothesisTemplate.pipe(llm).pipe(new StringOutputParser());
const retriever = vstore.asRetriever();
const chain = generateDoc.pipe(retriever);
const lambdaFn = RunnableLambda.from(async function (input) {
  const docs = await chain.invoke({ question: input });
  const prompt = await qaTemplate.invoke({ context: docs, question: input });
  return await llm.pipe(new StringOutputParser()).invoke(prompt);
});
console.log(await lambdaFn.invoke(question));
