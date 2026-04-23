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

const qaTemplate =
  ChatPromptTemplate.fromTemplate(`Answer the question based only on the context provided.
Be as concise as possible.
Context: {context}

Question: {question}`);
// RAG-fusion: do multi-query and then apply reranking using receprocal rank fusion algo
// to all retrieved docs. RRF is well-suited for combining results from queries that
// might have different scales or distributions of scores.
const multiQueryTemplate = ChatPromptTemplate.fromTemplate(
  `You are a helpful assistant that generates multiple search queries based on a single input query.
Generate multiple search queries related to: {question}
Output (4 queries):`,
);
const queriesGen = multiQueryTemplate.pipe(llm).pipe(function (msg) {
  return msg.content.split("\n").filter((s) => s.length > 0);
});

function reciprocalRankFusion(resultsSets, k = 60) {
  const scores = new Map();

  resultsSets.forEach((results) => {
    results.forEach((doc, index) => {
      const id = doc.id;
      const rank = index + 1;
      const currentScore = scores.get(id)?.score || 0;

      // Calculate and accumulate RRF score
      scores.set(id, {
        doc,
        score: currentScore + 1 / (k + rank),
      });
    });
  });

  // Sort by score in descending order
  return Array.from(scores.values())
    .sort((a, b) => b.score - a.score)
    .map((entry) => entry.doc);
}

{
  const retriever = vstore.asRetriever();
  const chain = queriesGen
    .pipe(retriever.batch.bind(retriever))
    .pipe(reciprocalRankFusion);

  const lambdaFn = RunnableLambda.from(async function (input) {
    const docs = await chain.invoke({ question: input });
    const prompt = await qaTemplate.invoke({ context: docs, question: input });
    return await llm.pipe(new StringOutputParser()).invoke(prompt);
  });

  const result = await lambdaFn.invoke(question);
  console.log(result);
}

// RAG-Fusion’s strength lies in its ability to capture the user’s intended expression, 
// navigate complex queries, and broaden the scope of retrieved documents, enabling 
// serendipitous discovery.
