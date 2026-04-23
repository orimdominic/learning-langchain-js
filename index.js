import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { PGVectorStore } from "@langchain/community/vectorstores/pgvector";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/huggingface_transformers";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { RunnableLambda } from "@langchain/core/runnables";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { SystemMessage } from "langchain";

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
If the answer is not in the context provided, respond with 'I cannot answer that based on the context I have'.
Be as concise as possible.
Context: {context}

Question: {question}`);
// multi-query retrieval: Generate multiple queries based on the user's initial query in parallel,
// insert the results of all queries into the prompt + the iitial query to generate a final
// output
const multiQueryTemplate = ChatPromptTemplate.fromTemplate(
  `You are an AI language model assistant. Your task is to generate 
three different versions of the given question to retrieve relevant documents from a vector 
database. By generating multiple perspectives on the user question, your goal is to
help the user overcome some of the limitations of the distance-based similarity search. 
Provide these alternative questions separated by the newline character.
Original question: {question}`,
);
const rewriter = multiQueryTemplate.pipe(llm).pipe(function (msg) {
  return msg.content.split("\n");
});

{
  const lambdaFn = RunnableLambda.from(async function (input) {
    const rewrittenQueriesStrings = await rewriter.invoke({ question: input });
    let docs = await Promise.all(
      rewrittenQueriesStrings
        .filter((qs) => qs.length > 0)
        .map((qs) => vstore.asRetriever().invoke(qs)),
    );
    docs = docs.flat();

    const seenIds = new Set();
    const consolidatedDocs = docs.reduce((acc, doc) => {
      if (seenIds.has(doc.id)) return acc;
      seenIds.add(doc.id);
      acc.push(doc);
      return acc;
    }, []);

    const prompt = await qaTemplate.invoke({
      context: consolidatedDocs,
      question: input,
    });

    return await llm.pipe(new StringOutputParser()).invoke(prompt);
  });

  console.log("Method I:", await lambdaFn.invoke(question));
}

{
  const retriever = vstore.asRetriever();
  const chain = rewriter.pipe(retriever.batch.bind(retriever)).pipe((docs) => {
    const consolidatedDocs = [];
    const seenIds = new Set();

    docs.flat().forEach((doc) => {
      if (!seenIds.has(doc.id)) {
        consolidatedDocs.push(doc);
        seenIds.add(doc.id);
      }
    });

    return docs;
  });

  const docs = await chain.invoke({ question });
  const prompt = await qaTemplate.invoke({ context: docs, question: question });
  const result = await llm.pipe(new StringOutputParser()).invoke(prompt);
  console.log("Method II:", result);
}
