import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableLambda } from "@langchain/core/runnables";
import { ChatPromptTemplate } from "@langchain/core/prompts";

loadEnvFile();

const llm = new ChatAnthropic({
	apiKey: process.env.ANTHROPIC_API_KEY,
	maxTokens: 100,
	temperature: 0,
});

const template = ChatPromptTemplate.fromMessages([
	"system",
	"You are a helpful assistant. Be as concise as possible.",
	"human",
	"{question}",
]);
const parser = new StringOutputParser();

// declarative composition
const chatbot = template.pipe(llm).pipe(parser);

const result = await chatbot.invoke({ question: "What are you?" });
console.log(result);
