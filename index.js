import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { HumanMessage } from "@langchain/core/messages";
import { ChatPromptTemplate, PromptTemplate } from "@langchain/core/prompts";

loadEnvFile();

const llm = new ChatAnthropic({
	apiKey: process.env.ANTHROPIC_API_KEY,
	maxTokens: 100,
});

const template = ChatPromptTemplate.fromMessages([
	"system",
	`Answer the question based on the context provided.
	If the question cannot be answered by the information in the context, answer with "I can't currently tell".`,
	"Context",
	`{context}`,
	"Question",
	`{question}`,
]);

const prompt = await template.invoke({
	context: `The most recent advancements in NLP are being driven by Large Language Models (LLMs).
These models outperform their smaller counterparts and have become invaluable for developers who
are creating applications with NLP capabilities. Developers can tap into these models through Hugging
Face's \`transformers\` library, or by utilizing OpenAI and Cohere's offerings through the \`openai\`
and \`cohere\` libraries, respectively.`,
	question: "Which model providers offer LLMs?",
});

const completion = await llm.invoke(prompt);

console.log(completion);
