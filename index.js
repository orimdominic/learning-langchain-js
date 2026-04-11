import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { HumanMessage } from "@langchain/core/messages";

loadEnvFile();

const llm = new ChatAnthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
console.log(
	await llm.invoke([new HumanMessage("What is the capital of France?")]),
);
