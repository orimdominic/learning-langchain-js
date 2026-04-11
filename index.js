import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { StringOutputParser } from "@langchain/core/output_parsers";

loadEnvFile();

const llm = new ChatAnthropic({
	apiKey: process.env.ANTHROPIC_API_KEY,
	maxTokens: 100,
	temperature: 0,
});

const parser = new StringOutputParser();
const completion = await llm.invoke(
	"What weighs more, a pound of bricks or a pound of feathers",
);
const str = await parser.invoke(completion);

console.log(str);
