import z from "zod";
import { loadEnvFile } from "node:process";
import { ChatAnthropic } from "@langchain/anthropic";
import { PromptTemplate } from "@langchain/core/prompts";

loadEnvFile();

const answerSchema = z
	.object({
		anwser: z.string().describe("The answer to the user's question"),
		justification: z.string().describe("Justification for the answer"),
	})
	.describe(
		"An answer to the user's question with the justification for the answer",
	);

const llm = new ChatAnthropic({
	apiKey: process.env.ANTHROPIC_API_KEY,
	// maxTokens: 100, // setting this value with json/structured output can cause errors when the response is cut. set the temperature instead.
	temperature: 0.2,
}).withStructuredOutput(answerSchema);

const completion = await llm.invoke(
	"What weighs more, a pound of bricks or a pound of feathers",
);

console.log(completion);
