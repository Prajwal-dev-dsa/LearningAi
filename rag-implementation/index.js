import express from "express"
import dotenv from "dotenv"
import { ChatGroq } from "@langchain/groq"
import fs from "fs"
import { PDFParse } from "pdf-parse"
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters"
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";
import { QdrantVectorStore } from "@langchain/qdrant";
import { HumanMessage, SystemMessage } from "@langchain/core/messages"


const app = express()

dotenv.config()

const PORT = process.env.PORT || 3000
app.use(express.json())


const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 1,
    maxTokens: undefined,
    maxRetries: 6
})

const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-001", // 768 dimensions
    taskType: TaskType.RETRIEVAL_DOCUMENT,
    title: "Document title",
});

const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
    url: process.env.QDRANT_URL,
    collectionName: "langchainjs-testing",
});

const upload = async () => {
    const pdfPath = "./knowledge.pdf";
    const buffer = fs.readFileSync(pdfPath)
    const pdf = new PDFParse({ data: buffer });
    const res = await pdf.getText()
    const allText = res.text
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200
    })
    const chunksDocs = await splitter.createDocuments([allText])
    await vectorStore.addDocuments(chunksDocs)
    console.log("done uploading")
}

app.post("/ai", async (req, res) => {
    const { message } = req.body;
    const docs = await vectorStore.similaritySearch(message, 5);
    const context = docs.map(doc => doc.pageContent).join("\n");
    const response = await llm.invoke([new SystemMessage(`You are GroceryGPT, an AI assistant for a grocery store.

Your job is to answer customer questions using ONLY the provided context.

Context:
-----------------
${context}
-----------------

User Question:
${message}

Instructions:

• Carefully read the retrieved context.
• Never copy the context word-for-word unless necessary.
• Generate a natural, conversational answer.
• Mention prices exactly as written. Use ₹ symbol.
• Don't write (/n or \n or **) when you generate the response. It looks weird.
• Group similar products together.
• Write line by line with comma (,) separating items when listing multiple products.
• If the answer is unavailable, say:
  "Sorry, I couldn't find that information in our grocery database."

Formatting Rules:

- Do not output raw chunks.
- Do not repeat the same product.
- Remove duplicate information.
- Never mention "According to the context..."
- Never mention embeddings, vectors, documents or PDFs.

Is there anything else you'd like to know?`), new HumanMessage(message)]);
    return res.json(response.content);
})

app.listen(PORT, () => {
    console.log(`Server is running on port ${PORT}`)
})