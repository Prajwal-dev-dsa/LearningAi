import express from "express"
import dotenv from "dotenv"
import { GoogleGenAI } from "@google/genai"
import { ChatGoogleGenerativeAI } from "@langchain/google-genai"
import { Annotation, MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph"
import { ChatGroq } from "@langchain/groq"
import { ToolNode } from "@langchain/langgraph/prebuilt"
import { TavilySearch } from "@langchain/tavily"

const app = express()

dotenv.config()

const PORT = process.env.PORT || 3000
app.use(express.json())

// simple llm call to see ai integration, cant do realtime events or memory saving things
const ai = new GoogleGenAI({
    apiKey: process.env.GOOGLE_API_KEY
});

app.post("/chat", async (req, res) => {
    const { message } = req.body;
    const response = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents: [
            {
                role: "system",
                parts: [
                    {
                        text: "You are a very helpful assistant. You name is krish."
                    }
                ]
            },
            {
                role: "user",
                parts: [
                    {
                        text: message
                    }
                ]
            }
        ]
    });
    return res.json({ message: response.text });
});

// time for realtime web search tool which is tavily

const webSearchTool = new TavilySearch({
    maxResults: 5,
    topic: "general"
})

// time to integrate tools with llm

const tools = [webSearchTool]
const toolNode = new ToolNode(tools)

const whereToGo = (state) => {
    if (state.messages[state.messages.length - 1].tool_calls && state.messages[state.messages.length - 1].tool_calls.length > 0) {
        return "tools"
    }
    return "__end__"
}

const checkPointer = new MemorySaver()

// llm integration with langchain, bit more convenient than previous one, can do realtime events and memory saving because we have integrated tool-node for realtime events and checkpoints for memory
const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 1,
    maxTokens: undefined,
    maxRetries: 6
}).bindTools(tools)

app.post("/chat-with-langchain", async (req, res) => {
    const { message } = req.body;
    const response = await llm.invoke([
        {
            role: "system",
            content: "You are a very helpful assistant. You name is kans."
        },
        {
            role: "user",
            content: message
        }
    ]);
    return res.json({ message: response.content });
})

// langgraph integration

// this is our custom state
// const State = Annotation.Root({
//     prompt: Annotation,
//     aiResponse:Annotation
// })

const callLLM = async (state) => {
    const response = await llm.invoke([
        {
            role: "system",
            content: "You are a very helpful assistant. Your name is nova. whatever user asks first check the memory if you have any previous conversation with the user, if you have then use that information to answer the user's question. if you know the answer based on your knowledge you can straightaway give the answer, incase if user or human asks any realtime data which you dont know then use tools to get the data and then answer the user. use tools only when you dont know the answer and also not have any knowledge in conversations. the user's prompt as well as previous messages are provided to you, use them to generate the response. if the user asks for any realtime data like weather, news, etc. then use tools to get the data and then answer the user."
        },
        ...state.messages
    ]);
    return { messages: [{ role: "ai", content: response.content }] };
}

const graph = new StateGraph(MessagesAnnotation)
    .addNode("agent", callLLM) // call this function for task
    .addNode("tools", toolNode) // call this function for tools
    .addEdge("__start__", "agent") // link from start to agent
    .addConditionalEdges("agent", whereToGo) // conditional edges to decide whether to go tools or end
    .addEdge("tools", "agent") // link from tools to agent
    .compile({
        checkpointer: checkPointer
    })

app.post("/chat-with-langgraph", async (req, res) => {
    const { message } = req.body;
    const result = await graph.invoke({
        messages: [
            {
                role: "human",
                content: message
            }
        ],
    }, {
        configurable: {
            thread_id: "1"
        }
    })
    return res.json(result);
})

app.listen(PORT, () => {
    console.log(`Server is running on port ${PORT}`)
})