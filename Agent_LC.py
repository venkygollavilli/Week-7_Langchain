
import os
import sys

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import Tool, initialize_agent, AgentType
from langchain_community.tools import TavilySearchResults
from langchain.chains.llm_math.base import LLMMathChain
#    pip install langchain-google-genai langchain-community
# Retrieve the keys from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY environment variable is NOT set.")
    sys.exit(1)

if not TAVILY_API_KEY:
    print("Warning: TAVILY_API_KEY environment variable is NOT set. Search will fail.")
#  Initialize the LLM (Gemini)
# Pass the google_api_key explicitly to ChatGoogleGenerativeAI 
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0, # Low temperature for reliable agent reasoning
    google_api_key=GEMINI_API_KEY, # Explicitly use the key you retrieved
    verbose=False 
)
# Tavily search tool (reads TAVILY_API_KEY from environment)
search_tool = TavilySearchResults(
    max_results=5,
    include_answer=True,
    include_raw_content=False, # Set to False to keep the output concise
    api_key=TAVILY_API_KEY, # Pass the key directly to the tool for reliability
)
# LLMMath calculator tool 
llm_math_chain = LLMMathChain.from_llm(llm=llm, verbose=False)

def run_calculation(query: str) -> str:
    """Wrapper for LLMMathChain to use as a Tool"""
    try:
        # The LLM is used to parse the natural language query into a mathematical expression.
        result = llm_math_chain.run(query)
        return str(result)
    except Exception as e:
        return f"Error calculating: {e}"

calculator_tool = Tool(
    name="Calculator",
    func=run_calculation,
    description="Use this tool for mathematical calculations, such as addition, subtraction, multiplication, division, and powers."
)

tools = [search_tool, calculator_tool]
# Initialize the Agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    # Zero-shot React uses the model's reasoning trace (Thought, Action, Observation)
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True,
)
#Ask Questions
questions = [
    "What is the capital of France?",
    "What is 25 raised to the power of 0.5?",
    "Who is the CEO of Tesla?",
    "What is 512 divided by 8?"
]
for q in questions:
    print(f"QUESTION: {q}")
      # Run the agent
    answer = agent.run(q)
    print(f"FINAL ANSWER: {answer}")
