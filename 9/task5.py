# Zadanie 2
# 1) Załaduj klucz Gemini API key
# 2) Stwórz funkcję wiki-search, która przyjmuje temat zapytania i zwraca krótki opis z wikipedii
# 3) Tworzymy Agenta LangChain sugerowany model="gemini-2.5-flash"
# 4) Agent korzysta z narzędzia jeśli nie zna odpowiedzi
# 5) Agent zwraca odpwiedź 

def run():
    import os
    import wikipedia
    from dotenv import load_dotenv

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.tools import tool
    from langchain.agents import create_agent

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    @tool("wiki-search")
    def wiki_search(topic: str) -> str:
        """
        Search Wikipedia for a given topic and return a short summary.
        """
        try:
            return wikipedia.summary(topic, sentences=3, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as e:
            return wikipedia.summary(e.options[0], sentences=3, auto_suggest=False)
        except Exception as e:
            return f"Wikipedia lookup failed for '{topic}': {str(e)}"

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key
    )

    agent = create_agent(
        model=llm,
        tools=[wiki_search],
        system_prompt=(
            "You are a helpful AI assistant. "
            "Whenever the user asks about a topic, technology, place, or concept, "
            "you MUST ALWAYS use the 'wiki-search' tool first to get the information, "
            "if you don't know the answer. Base your response on the tool output. "
            "Only answer directly without tools for personal reminders or casual greetings."
        )
    )

    user_inputs = [
        "Remind me to buy milk",
        "Tell me about Python programming",
        "Tell me about the Eiffel Tower"
    ]


    for prompt_text in user_inputs:
        print(f"=== User: {prompt_text} ===")

        response = agent.invoke({
            "messages": [{"role": "user", "content": prompt_text}]
        })

        last_msg = response["messages"][-1]
        print(f"Agent: {last_msg.text}\n")