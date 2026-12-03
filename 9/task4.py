# Zadanie 1
# Uwaga: zadanie może być wykonane na przeróżne sposoby
# Stwórz Agenta AI, który zapamięta konwersacje - zarówno prompty użytkownika jak i własne odpowiedzi
# Przetestuj na podanej kowersacji

def run():
    import os
    from dotenv import load_dotenv

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.agents import create_agent

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt="You are a helpful AI assistant."
    )

    chat_history = []

    messages = [
        "My name is John",
        "I live in Berlin",
        "Where do I live and what is my name?"
    ]

    for user_msg in messages:
        print(f"User: {user_msg}")

        chat_history.append({"role": "user", "content": user_msg})
        response = agent.invoke({"messages": chat_history})
        chat_history = response["messages"]

        print(f"Agent: {chat_history[-1].content}\n")