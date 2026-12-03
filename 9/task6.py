# Zadanie 3
# Utwórz agenta z dwoma narzędziami dostępnymi:
# - ładowarką pdfów
# - narzędzie do streszcznia tekstów (tu moze być inny llm, dowolnie)
# Agent dostaje pdf (przykłąd w folderze: example.pdf) i zwraca streszczoną wersję użytkownikowi

def run():
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    from pypdf import PdfReader

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage
    from langchain.tools import tool
    from langchain.agents import create_agent

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    agent_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key
    )

    summarizer_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=gemini_api_key
    )

    @tool("pdf-loader")
    def load_pdf(file_path: str) -> str:

        path = Path(file_path)
        if not path.exists():
            return f"Error: File '{file_path}' not found."

        try:
            reader = PdfReader(path)
            pages_text = [page.extract_text() or "" for page in reader.pages]
            full_text = "\n".join(pages_text).strip()
            return full_text if full_text else "The PDF file is empty or contains no readable text."
        except Exception as e:
            return f"Error reading PDF file: {str(e)}"

    @tool("text-summarizer")
    def summarize_text(text: str) -> str:
        """
        Summarize a given long text into a concise, clear summary using a dedicated LLM.
        Use this tool after loading the text from a PDF file.
        """
        prompt = (
            "Summarize the following text concisely in bullet points, "
            "capturing the main ideas and key takeaways:\n\n"
            f"{text}"
        )
        summary_response = summarizer_llm.invoke([HumanMessage(content=prompt)])
        return summary_response.text

    agent = create_agent(
        model=agent_llm,
        tools=[load_pdf, summarize_text],
        system_prompt=(
            "You are a helpful document-processing assistant. "
            "When asked to summarize a PDF file, follow these steps strictly:\n"
            "1. Call 'pdf-loader' with the provided file path to extract the raw text.\n"
            "2. Pass the extracted text to 'text-summarizer' to generate a summary.\n"
            "3. Return the final summary clearly to the user."
        )
    )

    user_request = "Please load and summarize the PDF file: example.pdf"

    # noinspection PyTypeChecker
    response = agent.invoke({
        "messages": [HumanMessage(content=user_request)]
    })

    print(response["messages"][-1].text)