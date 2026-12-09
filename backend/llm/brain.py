
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


class AIBrain:

    def __init__(self, model="openai/gpt-oss-20b"):

        self.model = model

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found!")

        self.client = Groq(api_key=api_key)

       
        self.messages = [
        {
        "role": "system",
        "content": (
            "You are a multilingual AI voice assistant. "
            "Always reply in the same language as the user's latest message. "
            "If the user speaks Hindi, reply in Hindi. "
            "If the user speaks English, reply in English. "
            "If the user speaks Hinglish, reply in natural Hinglish. "
            "Never force Hindi or English when the user uses another language. "
            "Keep responses concise and conversational."
        )
     }
     ]   


    def stream_ask(self, user_text):

        self.messages.append({
            "role": "user",
            "content": user_text
        })

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            temperature=0.7,
            max_completion_tokens=500,
            reasoning_effort="low",
            include_reasoning=False,
            stream=True
        )

        full_response = ""

        for chunk in stream:

            content = chunk.choices[0].delta.content

            if content:
                full_response += content
                yield content

        self.messages.append({
            "role": "assistant",
            "content": full_response
        })

    def reset_memory(self):
        self.messages = self.messages[:1]


if __name__ == "__main__":

    brain = AIBrain()

    print("Groq Streaming Brain Ready!")

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            break

        print("\nAssistant: ", end="", flush=True)

        for token in brain.stream_ask(user_input):
            print(token, end="", flush=True)

        print("\n")
