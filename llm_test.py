from aiohttp import client
from openai import OpenAI
import time
from google import genai
from anthropic import Anthropic
import os
from dotenv import load_dotenv
import argparse

def load_keys():
    load_dotenv()  # This loads the variables from .env into os.environ
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    if not GEMINI_API_KEY or not OPENAI_API_KEY or not ANTHROPIC_API_KEY:
        raise ValueError("API keys not found in environment variables.")
    return GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY

def parse_args():
    # Set up argparse
    parser = argparse.ArgumentParser(description="LLM Test Script")
    parser.add_argument('--input', type=str, required=True, help='Input text for LLMs')
    parser.add_argument('--models', type=str, nargs='+', default=['openai', 'gemini', 'anthropic'], help='List of models to query (default: all)')
    return parser.parse_args()

def begin_timer():
    # Record the start time
    start_time = time.perf_counter()
    return start_time

def query_openai(OPENAI_API_KEY, args):
    client = OpenAI(
         api_key=OPENAI_API_KEY
         )

    response = client.responses.create(
         model="gpt-5-nano",
           input=args.input,
             store=True,
             timeout=120.0
             )

    return response.output_text

def query_gemini(GEMINI_API_KEY, args):
    # The client automatically gets the API key from the environment variable `GEMINI_API_KEY`.
    client = genai.Client()

    response = client.models.generate_content(
        model="gemini-3-flash-preview", contents=args.input
    )
    #print("Gemini raw response:", response)
    # Try accessing different attributes
    if hasattr(response, 'text') and response.text:
        return response.text
    elif hasattr(response, 'result') and hasattr(response.result, 'text'):
        return response.result.text
    elif hasattr(response, 'candidates') and response.candidates:
        return response.candidates[0].text
    else:
        return "No text found in Gemini response."

def query_anthropic(ANTHROPIC_API_KEY, args):
    client = Anthropic(api_key=ANTHROPIC_API_KEY)  
    # Define the message content
    user_message = args.input

    try:
        # Make the API call to create a message
        response =  client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=1000,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )

        return response.content[0].text

    except Exception as e:
        print(f"An error occurred: {e}")

def end_timer(start_time):
    end_time = time.perf_counter()

    # Calculate the elapsed time
    elapsed_time = end_time - start_time
    return elapsed_time

def main():
    GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY = load_keys()
    args = parse_args()
    if 'openai' in args.models:
        start_time = begin_timer()
        print("OpenAI response:", query_openai(OPENAI_API_KEY, args))
        elapsed_time = end_timer(start_time)
        print(f"The code block executed in {elapsed_time:.4f} seconds")
    if 'gemini' in args.models:
        start_time = begin_timer()
        print("Gemini response:", query_gemini(GEMINI_API_KEY, args))
        elapsed_time = end_timer(start_time)
        print(f"Gemini execution time: {elapsed_time:.4f} seconds")
    if 'anthropic' in args.models:
        start_time = begin_timer()
        print("Anthropic response:", query_anthropic(ANTHROPIC_API_KEY, args))
        elapsed_time = end_timer(start_time)
        print(f"Anthropic execution time: {elapsed_time:.4f} seconds")

if __name__ == "__main__":
    main()