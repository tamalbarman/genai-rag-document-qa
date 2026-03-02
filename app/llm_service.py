import httpx

async def generate_answer(prompt: str):
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "prompt": prompt,
                "stream": False
            }
        )

    # Print raw response for debugging
    print("STATUS CODE:", response.status_code)
    print("RAW TEXT:", response.text)

    try:
        data = response.json()
    except Exception:
        return "Invalid JSON response from Ollama."

    return data.get("response", f"No 'response' key found. Full data: {data}")