import requests

url = "http://127.0.0.1:8000/chat"

question = input("Enter your question: ")

response = requests.post(
    url,
    json={"question": question}
)

print(response.json())

