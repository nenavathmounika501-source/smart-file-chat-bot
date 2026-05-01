from google import genai
client = genai.Client(api_key="AIzaSyAqkFY3p7qBsY0HU1lidT_I4QnVKlSKXPU")
for m in client.models.list():
    print(m.name)