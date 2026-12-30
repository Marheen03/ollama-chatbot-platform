# Ollama Chatbot Platform

### Simple instructions to start the app (preferably on any Linux distribution).

The following commands should be typed in terminal (valid values for EMOTION_MODE variable are either `system_prompt` or `classifier`):

1. `mkdir -p .ollama es_data nginx-logs logs`
2. `EMOTION_MODE=[EMOTION_MODE] docker compose up -d --build`

Since Ollama model won't be downloaded automatically, it should be downloaded after running the app and executing. This is simply done by the following command in terminal:

- `docker exec -it ollama ollama pull llama3.2:3b`

---

To shut down all containers and delete all data:

- `docker compose down -v`

---

To access frontend, copy-paste **http://localhost:8090/** into URL bar. Default username is **admin** and password **admin123**.
Kibana can be accessed via **http://localhost:5601**.
