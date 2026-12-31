# Ollama Chatbot Platform

**Important**: These instructions assume that Docker and the Docker Compose plugin are already installed and configured on your Linux system.

## 1. Initialize Directories

Run the following command from the project root:

```bash
mkdir -p .ollama es_data nginx-logs logs
```

## 2. Start the Platform

Choose one of the following modes:

- Emotion classification service:
    ```bash
    EMOTION_MODE=classifier docker compose --profile classifier up -d --build
    ```

- System prompt-based classification:
    ```bash
    EMOTION_MODE=system_prompt docker compose up -d --build
    ```

## 3. Download the Ollama Model

Once the containers are running, download the required model:

```bash
docker exec -it ollama ollama pull llama3.2:3b
```

## 4. Stop the Platform

Use the corresponding command based on the selected operating mode:

- Emotion classification service:
    ```bash
    docker compose --profile classifier down -v
    ```

- System prompt-based classification:
    ```bash
    docker compose down -v
    ```

---

To access frontend, copy-paste **http://localhost:8090/** into URL bar. Default username is **admin** and password **admin123**.
Kibana can be accessed via **http://localhost:5601**.
