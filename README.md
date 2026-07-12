# LLMOps Stack — vLLM + Nginx + Prometheus + Grafana + MLflow

A self-hosted, production-style LLM inference stack. Nginx sits in front as an
authenticated gateway, vLLM serves the model with an OpenAI-compatible API,
Prometheus scrapes vLLM's metrics, Grafana visualizes them, and MLflow
captures client-side traces (via LangChain autologging).

```
Client --HTTP--> [Nginx :8000] --Authorized--> [vLLM :8000] --> /v1/chat/completions
                                                     |
                                                  /metrics
                                                     v
                                              [Prometheus :9090]
                                                     |
                                               Stored Metrics
                                                     v
                                               [Grafana :3000]
```

## Project layout

```
.
├── docker-compose.yml
├── nginx/
│   └── nginx.conf
├── prometheus/
│   └── prometheus.yml
├── grafana/
│   ├── provisioning/
│   │   ├── datasources/datasource.yml
│   │   └── dashboards/dashboards.yml
│   └── dashboards/vllm_dashboard.json
├── client.ipynb
├── pyproject.toml
├── .env.example
└── .gitignore
```

## 1. Prerequisites

- A machine (or cloud GPU instance, e.g. Vast.ai) with an NVIDIA GPU, Docker,
  and the NVIDIA Container Toolkit installed.
- A Hugging Face access token with permission to download the model
  (`Qwen/Qwen3-4B-Instruct-2507` by default).

## 2. Configure

```bash
cp .env.example .env
# edit .env and set HF_TOKEN=hf_xxx...
```

By default the Nginx gateway checks for the header
`Authorization: Bearer MLEXPERT_RULES`. **Change this secret** in
`nginx/nginx.conf` before deploying anywhere public.

## 3. Deploy

```bash
docker compose up -d --build
```

This starts:

| Service    | Port | Purpose                                   |
|------------|------|--------------------------------------------|
| nginx      | 8000 | Public, authenticated entry point           |
| vllm       | —    | Internal only, reached through nginx        |
| prometheus | 9090 | Metrics storage / query UI                  |
| grafana    | 3000 | Dashboards (default login `admin`/`admin`)  |
| mlflow     | 5000 | Experiment tracking UI                      |

If deploying on Vast.ai, forward these ports in your instance's Docker
options: `-p 8000:8000 -p 3000:3000 -p 9090:9090 -p 5000:5000`.

## 4. First start

vLLM needs time to download and load the model. The healthcheck gives it a
300s grace period (`start_period`) before Docker considers it unhealthy.
Watch progress with:

```bash
docker compose logs -f vllm
```

## 5. Use the client

Open `client.ipynb`, set `SERVER_API` to your host's IP, and run the cells.
It uses LangChain's `init_chat_model` against the OpenAI-compatible vLLM
endpoint (through Nginx) and logs every call to MLflow automatically via
`mlflow.langchain.autolog()`.

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="Qwen/Qwen3-4B-Instruct-2507",
    model_provider="openai",
    base_url=f"http://{SERVER_API}:8000/v1",
    api_key="MLEXPERT_RULES",
)
```

## 6. Dashboards

Open Grafana at `http://<host>:3000`. The Prometheus datasource and the
"MLExpert vLLM Dashboard" (requests, latency, throughput, prompt/generation
length distribution) are auto-provisioned on startup.

## 7. Local (non-Docker) inference test

For a quick sanity check without the full stack, `transformers` can load and
run the model directly:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-4B-Instruct-2507"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype="auto", device_map="auto"
)

prompt = "Give me a short introduction to large language model."
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

generated_ids = model.generate(**model_inputs, max_new_tokens=16384)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
content = tokenizer.decode(output_ids, skip_special_tokens=True)
print(content)
```

## Notes

- Only Nginx's port needs to be public; keep vLLM, Prometheus, Grafana, and
  MLflow behind your firewall/VPN in real deployments, or add auth in front
  of them too.
- Swap the model by changing `--model` in the `vllm` service's `command` in
  `docker-compose.yml`.
# ngnx-graffana-mlflow-vllm
