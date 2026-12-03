.PHONY: app server frontend stop logs test-shell clean

VENV := .venv/bin/activate
SERVER_LOG := /tmp/sukoon_server.log
FRONTEND_LOG := /tmp/sukoon_frontend.log
FRONTEND_PORT := 3000
SERVER_PORT := 8000

app: stop server frontend
	@echo "Sukoon running: FastAPI backend on :$(SERVER_PORT), Frontend on :$(FRONTEND_PORT)"
	@echo "Open: http://localhost:$(FRONTEND_PORT)"

server:
	@echo "Starting Sukoon FastAPI server..."
	@-lsof -ti:$(SERVER_PORT) | xargs kill -9 2>/dev/null || true
	@bash -c 'source $(VENV) && GGUF_N_CTX=512 GGUF_MAX_TOKENS=80 GGUF_N_THREADS=4 nohup python3 main.py > $(SERVER_LOG) 2>&1 & echo $$! > /tmp/sukoon_server.pid'
	@sleep 3
	@cat $(SERVER_LOG) | tail -5

frontend:
	@echo "Starting Sukoon frontend on port $(FRONTEND_PORT)..."
	@-lsof -ti:$(FRONTEND_PORT) | xargs kill -9 2>/dev/null || true
	@bash -c 'cd frontend && nohup python3 server.py $(FRONTEND_PORT) > $(FRONTEND_LOG) 2>&1 & echo $$! > /tmp/sukoon_frontend.pid'
	@sleep 1
	@cat $(FRONTEND_LOG) | tail -3

stop:
	@echo "Stopping Sukoon services..."
	@-lsof -ti:$(SERVER_PORT) | xargs kill -9 2>/dev/null || true
	@-lsof -ti:$(FRONTEND_PORT) | xargs kill -9 2>/dev/null || true
	@rm -f /tmp/sukoon_server.pid /tmp/sukoon_frontend.pid
	@echo "All services stopped."

logs:
	@tail -f $(SERVER_LOG)

frontend-logs:
	@tail -f $(FRONTEND_LOG)

test-shell:
	@bash -c 'source $(VENV) && python3 models/generator.py'

clean:
	@rm -rf __pycache__ guardrails/__pycache__ models/__pycache__ *.pyc frontend/__pycache__
