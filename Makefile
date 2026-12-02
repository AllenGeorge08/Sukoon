.PHONY: run server test-shell clean

VENV := .venv/bin/activate
LOG := /tmp/sukoon_server.log

run: server

server:
	@echo "Starting Sukoon FastAPI server..."
	@bash -c 'source $(VENV) && GGUF_N_CTX=512 GGUF_MAX_TOKENS=80 GGUF_N_THREADS=4 nohup python3 main.py > $(LOG) 2>&1 & echo $$! > /tmp/sukoon_server.pid'
	@sleep 2
	@cat $(LOG) | tail -5

stop:
	@if [ -f /tmp/sukoon_server.pid ]; then kill $$(cat /tmp/sukoon_server.pid) 2>/dev/null || true; rm -f /tmp/sukoon_server.pid; fi
	@echo "Server stopped."

logs:
	@tail -f $(LOG)

test-shell:
	@bash -c 'source $(VENV) && python3 models/generator.py'

clean:
	@rm -rf __pycache__ guardrails/__pycache__ models/__pycache__ *.pyc
