DB_URL=postgresql://root:secret@localhost:5432/mcpuniverse?sslmode=disable

SHELL := /bin/bash
PYTHON_VERSION ?= 3.12
VENV_DIR ?= .venv
VENV_PYTHON := $(VENV_DIR)/bin/python
REQUIREMENTS ?= requirements.txt
DEV_REQUIREMENTS ?= dev-requirements.txt

ROCM_PATH_DETECTED := $(strip $(shell \
	detected=""; \
	if command -v hipconfig >/dev/null 2>&1; then \
		detected="$$(hipconfig --path 2>/dev/null)"; \
	elif [ -x /opt/rocm/bin/hipconfig ]; then \
		detected="$$(/opt/rocm/bin/hipconfig --path 2>/dev/null)"; \
	elif [ -e /opt/rocm ]; then \
		detected="/opt/rocm"; \
	else \
		detected="$$(find /opt -maxdepth 1 -mindepth 1 -type d -name 'rocm-*' 2>/dev/null | sort -V | tail -n 1)"; \
	fi; \
	if [ -n "$$detected" ] && [ -e "$$detected" ]; then \
		realpath "$$detected"; \
	fi))

ROCM_VERSION_RAW := $(strip $(shell \
	rocm_path='$(ROCM_PATH_DETECTED)'; \
	if [ -n "$$rocm_path" ] && [ -f "$$rocm_path/.info/version" ]; then \
		sed -n '1p' "$$rocm_path/.info/version"; \
	elif [ -n "$$rocm_path" ] && [ -x "$$rocm_path/bin/hipconfig" ]; then \
		"$$rocm_path/bin/hipconfig" --version 2>/dev/null | sed -n '1p' | sed 's/[- ].*//'; \
	elif [ -n "$$rocm_path" ]; then \
		basename "$$rocm_path" | sed -n 's/^rocm-//p'; \
	fi))

ROCM_VERSION := $(strip $(shell \
	raw='$(ROCM_VERSION_RAW)'; \
	if printf '%s' "$$raw" | grep -Eq '^7\.1'; then \
		echo '7.1'; \
	elif printf '%s' "$$raw" | grep -Eq '^7\.0'; then \
		echo '7.0'; \
	elif printf '%s' "$$raw" | grep -Eq '^6\.4'; then \
		echo '6.4'; \
	else \
		echo 'unknown'; \
	fi))

export ROCM_PATH := $(ROCM_PATH_DETECTED)
export CMAKE_PREFIX_PATH := $(if $(ROCM_PATH_DETECTED),$(ROCM_PATH_DETECTED):$(ROCM_PATH_DETECTED)/hip:/usr/local:/usr,/usr/local:/usr)
export MAX_JOBS ?= 8
export HIP_FORCE_DEV_KERNARG ?= 1
export HSA_NO_SCRATCH_RECLAIM ?= 1

test:
	PYTHONPATH=. pytest tests/

sqlc:
	sqlc generate

redis:
	docker run --name redis -p 6379:6379 -d redis:7.2-alpine

dropredis:
	docker stop redis
	docker container rm redis

postgres:
	docker run --name postgres -p 5432:5432 -e POSTGRES_USER=root -e POSTGRES_PASSWORD=secret -d postgres:15.13-alpine

droppostgres:
	docker stop postgres
	docker container rm postgres

createdb:
	docker exec -it postgres createdb --username=root --owner=root mcpuniverse

dropdb:
	docker exec -it postgres dropdb mcpuniverse

new_migration:
	migrate create -ext sql -dir mcpuniverse/app/db/migration -seq $(name)

migrateup:
	migrate -path mcpuniverse/app/db/migration -database "$(DB_URL)" -verbose up

migratedown:
	migrate -path mcpuniverse/app/db/migration -database "$(DB_URL)" -verbose down

dashboard:
	PYTHONPATH=. uvicorn mcpuniverse.dashboard.app:app

setup: setup-venv

setup-venv:
	@if ! command -v uv >/dev/null 2>&1; then \
		echo "ERROR: uv is required to create the virtual environment."; \
		exit 1; \
	fi
	@if [ -z "$(ROCM_PATH_DETECTED)" ] || [ "$(ROCM_VERSION)" = "unknown" ]; then \
		echo "ERROR: Supported ROCm installation not detected."; \
		echo "Detected path: $(if $(ROCM_PATH_DETECTED),$(ROCM_PATH_DETECTED),<none>)"; \
		echo "Detected version: $(if $(ROCM_VERSION_RAW),$(ROCM_VERSION_RAW),<unknown>)"; \
		exit 1; \
	fi
	@echo "Detected ROCm $(ROCM_VERSION_RAW) at $(ROCM_PATH_DETECTED)"
	@echo "Creating virtual environment with uv..."
	@uv venv $(VENV_DIR) --python $(PYTHON_VERSION)
	@echo "Installing PyTorch for ROCm $(ROCM_VERSION)..."
	@uv pip install --python $(VENV_PYTHON) --upgrade pip setuptools wheel
	@uv pip install --python $(VENV_PYTHON) setuptools==75.8.0 setuptools_scm packaging
	@if [ "$(ROCM_VERSION)" = "6.4" ]; then \
		uv pip install --python $(VENV_PYTHON) torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.4; \
	else \
		uv pip install --python $(VENV_PYTHON) --pre torch torchvision --index-url https://download.pytorch.org/whl/rocm$(ROCM_VERSION); \
	fi
	@echo "Installing Python dependencies..."
	@uv pip install --python $(VENV_PYTHON) -r $(REQUIREMENTS)
	@if [ -f $(DEV_REQUIREMENTS) ]; then \
		uv pip install --python $(VENV_PYTHON) -r $(DEV_REQUIREMENTS); \
	fi
	@echo "Setup complete. Activate with: source $(VENV_DIR)/bin/activate"

setup-rocprof-compute:
	@if [ ! -f /opt/rocm/libexec/rocprofiler-compute/requirements.txt ]; then \
		echo "ERROR: /opt/rocm/libexec/rocprofiler-compute/requirements.txt not found."; \
		exit 1; \
	fi
	@echo "Installing rocprof-compute Python dependencies into the current user site..."
	@python3 -m pip install --user --break-system-packages -r /opt/rocm/libexec/rocprofiler-compute/requirements.txt
	@echo "rocprof-compute dependencies installed."

cleanup-venv:
	@echo "Removing virtual environment..."
	@rm -rf $(VENV_DIR)
	@echo "Virtual environment removed."

ACTIVATE_VENV_CMD = exec bash -c "source $(VENV_DIR)/bin/activate && exec bash"
act:
	$(ACTIVATE_VENV_CMD)

kafka:
	docker run --name kafka -p 9092:9092 -d apache/kafka:4.1.0

dropkafka:
	docker stop kafka
	docker container rm kafka

rabbitmq:
	docker run --name rabbitmq -p 5672:5672 -p 15672:15672 -d rabbitmq:4.1.4-management

droprabbitmq:
	docker stop rabbitmq
	docker container rm rabbitmq

.PHONY: test sqlc redis dropredis postgres droppostgres createdb dropdb new_migration migrateup migratedown dashboard setup setup-venv setup-rocprof-compute cleanup-venv act kafka dropkafka rabbitmq droprabbitmq
