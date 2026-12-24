CONTAINER_ENGINE ?= $(shell command -v podman 2>/dev/null || command -v docker 2>/dev/null)
HASSFEST_IMAGE ?= ghcr.io/home-assistant/hassfest:latest

.PHONY: test hassfest full-test format

test:
	uv run tox

hassfest:
	@if [ -z "$(CONTAINER_ENGINE)" ]; then \
		echo "Error: podman or docker is required to run hassfest" >&2; \
		exit 1; \
	fi
	$(CONTAINER_ENGINE) run --rm -v "$(CURDIR):/github/workspace:ro" $(HASSFEST_IMAGE)

full-test: test hassfest

format:
	uv run ruff format custom_components tests scripts
	uv run ruff check --fix custom_components tests scripts
