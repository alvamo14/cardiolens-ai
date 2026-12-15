CONFIG ?= configs/config.yaml
RUN = uv run

.PHONY: setup data train eval test app lint

setup:
	uv sync

data:
	$(RUN) python -m src.data.download --config $(CONFIG)

train:
	$(RUN) python -m src.train --config $(CONFIG)

eval:
	$(RUN) python -m src.evaluate --config $(CONFIG)

test:
	$(RUN) pytest -q

app:
	$(RUN) streamlit run app/streamlit_app.py

lint:
	$(RUN) ruff check src app tests
