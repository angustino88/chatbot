import os

# App imports construct the client, even when individual tests inject mocks.
# Use an offline endpoint so tests never require a real provider key.
os.environ["LLM_BASE_URL"] = "http://llm.invalid/v1"
os.environ["LLM_API_KEY"] = "unit-test-placeholder"
os.environ["MODEL_NAME"] = "unit-test-model"