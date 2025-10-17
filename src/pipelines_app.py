from transformers import pipeline
from typing import Any, Dict, cast

# Reference:
# https://huggingface.co/docs/transformers/main/en/main_classes/pipelines

# Initialize a question-answering pipeline with a pre-trained model.
qa_pipeline = pipeline("question-answering", model = "distilbert-base-uncased-distilled-squad")

context = "Hugging Face is a technology company that provides open-source NLP libraries..."
question = "What does Hugging Face provide?"

# Let the pipeline find the best answer based on the context provided.
answer = cast(Dict[str, Any], qa_pipeline(question=question, context=context))
print(f"Question: {question}")
print(f"Answer: {answer['answer']}")