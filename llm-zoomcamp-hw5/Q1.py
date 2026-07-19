from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)

from starter import index, client   # reuse what starter.py already built
from rag_helper import RAGTraced

traced_rag = RAGTraced(index=index, llm_client=client, model="llama-3.3-70b-versatile")

query = "How does the agentic loop keep calling the model until it stops?"
answer = traced_rag.rag(query)
print(answer)