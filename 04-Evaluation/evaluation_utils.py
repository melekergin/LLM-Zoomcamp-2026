import json
import time

from pydantic import ValidationError
from tqdm import tqdm
from rag_helper import RAGBase


def calc_price(usage):
    input_price_per_million = 0.75
    output_price_per_million = 4.50

    input_cost = (usage.input_tokens / 1_000_000) * input_price_per_million
    output_cost = (usage.output_tokens / 1_000_000) * output_price_per_million
    total_cost = input_cost + output_cost

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
    }


def calc_total_price(usages):
    total_cost = 0.0

    for usage in usages:
        cost = calc_price(usage)
        total_cost = total_cost + cost["total_cost"]

    return total_cost


def llm_structured(client, instructions, user_prompt, output_type, model="gpt-4o-mini"):
    schema_instructions = """
Return a JSON object with exactly these fields:
- reasoning: string
- score: one of [\"good\", \"bad\"]
Output only valid JSON and nothing else.
Do not include markdown, quotes, or any extra fields.
Example: {"reasoning": "The answer is correct because...", "score": "good"}
""".strip()

    messages = [
        {"role": "developer", "content": instructions + "\n\n" + schema_instructions},
        {"role": "user", "content": user_prompt}
    ]

    use_responses_parse = not model.startswith("llama-")

    if use_responses_parse:
        try:
            response = client.responses.parse(
                model=model,
                input=messages,
                text_format=output_type
            )
            return response.output_parsed, response.usage
        except Exception:
            pass

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.0,
    )

    response_text = response.choices[0].message.content
    data = json.loads(response_text)

    if isinstance(data, dict):
        if "response" in data and isinstance(data["response"], dict):
            data = data["response"]
        elif "evaluation" in data and isinstance(data["evaluation"], dict):
            data = data["evaluation"]
        elif len(data) == 1 and isinstance(next(iter(data.values())), dict):
            nested = next(iter(data.values()))
            output_fields = getattr(output_type, "model_fields", None)
            if output_fields is None:
                output_fields = getattr(output_type, "__fields__", {})

            if set(output_fields.keys()).issubset(set(nested.keys())):
                data = nested

    if not (isinstance(data, dict) and "reasoning" in data and "score" in data):
        raise ValueError(
            f"Unexpected structured output from model: {response_text}"
        )

    parsed_output = output_type(**data)

    return parsed_output, response.usage


def llm_structured_retry(
    client,
    instructions,
    user_prompt,
    output_type,
    model="gpt-4o-mini",
    max_retries=3,
):
    schema_hint = output_type.model_json_schema()
    full_instructions = (
        f"{instructions}\n\n"
        f"Respond ONLY with valid JSON matching this schema. "
        f"No markdown, no explanation, no code fences — raw JSON only.\n"
        f"Schema: {json.dumps(schema_hint)}"
    )

    messages = [
        {"role": "system", "content": full_instructions},
        {"role": "user", "content": user_prompt},
    ]

    last_error = None

    for attempt in range(max_retries):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )
        raw_text = response.choices[0].message.content

        cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

        try:
            parsed = output_type.model_validate_json(cleaned)
            return parsed, response.usage
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": f"That wasn't valid JSON matching the schema. Error: {e}. Please respond again with ONLY valid JSON."
            })

    raise ValueError(f"Failed to get valid structured output after {max_retries} attempts: {last_error}")


class RAGWithUsage(RAGBase):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.usages = []
        self.last_usage = None

    def reset_usage(self):
        self.usages = []
        self.last_usage = None

    def search(self, query, num_results=5):
        boost_dict = {"question": 1.0, "answer": 2.0, "section": 0.1}
        filter_dict = {"course": self.course}

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def llm(self, prompt):
        input_messages = [
            {"role": "developer", "content": self.instructions},
            {"role": "user", "content": prompt}
        ]

        response = self.llm_client.responses.create(
            model=self.model,
            input=input_messages
        )

        self.last_usage = response.usage
        self.usages.append(response.usage)

        return response.output_text

    def total_cost(self):
        return calc_total_price(self.usages)


def map_progress(pool, seq, f):
    results = []

    with tqdm(total=len(seq)) as progress:
        futures = []

        for el in seq:
            future = pool.submit(f, el)
            future.add_done_callback(lambda p: progress.update())
            futures.append(future)

        for future in futures:
            result = future.result()
            results.append(result)

    return results
