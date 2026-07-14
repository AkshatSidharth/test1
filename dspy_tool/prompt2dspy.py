#!/usr/bin/env python3
"""
prompt2dspy: turn a plain-English prompt into runnable DSPy code.

Usage:
    python prompt2dspy.py "summarize a news article into 3 bullet points"
    python prompt2dspy.py                      # interactive mode, one prompt per line
    python prompt2dspy.py --out-dir generated "translate text to French"

Set OPENAI_API_KEY (and optionally DSPY_MODEL, default "openai/gpt-4o-mini")
to let DSPy itself design the Signature. Without an API key, a rule-based
fallback generator is used instead so the tool still works offline.
"""

import argparse
import os
import re
import sys

try:
    import dspy
except ImportError:
    dspy = None


def slugify(text, default="Task"):
    words = re.findall(r"[A-Za-z0-9]+", text)[:6]
    name = "".join(w.capitalize() for w in words)
    return name or default


def snake_case(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class PromptToDSPySpec(dspy.Signature if dspy else object):
    """Design a DSPy Signature for the task described by a user's natural-language prompt."""

    user_prompt = dspy.InputField(desc="The task the user wants an LLM prompt for") if dspy else None
    task_name = dspy.OutputField(desc="Short PascalCase name for the task, valid as a Python identifier") if dspy else None
    task_instructions = dspy.OutputField(desc="Clear one-paragraph instructions for the Signature docstring") if dspy else None
    input_field_spec = dspy.OutputField(
        desc="Comma-separated `name: description` pairs for each input field the task needs"
    ) if dspy else None
    output_field_spec = dspy.OutputField(
        desc="Comma-separated `name: description` pairs for each output field the task should produce"
    ) if dspy else None
    module_type = dspy.OutputField(
        desc="Either 'ChainOfThought' if the task benefits from step-by-step reasoning, or 'Predict' otherwise"
    ) if dspy else None


def parse_field_list(raw, fallback):
    fields = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk:
            name, desc = chunk.split(":", 1)
        else:
            name, desc = chunk, ""
        name = re.sub(r"\W+", "_", name.strip()).strip("_").lower()
        if name:
            fields.append((name, desc.strip()))
    return fields or fallback


def configure_lm():
    if dspy is None:
        return False
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return False
    model = os.environ.get("DSPY_MODEL", "openai/gpt-4o-mini")
    try:
        lm = dspy.LM(model)
        dspy.configure(lm=lm)
        return True
    except Exception as exc:
        print(f"[prompt2dspy] could not configure DSPy LM ({exc}); falling back to rule-based mode", file=sys.stderr)
        return False


def generate_with_llm(user_prompt):
    predictor = dspy.Predict(PromptToDSPySpec)
    result = predictor(user_prompt=user_prompt)

    task_name = slugify(result.task_name)
    inputs = parse_field_list(result.input_field_spec, [("input_text", "the input for the task")])
    outputs = parse_field_list(result.output_field_spec, [("output", "the result of the task")])
    module_type = "ChainOfThought" if "chain" in result.module_type.lower() else "Predict"
    return task_name, result.task_instructions.strip(), inputs, outputs, module_type


REASONING_HINTS = ("explain", "reason", "why", "step by step", "step-by-step", "analyze", "justify")
TASK_PATTERNS = [
    (("summar",), [("document", "the text to summarize")], [("summary", "a concise summary")]),
    (("translat",), [("text", "the text to translate"), ("target_language", "the language to translate into")],
     [("translation", "the translated text")]),
    (("classif", "categoriz", "label"), [("text", "the text to classify")], [("label", "the predicted category")]),
    (("extract",), [("text", "the source text")], [("extracted_data", "the extracted information")]),
    (("answer", "question"), [("question", "the question to answer"), ("context", "background context, if any")],
     [("answer", "the answer to the question")]),
]


def generate_rule_based(user_prompt):
    task_name = slugify(user_prompt)
    lower = user_prompt.lower()

    inputs, outputs = [("input_text", "the input for the task")], [("output", "the result of the task")]
    for keywords, in_fields, out_fields in TASK_PATTERNS:
        if any(k in lower for k in keywords):
            inputs, outputs = in_fields, out_fields
            break

    module_type = "ChainOfThought" if any(h in lower for h in REASONING_HINTS) else "Predict"
    instructions = user_prompt.strip().rstrip(".") + "."
    return task_name, instructions, inputs, outputs, module_type


def render_dspy_code(task_name, instructions, inputs, outputs, module_type):
    input_lines = "\n".join(
        f'    {name} = dspy.InputField(desc="{desc}")' for name, desc in inputs
    )
    output_lines = "\n".join(
        f'    {name} = dspy.OutputField(desc="{desc}")' for name, desc in outputs
    )
    forward_args = ", ".join(name for name, _ in inputs)
    forward_kwargs = ", ".join(f"{name}={name}" for name, _ in inputs)
    call_kwargs = ", ".join(f'{name}="..."' for name, _ in inputs)

    return f'''import dspy


class {task_name}Signature(dspy.Signature):
    """{instructions}"""

{input_lines}

{output_lines}


class {task_name}Module(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.{module_type}({task_name}Signature)

    def forward(self, {forward_args}):
        return self.generate({forward_kwargs})


if __name__ == "__main__":
    import os

    lm = dspy.LM(os.environ.get("DSPY_MODEL", "openai/gpt-4o-mini"))
    dspy.configure(lm=lm)

    program = {task_name}Module()
    result = program({call_kwargs})
    print(result)
'''


def generate(user_prompt, use_llm):
    if use_llm:
        try:
            return generate_with_llm(user_prompt) + (True,)
        except Exception as exc:
            print(f"[prompt2dspy] LLM generation failed ({exc}); falling back to rule-based mode", file=sys.stderr)
    return generate_rule_based(user_prompt) + (False,)


def process_prompt(user_prompt, out_dir, use_llm):
    task_name, instructions, inputs, outputs, module_type, used_llm = generate(user_prompt, use_llm)
    code = render_dspy_code(task_name, instructions, inputs, outputs, module_type)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{snake_case(task_name)}.py")
    with open(out_path, "w") as f:
        f.write(code)

    mode = "LLM-designed" if used_llm else "rule-based"
    print(f"# ({mode} signature) saved to {out_path}\n")
    print(code)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate DSPy code from a plain-English prompt.")
    parser.add_argument("prompt", nargs="*", help="the prompt to convert; omit for interactive mode")
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "generated"),
                         help="directory to write generated .py files into")
    args = parser.parse_args()

    if dspy is None:
        print("dspy is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)

    use_llm = configure_lm()
    if not use_llm:
        print("[prompt2dspy] no OPENAI_API_KEY found; using rule-based generation", file=sys.stderr)

    if args.prompt:
        process_prompt(" ".join(args.prompt), args.out_dir, use_llm)
        return

    print("prompt2dspy interactive mode. Type a prompt and press Enter (Ctrl-D or 'exit' to quit).")
    while True:
        try:
            line = input("\nprompt> ").strip()
        except EOFError:
            break
        if not line or line.lower() in ("exit", "quit"):
            break
        process_prompt(line, args.out_dir, use_llm)


if __name__ == "__main__":
    main()
