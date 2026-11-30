"""Pull the fixed code out of a model answer, and the JSON verdict out of a judge answer."""
import json
import re


def extract_fixed_code(answer, answer_format):
    """Return the fixed code from the model's answer ('' if none found).

    markdown_code: MdEval asks for the code between ```lang ... ``` -> take the first code block.
    code_tags:     DebugBench asks for <code> ... </code>.
    If the expected wrapper is missing, fall back to the other one, then to the whole answer.
    """
    answer = answer or ""
    tagged = re.search(r"<code>\s*(.*?)\s*</code>", answer, re.S)
    fenced = re.search(r"```[^\n`]*\n(.*?)```", answer, re.S)
    first, second = (fenced, tagged) if answer_format == "markdown_code" else (tagged, fenced)
    for match in (first, second):
        if match:
            code = match.group(1)
            # Strip a code fence that some models put inside <code> tags
            inner = re.search(r"```[^\n`]*\n(.*?)```", code, re.S)
            return (inner.group(1) if inner else code).strip("\n")
    return answer.strip()


def extract_explanation(answer):
    match = re.search(r"<exp>\s*(.*?)\s*</exp>", answer or "", re.S)
    return match.group(1).strip() if match else ""


def extract_json(text, required_key=None):
    """Return the LAST JSON object in the judge's answer that has `required_key`
    (any object if required_key is None), or None if there is none.

    Searching from the end skips the judge's thinking before the verdict, and
    requiring a key skips small {...} pieces quoted from code inside the verdict.
    """
    text = text or ""
    decoder = json.JSONDecoder()
    for start in [m.start() for m in re.finditer(r"\{", text)][::-1]:
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (required_key is None or required_key in obj):
            return obj
    return None
