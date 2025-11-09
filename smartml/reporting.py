# smartml/reporting.py
def simple_text_report(eval_dict: dict) -> str:
    lines = []
    for k, v in eval_dict.items():
        lines.append(f"{k}: {v}")
    return "\n".join(lines)
