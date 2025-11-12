import argparse
import json
from experts.baseline import BaselineExpert

def read_text(args) -> str:
    if args.text:
        return args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            return f.read()
    raise SystemExit("Provide --text or --file")

def main():
    parser = argparse.ArgumentParser(description="Baseline zero-shot (roberta-large-mnli)")
    parser.add_argument("--text", type=str, help="Inline text to analyze")
    parser.add_argument("--file", type=str, help="Path to a text file")
    parser.add_argument("--device", type=int, default=None, help="-1/None=CPU, 0=GPU")
    args = parser.parse_args()

    text = read_text(args)

    expert = BaselineExpert(device=args.device)
    result = expert.analyze(text)

    print(f'BASELINE: {result["label"]} ({result["confidence"]:.2f})')
    print(json.dumps(result, ensure_ascii=False))
if __name__ == "__main__":
    main()
