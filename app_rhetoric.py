import argparse, json
from experts.rhetoric import RhetoricExpert

def read_text(args) -> str:
    if args.text: return args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f: return f.read()
    raise SystemExit("Provide --text or --file")

def main():
    p = argparse.ArgumentParser(description="Rhetoric Expert (rule-first)")
    p.add_argument("--text", type=str)
    p.add_argument("--file", type=str)
    p.add_argument("--alpha", type=float, default=4.0)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    text = read_text(args)
    expert = RhetoricExpert(alpha=args.alpha, threshold=args.threshold)
    res = expert.analyze(text)
    print(f'RHETORIC: {res["label"]} ({res["confidence"]:.2f})')
    print(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()
