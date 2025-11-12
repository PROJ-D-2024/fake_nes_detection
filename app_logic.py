import argparse, json
from experts.logic import LogicExpert

def read_text(args) -> str:
    if args.text: return args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f: return f.read()
    raise SystemExit("Provide --text or --file")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=str)
    p.add_argument("--file", type=str)
    p.add_argument("--use-model", action="store_true")
    p.add_argument("--model-id", type=str, help="HF model id or local folder path")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    text = read_text(args)

    expert = LogicExpert(
        use_model=args.use_model,
        model_id=args.model_id,
        prob_threshold=args.threshold
    )
    res = expert.analyze(text)

    print(f'LOGIC: {res["label"]} ({res["confidence"]:.2f})')
    print(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()
