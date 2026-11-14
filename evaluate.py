from core.config import parse_args


def main() -> None:
    args = parse_args("Evaluate a trained CasCE checkpoint.")
    from core.runner import run_evaluation

    run_evaluation(args)


if __name__ == "__main__":
    main()
