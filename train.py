from core.config import parse_args


def main() -> None:
    args = parse_args("Train CasCE for cascade popularity prediction.")
    from core.runner import run_training

    run_training(args)


if __name__ == "__main__":
    main()
