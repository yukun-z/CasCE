from model.cascade_evolution import CasCEModel


def build_model(args, device):
    return CasCEModel(
        args,
        num_time_steps=args.interval_num,
        device=device,
    )
