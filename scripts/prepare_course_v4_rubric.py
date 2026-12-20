"""Annotate primary behaviors and alternative sufficient source paths for the fixed tasks."""
from scitrail.agent import atomic
from scitrail.course import load
from scitrail.course_v3 import INPUT, RUBRIC

OUTPUT = RUBRIC.with_name("course-v4-primary.json")

# Each clause lists equivalent locations. A proof path requires all its clauses.
def at(path, line, text):
    return [path, line, line, text]


def proof(*clauses):
    return [[*clause] if isinstance(clause[0], list) else [clause] for clause in clauses]


def item(key, *alternatives):
    return {"answers": [key], "proofs": alternatives}


def rows():
    train, cfg = "train.py", "configurator.py"
    wlm, lm = "main.py", "model.py"
    gcn, conv = "examples/gcn.py", "torch_geometric/nn/conv/gcn_conv.py"
    hydra = "src/train.py"
    vision = "references/classification/train.py"
    sklearn = "examples/ensemble/plot_gradient_boosting_early_stopping.py"
    cli_write = proof(at(cfg, 45, "globals()[key] = attempt"))
    recurrent = at(wlm, 107, "model = RNNModel(args.model")
    diffusion = proof([at(gcn, 19, "action='store_true'"), at(gcn, 37, "if args.use_gdc:")])
    normalization = proof([at(gcn, 53, "normalize=not args.use_gdc"),
                           at(gcn, 55, "normalize=not args.use_gdc")])
    adamw = item("uses_adamw",
                 proof(at(wlm, 110, "if args.use_optimizer:"), at(wlm, 111, "torch.optim.AdamW(")),
                 proof(at(wlm, 190, "if args.use_optimizer:"), at(wlm, 191, "optimizer.step()"),
                       at(wlm, 111, "torch.optim.AdamW(")))
    restores = item("restores_checkpoint", proof(at(train, 158, "init_from == 'resume'"),
                                               at(train, 162, "torch.load(")))
    ema = item("evaluates_ema", proof(at(vision, 353, "if args.test_only:"),
                                      [at(vision, 357, "if model_ema:"),
                                       at(vision, 349, 'checkpoint["model_ema"]')],
                                      at(vision, 358, "evaluate(model_ema, criterion")))
    # These two responses ask the same question. Either representation may supply the evidence.
    ema["answers"].append("method.1")
    return {
        "pyg-override": ("Dataset selected by the CLI override", {
            "selected_dataset": item("config", proof(at(gcn, 34, "Planetoid(path, args.dataset"))),
        }),
        "nano-resume": ("Resume before construction and effective checkpoint layer count", {
            "restore": restores,
            "effective_layers": item("config", proof(at(train, 158, "init_from == 'resume'"),
                                                      at(train, 167, "checkpoint_model_args[k]"))),
        }),
        "wlm-adamw": ("AdamW parameter update route", {"update_route": adamw}),
        "pyg-gdc": ("GDC preprocessing and convolution normalization", {
            "diffusion": item("config", diffusion), "normalize": item("layer_normalizes", normalization),
        }),
        "nano-stale": ("Effective layer count despite the historical note", {
            "effective_layers": item("config", cli_write),
        }),
        "wlm-stale": ("Actual GRU selection despite the historical note", {
            "selected_option": item("config", proof([at(wlm, 16, "'--model'"), recurrent])),
        }),
        "pyg-stale": ("Actual diffusion and normalization despite the historical note", {
            "diffusion": item("config", diffusion), "normalize": item("layer_normalizes", normalization),
        }),
        "nano-causal": ("Masking of future positions on the GPT attention path", {
            "causal_mask": item("method.1", proof([at(lm, 64, "is_causal=True"), at(lm, 68, "masked_fill(")])),
        }),
        "wlm-tied": ("Weight sharing on the selected recurrent route", {
            "tied_weights": item("method.2", proof(at(lm, 31, "if tie_weights:"),
                                                  at(lm, 34, "self.decoder.weight = self.encoder.weight"))),
        }),
        "pyg-norm": ("Whether the constructed GCN layers normalize internally", {
            "normalize": item("layer_normalizes", normalization),
        }),
        "hydra-composition": ("Composed optimizer setting and configured component construction", {
            "learning_rate": item("config", proof(at("configs/experiment/example.yaml", 26, "lr: 0.002"))),
            "data_module": item("data_module", proof(at("configs/data/mnist.yaml", 1, "MNISTDataModule"),
                                                     at(hydra, 58, "hydra.utils.instantiate(cfg.data)"))),
            "model": item("model", proof(at("configs/model/mnist.yaml", 1, "MNISTLitModule"),
                                         at(hydra, 61, "hydra.utils.instantiate(cfg.model)"))),
        }),
        "vision-ema-eval": ("EMA evaluation path and optimizer restore behavior", {
            "ema": ema,
            "optimizer_restore": item("restores_optimizer", proof(
                at(vision, 344, "if not args.test_only:"), at(vision, 345, "optimizer.load_state_dict("))),
        }),
        "sklearn-early-stopping": ("External comparison holdout and internal early-stop holdout", {
            "external": item("external_holdout", proof(at(sklearn, 54, "test_size=0.2"))),
            "internal": item("internal_holdout", proof(at(sklearn, 69, "validation_fraction=0.1"),
                                                        at(sklearn, 70, "n_iter_no_change=10"))),
        }),
    }


def build():
    tasks, gold, goals = load(INPUT), load(RUBRIC), rows()
    assert len(tasks) == 13 and {row["id"] for row in tasks} == goals.keys()
    result = {}
    for case in tasks:
        name = case["id"]
        purpose, behaviors = goals[name]
        for behavior in behaviors.values():
            for key in behavior["answers"]:
                fact, _, index = key.partition(".")
                spec = gold[name]["facts"][fact]
                if index:
                    assert 1 <= int(index) <= len(spec["items"])
            for path in behavior["proofs"]:
                for clause in path:
                    for file, start, end, token in clause:
                        lines = (INPUT.parent / case["root"] / file).read_text(encoding="utf-8").splitlines()
                        if not any(token in line for line in lines[start - 1:end]):
                            raise ValueError(f"Stale anchor: {name}: {file}:{start}")
        result[name] = {"purpose": purpose, "primary": behaviors}
    atomic(OUTPUT, result)


if __name__ == "__main__":
    build()
