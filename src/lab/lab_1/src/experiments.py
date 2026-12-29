from lab_1.src import models, trainer


def run_experiment_suite(train_loader, val_loader, specs, device, seed=42):
    records = []
    results_by_id = {}
    models_by_id = {}

    for spec in specs:
        trainer.seed_everything(seed)
        model = models.FashionMLP(
            input_dim=784,
            hidden_dims=spec.hidden_dims,
            num_classes=10,
            activation=spec.activation,
            dropout=spec.dropout,
        )
        models.init_weights(model, spec.activation)
        total_params, _ = models.count_parameters(model)
        result = trainer.train_model(
            model,
            train_loader,
            val_loader,
            spec,
            device,
            seed=seed,
        )
        results_by_id[spec.exp_id] = result
        models_by_id[spec.exp_id] = model
        records.append(
            {
                "exp_id": spec.exp_id,
                "hidden_dims": str(tuple(spec.hidden_dims)),
                "activation": spec.activation,
                "dropout": float(spec.dropout),
                "optimizer": spec.optimizer,
                "lr": float(spec.lr),
                "weight_decay": float(spec.weight_decay),
                "total_params": int(total_params),
                "best_epoch": int(result.best_epoch),
                "final_train_acc": float(result.history[-1]["train_acc"]),
                "best_val_acc": float(result.best_val_acc),
                "best_val_loss": float(result.best_val_loss),
                "elapsed_sec": float(result.elapsed_sec),
            }
        )

    best_record = max(
        records,
        key=lambda row: (row["best_val_acc"], -row["best_val_loss"]),
    )
    selected_id = best_record["exp_id"]
    return {
        "records": records,
        "results_by_id": results_by_id,
        "models_by_id": models_by_id,
        "selected_exp_id": selected_id,
    }
