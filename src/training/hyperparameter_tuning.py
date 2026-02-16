import optuna
from src.training.train_tft import train_tft_model

def objective(trial, df):

    config = {
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-4, 1e-2),
        "hidden_size": trial.suggest_int("hidden_size", 16, 64),
        "attention_heads": trial.suggest_int("attention_heads", 1, 4),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "batch_size": 64,
        "max_epochs": 10
    }

    model = train_tft_model(df, config)

    return model.trainer.callback_metrics["val_loss"].item()

def tune_hyperparameters(df, n_trials=10):

    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, df), n_trials=n_trials)

    return study.best_params
