from sklearn.neural_network import MLPClassifier
from eval_common import run, SEED

grid = {
    "clf__hidden_layer_sizes": [(64,), (128,), (64, 32)],
    "clf__alpha": [1e-4, 1e-2, 1.0],
    "clf__learning_rate_init": [1e-3, 1e-2],
}

if __name__ == "__main__":
    run("neural_network",
        MLPClassifier(max_iter=2000, random_state=SEED), grid)