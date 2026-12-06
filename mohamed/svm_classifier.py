from sklearn.svm import SVC
from eval_common import run

grid = [
    {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100],
     "clf__gamma": ["scale", 0.001, 0.01, 0.1]},
    {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10]},
]

if __name__ == "__main__":
    run("svm", SVC(), grid)