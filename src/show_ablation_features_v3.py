
import os
import pickle

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_feature_names_v3.pkl"
)

with open(FEATURE_PATH, "rb") as file:
    feature_names = pickle.load(file)

removed_features = [
    "SrcLoss",
    "Loss",
    "SrcRate",
    "SrcLoad",
    "Load",
    "SAppBytes"
]

selected_features = [
    feature
    for feature in feature_names
    if feature not in removed_features
]

print("SELECTED FEATURES FOR 23-FEATURE MODEL")
print("--------------------------------------")

for index, feature in enumerate(selected_features):
    print(f"{index + 1:02d}. {feature}")

print("\nTotal selected features:", len(selected_features))
print("Removed features:", removed_features)
print("Total removed:", len(removed_features))
