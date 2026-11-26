
import json
import os

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MAPPING_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "graph_snapshots",
    "node_mapping.json"
)

with open(MAPPING_PATH, "r") as file:
    mapping = json.load(file)

print("NODE MAPPING VERIFICATION")
print("-------------------------")
print("Mapping type:", type(mapping).__name__)

if isinstance(mapping, dict):
    print("Number of mapped nodes:", len(mapping))
elif isinstance(mapping, list):
    print("Number of mapped nodes:", len(mapping))
else:
    print("Unexpected mapping format")
    raise TypeError("Node mapping must be a dictionary or list")

print("First few entries:", list(mapping.items())[:5] if isinstance(mapping, dict) else mapping[:5])
