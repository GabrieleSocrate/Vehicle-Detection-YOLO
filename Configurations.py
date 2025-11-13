import os
import yaml
import json

# === Carica configurazioni dal dataset YAML ===
DATA_PATH = "G:/Il mio Drive/2. Advanced Programming and Deep Learning/VehiclesDetectionDataset"
DATA_YAML = os.path.join(DATA_PATH, "dataset.yaml")

with open(DATA_YAML, "r", encoding="utf-8") as f:
    ycfg = yaml.safe_load(f)

# Leggi i nomi delle classi
if isinstance(ycfg["names"], dict):
    NAMES = [ycfg["names"][i] for i in sorted(map(int, ycfg["names"].keys()))]
else:
    NAMES = list(ycfg["names"])

# Crea dizionario classi
CLASSES = {name: i for i, name in enumerate(NAMES)}

# Salva un classes.json
CLASSES_PATH = os.path.join(DATA_PATH, "classes.json")
with open(CLASSES_PATH, "w", encoding="utf-8") as f:
    json.dump(CLASSES, f, indent=2, ensure_ascii=False)

# === Definizione classe Configurations ===
class Configurations:
    DATA_PATH = DATA_PATH
    SPLIT_TRAIN = "train"
    IMAGES_DIR_TRAIN = os.path.join(DATA_PATH, SPLIT_TRAIN, "images")
    LABELS_DIR_TRAIN = os.path.join(DATA_PATH, SPLIT_TRAIN, "labels")

    SPLIT_TEST = "test"
    IMAGES_DIR_TEST = os.path.join(DATA_PATH, SPLIT_TEST, "images")
    LABELS_DIR_TEST = os.path.join(DATA_PATH, SPLIT_TEST, "labels")

    NAMES = NAMES
    CLASSES = CLASSES
    CLASSES_PATH = CLASSES_PATH

    BATCH_SIZE = 32
    EPOCHS = 50
    WARMUP_EPOCHS = 0
    LEARNING_RATE = 1e-4
    EPSILON = 1e-6
    IMAGE_SIZE = (416, 416)

    S = 7
    B = 2
    C = len(NAMES)

    NUM_WORKERS = os.cpu_count()