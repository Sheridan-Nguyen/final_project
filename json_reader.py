import json
import csv

def read_trains(sampling_rate, state_path, tgt_path):
    # open log file
    with open(state_path, "r") as f:
        state = json.load(f)

    steps = len(state["log_history"])

    # initialize metrics
    lr = []
    train_loss = []
    epoch = []

    # read metrics
    for i in range(0, steps, sampling_rate):
        entry = state["log_history"][i]

        # filter for training entries
        if "loss" in entry and "learning_rate" in entry:
            lr.append(entry["learning_rate"])
            train_loss.append(entry["loss"])
            epoch.append(entry["epoch"])

    # put metrics into csv
    with open(tgt_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "lr"])
        writer.writerows(zip(epoch, train_loss, lr))

def read_evals(state_path, tgt_path):
    # open log file
    with open(state_path, "r") as f:
        state = json.load(f)

    steps = len(state["log_history"])
    
    # initialize metrics
    eval_loss = []
    eval_accuracy = []
    epoch = []

    # read metrics
    for i in range(0, steps):
        entry = state["log_history"][i]

        # filter for training entries
        if "eval_loss" in entry:
            eval_loss.append(entry["eval_loss"])
            eval_accuracy.append(entry["eval_jaccard"])
            epoch.append(entry["epoch"])

    # put metrics into csv
    with open(tgt_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "eval_loss", "eval_accuracy"])
        writer.writerows(zip(epoch, eval_loss, eval_accuracy))

sampling_rate = 10
models = ["dense", "seres", "swin"]

# read the three model outputs in seen
src_directory = "output_models/seen/"
tgt_directory = "statistics/raw/"
for model in models:
    state_path = src_directory + model + "_seen/checkpoint-42708/trainer_state.json"
    tgt_path = tgt_directory + model + "_seen_0001_train.csv"
    read_trains(sampling_rate, state_path, tgt_path)
    tgt_path = tgt_directory + model + "_seen_0001_eval.csv"
    read_evals(state_path, tgt_path)

# read the nine model outputs in unseen
src_directory = "output_models/unseen/"
for model in models:
    state_path = src_directory + model + "_0492/checkpoint-15375/trainer_state.json"
    tgt_path = tgt_directory + model + "_unseen_0492_train.csv"
    read_trains(sampling_rate, state_path, tgt_path)
    tgt_path = tgt_directory + model + "_unseen_0492_eval.csv"
    read_evals(state_path, tgt_path)

for model in models:
    state_path = src_directory + model + "_0984/checkpoint-33666/trainer_state.json"
    tgt_path = tgt_directory + model + "_unseen_0984_train.csv"
    read_trains(sampling_rate, state_path, tgt_path)
    tgt_path = tgt_directory + model + "_unseen_0984_eval.csv"
    read_evals(state_path, tgt_path)

for model in models:
    state_path = src_directory + model + "_1476/checkpoint-47103/trainer_state.json"
    tgt_path = tgt_directory + model + "_unseen_1476_train.csv"
    read_trains(sampling_rate, state_path, tgt_path)
    tgt_path = tgt_directory + model + "_unseen_1476_eval.csv"
    read_evals(state_path, tgt_path)