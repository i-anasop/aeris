"""Interactive, offline neural-network lab using take-separated CSI recordings."""
import copy
import json
import os
import threading
import traceback

import numpy as np
import torch
import torch.nn as nn

from .config import BASELINE_CLASSES, CLASSES, FS, STEP, USE, WIN
from .models import CNN1D
from .preprocess import deep_input
from .train import _apply_room_floors, _class_weights, _room_floors, load, metrics, remap_labels


def _take_split(items):
    rng = np.random.default_rng(2026)
    groups = {}
    for label in BASELINE_CLASSES:
        takes = [item for item in items if item[2] == CLASSES.index(label)]
        groups[label] = [takes[index] for index in rng.permutation(len(takes))]
    missing = [label for label, takes in groups.items() if len(takes) < 3]
    if missing:
        raise ValueError("The lab needs at least 3 separate source takes per class: " + ", ".join(missing))

    train_items, validation_items, test_items = [], [], []
    for takes in groups.values():
        validation_count = max(1, round(len(takes) * 0.2))
        test_count = max(1, round(len(takes) * 0.2))
        train_count = len(takes) - validation_count - test_count
        if train_count < 1:
            raise ValueError("Each class needs separate takes for training, validation, and testing.")
        train_items.extend(takes[:train_count])
        validation_items.extend(takes[train_count:train_count + validation_count])
        test_items.extend(takes[train_count + validation_count:])

    floors, fallback = _room_floors(train_items, {item[5] for item in items})
    return (
        _apply_room_floors(train_items, floors, fallback),
        _apply_room_floors(validation_items, floors, fallback),
        _apply_room_floors(test_items, floors, fallback),
        floors,
    )


def _stack(items):
    windows = np.concatenate([item[3] for item in items]).astype(np.float32)
    labels = np.concatenate([np.full(len(item[3]), item[2], dtype=np.int64) for item in items])
    return windows, remap_labels(labels, list(BASELINE_CLASSES))


def _augment(windows, seed):
    rng = np.random.default_rng(seed)
    copies = [windows]
    channel_count = windows.shape[2]
    channel_scale = rng.uniform(0.94, 1.06, size=(len(windows), 1, channel_count)).astype(np.float32)
    noise_scale = np.maximum(windows.std(axis=1, keepdims=True) * 0.025, 1e-4)
    jittered = windows * channel_scale + rng.normal(size=windows.shape).astype(np.float32) * noise_scale
    shifts = rng.integers(-12, 13, size=len(windows))
    for index, shift in enumerate(shifts):
        jittered[index] = np.roll(jittered[index], int(shift), axis=0)
    copies.append(jittered)
    gain = rng.uniform(0.9, 1.1, size=(len(windows), 1, 1)).astype(np.float32)
    copies.append(windows * gain)
    return np.concatenate(copies).astype(np.float32)


def _weights_and_gradients(model, gradient_norms):
    result = {}
    layers = (
        ("Conv1 filters", model.f[0]), ("Conv2 filters", model.f[4]),
        ("128 → classes", model.h[1]),
    )
    for title, layer in layers:
        weights = layer.weight.detach()
        if weights.ndim == 3:
            weights = weights.mean(dim=2)
        result[title] = weights.cpu().numpy().round(5).tolist()
    return {"weights": result, "gradient_norms": gradient_norms}


def _activation_summary(activations):
    summary = {}
    for name, values in activations.items():
        axes = (0, 2) if values.ndim == 3 else tuple(range(values.ndim - 1))
        summary[name] = values.detach().cpu().numpy().mean(axis=axes).round(5).tolist()
    return summary


def _input_summary(values):
    array = values.detach().cpu().numpy()
    array = np.sqrt(np.mean(array ** 2, axis=0))
    return "Input · 53 CSI channels", array.round(5).tolist()


class NeuralLab:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.artifact_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "models", "simulation_lab.pt")
        )
        model_dir = os.path.dirname(self.artifact_path)
        self.shared_model_path = os.path.join(model_dir, "shared_cnn1d.pt")
        self.shared_meta_path = os.path.join(model_dir, "shared_cnn1d.json")
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.generation = 0
        self.thread = None
        self.paused = False
        self.steps = 0
        self.stop_requested = False
        self.models = {}
        self.test_data = None
        self.test_scalers = {}
        self.status_data = self._empty_status()
        if os.path.isfile(self.artifact_path):
            self._load_pretrained()

    @staticmethod
    def _empty_status():
        return {
            "state": "idle", "message": "Ready to prepare the take-separated lab dataset.",
            "classes": list(BASELINE_CLASSES), "models": ["cnn1d"],
            "paused": False,
            "history": {"cnn1d": []}, "metrics": {},
            "weights": {}, "initial_weights": {}, "weight_deltas": {},
            "gradient_norms": {}, "update_norms": {}, "activations": {},
            "model_gradient_norms": {}, "model_update_norms": {}, "model_activations": {},
            "validation_samples": {},
            "split": None, "error": None,
        }

    def _load_pretrained(self):
        artifact = torch.load(self.artifact_path, map_location="cpu")
        if artifact.get("version") != 2:
            self.status_data.update(
                state="error",
                error="The saved Simulation model uses the older CNN architecture. Retrain the shared CNN.",
                message="Retrain the shared 1D-CNN to update the Simulation and Real-time model.",
            )
            return
        status = artifact.get("status")
        if not isinstance(status, dict) or status.get("state") != "complete":
            raise RuntimeError(f"Invalid simulation model status in {self.artifact_path}")

        model_states = artifact.get("models", {})
        model = CNN1D(len(USE), len(status["classes"]))
        model.load_state_dict(model_states["cnn1d"])
        model.eval()
        self.models = {"cnn1d": model}

        test_x = artifact["test_x"]
        test_y = artifact["test_y"]
        self.test_data = (test_x.numpy().copy(), test_y.numpy().copy())
        scalers = artifact["test_scalers"]
        self.test_scalers = {"cnn1d": float(scalers["cnn1d_std"])}
        status = copy.deepcopy(status)
        for key in (
            "history", "metrics", "weights", "initial_weights", "weight_deltas",
            "model_gradient_norms", "model_update_norms", "model_activations",
            "validation_samples",
        ):
            status[key] = {"cnn1d": status.get(key, {}).get("cnn1d", [] if key == "history" else {})}
        status["models"] = ["cnn1d"]
        status["completed_models"] = 1
        status["current_model"] = "cnn1d"
        status["message"] = "Pre-trained 1D-CNN · trained on recorded CSI."
        self.status_data = status

    def _save_pretrained(self):
        if self.test_data is None or set(self.models) != {"cnn1d"}:
            raise RuntimeError("Cannot save the simulation model before the 1D-CNN and test data are ready.")

        os.makedirs(os.path.dirname(self.artifact_path), exist_ok=True)
        temporary_path = self.artifact_path + ".tmp"
        shared_model_tmp = self.shared_model_path + ".tmp"
        shared_meta_tmp = self.shared_meta_path + ".tmp"
        status = self.status()
        model_state = {
            key: value.detach().cpu()
            for key, value in self.models["cnn1d"].state_dict().items()
        }
        artifact = {
            "version": 2,
            "status": status,
            "models": {"cnn1d": model_state},
            "test_x": torch.from_numpy(self.test_data[0]),
            "test_y": torch.from_numpy(self.test_data[1]),
            "test_scalers": {"cnn1d_std": self.test_scalers["cnn1d"]},
        }
        result = status["metrics"]["cnn1d"]
        split = status["split"]
        metadata = {
            "model": "cnn1d",
            "gstd": self.test_scalers["cnn1d"],
            "classes": list(status["classes"]),
            "win": WIN,
            "step": STEP,
            "fs": FS,
            "subcarriers": len(USE),
            "final_epochs": status["total_epochs"],
            "accuracy": result["accuracy"],
            "take_accuracy": None,
            "macro_f1": result["macro_f1"],
            "evaluated_takes": split["test_takes"],
            "evaluated_windows": result["test_windows"],
            "room_noise_floors": split["room_noise_floors"],
            "trained_on_synthetic_only": False,
            "evaluation": "Stratified whole-take holdout; held-out takes are never used for training.",
            "history": status["history"]["cnn1d"],
        }
        try:
            torch.save(artifact, temporary_path)
            os.replace(temporary_path, self.artifact_path)
            torch.save({"metadata": metadata, "state_dict": model_state}, shared_model_tmp)
            os.replace(shared_model_tmp, self.shared_model_path)
            with open(shared_meta_tmp, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=1)
                file.write("\n")
            os.replace(shared_meta_tmp, self.shared_meta_path)
        finally:
            for path in (temporary_path, shared_model_tmp, shared_meta_tmp):
                if os.path.exists(path):
                    os.remove(path)

    def status(self):
        with self.lock:
            return copy.deepcopy(self.status_data)

    def _update(self, generation, **values):
        with self.lock:
            if generation != self.generation:
                return
            self.status_data.update(values)

    def start(self, epochs, learning_rate):
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 200:
            raise ValueError("Epochs must be an integer from 1 to 200.")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
            raise ValueError("Learning rate must be a number from 0.00001 to 0.01.")
        if not 0.00001 <= learning_rate <= 0.01:
            raise ValueError("Learning rate must be from 0.00001 to 0.01.")
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("Training is already running; pause or reset it first.")
            self.generation += 1
            generation = self.generation
            self.paused = False
            self.steps = 0
            self.stop_requested = False
            self.models = {}
            self.test_data = None
            self.test_scalers = {}
            self.status_data = self._empty_status()
            self.status_data.update(state="preparing", message="Loading recordings and splitting by source take.")
            self.thread = threading.Thread(
                target=self._run, args=(generation, epochs, float(learning_rate)), daemon=True
            )
            self.thread.start()
            return self.status()

    def control(self, action):
        if action not in ("pause", "resume", "step", "reset"):
            raise ValueError("Choose pause, resume, step, or reset.")
        with self.condition:
            if action == "reset":
                self.stop_requested = True
                self.paused = False
                self.steps = 0
                self.generation += 1
                self.status_data = self._empty_status()
                self.status_data["state"] = "resetting" if self.thread and self.thread.is_alive() else "idle"
                self.status_data["message"] = "Reset requested; waiting for the current training step to finish."
                self.models = {}
                self.test_data = None
                self.test_scalers = {}
                self.condition.notify_all()
                return copy.deepcopy(self.status_data)
            if self.status_data["state"] != "training":
                raise RuntimeError("Training is not active.")
            if action == "pause":
                self.paused = True
                self.status_data["paused"] = True
                self.status_data["message"] = "Paused at the next epoch boundary."
            elif action == "resume":
                self.paused = False
                self.steps = 0
                self.status_data["paused"] = False
                self.status_data["message"] = "Training resumed."
            else:
                self.paused = True
                self.steps += 1
                self.status_data["paused"] = True
                self.status_data["message"] = "Advancing one epoch."
            self.condition.notify_all()
            return copy.deepcopy(self.status_data)

    def _wait_for_epoch(self, generation):
        with self.condition:
            while self.paused and self.steps == 0 and not self.stop_requested \
                    and generation == self.generation:
                self.condition.wait()
            if self.stop_requested or generation != self.generation:
                return False
            if self.paused and self.steps:
                self.steps -= 1
            return True

    def _run(self, generation, epochs, learning_rate):
        try:
            items = load(self.data_dir, classes=BASELINE_CLASSES)
            items = [item for item in items if not item[4]]  # recorded CSI only, never synthetic
            if not items:
                raise ValueError("No compatible CSI takes were found in the data folder.")
            train_items, validation_items, test_items, floors = _take_split(items)
            x_train, y_train = _stack(train_items)
            x_validation, y_validation = _stack(validation_items)
            x_test, y_test = _stack(test_items)
            x_augmented = _augment(x_train, seed=2026)
            y_augmented = np.tile(y_train, 3)
            split_data = {
                "training_takes": len(train_items), "validation_takes": len(validation_items),
                "test_takes": len(test_items), "training_windows": len(x_train),
                "augmented_training_windows": len(x_augmented),
                "validation_windows": len(x_validation), "test_windows": len(x_test),
                "augmentation": "channel gain ±6%, temporal shift ±12 samples, and 2.5% channel noise",
                "source_split": "seeded stratified whole-take split (2026); augmented variants are created from training takes only",
                "noise_floor_fit": "training Quiet takes only",
                "room_noise_floors": {room: float(value) for room, value in floors.items()},
            }
            self.test_data = (x_test, y_test)
            self._update(
                generation, state="training", message="Training the 1D-CNN on recorded CSI.",
                split=split_data, current_model="cnn1d", current_epoch=0, total_epochs=epochs,
                completed_models=0,
            )
            self._train_model(
                generation, x_augmented, y_augmented,
                x_validation, y_validation, x_test, y_test, epochs, learning_rate,
            )
            if self.stop_requested or generation != self.generation:
                return
            self._update(generation, state="complete", message="The 1D-CNN finished on the take-separated split.",
                         current_epoch=epochs, completed_models=1)
            self._save_pretrained()
        except Exception as exc:
            traceback.print_exc()
            self._update(generation, state="error", error=str(exc), message="Lab training failed.")
        finally:
            with self.lock:
                if self.thread is threading.current_thread():
                    self.thread = None
                if self.status_data["state"] == "resetting":
                    self.status_data["state"] = "idle"
                    self.status_data["message"] = "Reset complete."

    def _train_model(self, generation, x_train, y_train, x_validation, y_validation,
                    x_test, y_test, epochs, learning_rate):
        name = "cnn1d"
        torch.manual_seed(711)
        global_std = float(x_train.std()) + 1e-6
        train_x = torch.tensor(deep_input(x_train, global_std), dtype=torch.float32)
        validation_x = torch.tensor(deep_input(x_validation, global_std), dtype=torch.float32)
        test_x = torch.tensor(deep_input(x_test, global_std), dtype=torch.float32)
        model = CNN1D(len(USE), len(BASELINE_CLASSES))
        self.test_scalers[name] = global_std

        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        y_validation_tensor = torch.tensor(y_validation, dtype=torch.long)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long)
        class_weights = torch.tensor(_class_weights(y_train, len(BASELINE_CLASSES)), dtype=torch.float32)
        loss_function = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
        history = []
        best_loss, best_state, best_epoch = float("inf"), None, 0
        initial_weights = _weights_and_gradients(model, {})
        original_weights = initial_weights["weights"]
        self._update(generation, weights={**self.status_data["weights"], name: original_weights},
                     initial_weights={**self.status_data["initial_weights"], name: original_weights},
                     weight_deltas={**self.status_data["weight_deltas"], name: {
                         layer: [[0.0 for _ in row] for row in matrix]
                         for layer, matrix in original_weights.items()
                     }}, gradient_norms={}, update_norms={},
                     current_epoch=0, current_model=name)

        for epoch in range(1, epochs + 1):
            if not self._wait_for_epoch(generation):
                return
            model.train()
            order = torch.randperm(len(train_x))
            weighted_loss = 0.0
            seen = 0
            gradient_norms = {}
            update_norms = {}
            for start in range(0, len(order), 64):
                indices = order[start:start + 64]
                optimizer.zero_grad()
                loss = loss_function(model(train_x[indices]), y_train_tensor[indices])
                loss.backward()
                layer_squares = {}
                for parameter_name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        layer = parameter_name.split(".")[0]
                        layer_squares[layer] = layer_squares.get(layer, 0.0) + float(parameter.grad.norm().item() ** 2)
                gradient_norms = {layer: float(np.sqrt(value)) for layer, value in layer_squares.items()}
                before_update = {
                    parameter_name: parameter.detach().clone()
                    for parameter_name, parameter in model.named_parameters()
                }
                optimizer.step()
                update_squares = {}
                for parameter_name, parameter in model.named_parameters():
                    layer = parameter_name.split(".")[0]
                    difference = parameter.detach() - before_update[parameter_name]
                    update_squares[layer] = update_squares.get(layer, 0.0) + float(difference.norm().item() ** 2)
                update_norms = {layer: float(np.sqrt(value)) for layer, value in update_squares.items()}
                weighted_loss += float(loss.item()) * len(indices)
                seen += len(indices)

            model.eval()
            with torch.no_grad():
                validation_logits = model(validation_x)
                validation_loss = float(loss_function(validation_logits, y_validation_tensor).item())
                validation_accuracy = float((validation_logits.argmax(1) == y_validation_tensor).float().mean().item())
                train_logits = model(train_x)
                train_accuracy = float((train_logits.argmax(1) == y_train_tensor).float().mean().item())
                traced_logits, activations = model(validation_x[:1], trace=True)
                activation_summary = _activation_summary(activations)
                input_name, input_values = _input_summary(validation_x[0])
                activation_summary[input_name] = input_values
                sample_probabilities = torch.softmax(traced_logits, dim=1)[0].cpu().numpy()
                activation_summary["Output · class probabilities"] = sample_probabilities.round(5).tolist()

            row = {
                "epoch": epoch, "train_loss": weighted_loss / max(seen, 1),
                "validation_loss": validation_loss, "train_accuracy": train_accuracy,
                "validation_accuracy": validation_accuracy,
            }
            history.append(row)
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
            weight_data = _weights_and_gradients(model, gradient_norms)
            current_weights = weight_data["weights"]
            deltas = {
                layer: [
                    [round(value - initial, 5) for value, initial in zip(row, initial_row)]
                    for row, initial_row in zip(matrix, original_weights[layer])
                ]
                for layer, matrix in current_weights.items()
            }
            model_activations = {**self.status_data["model_activations"], name: activation_summary}
            model_gradients = {**self.status_data["model_gradient_norms"], name: gradient_norms}
            model_updates = {**self.status_data["model_update_norms"], name: update_norms}
            sample_window = x_validation[0]
            sample_activity = np.sqrt(np.mean(
                (sample_window - np.median(sample_window, axis=0)) ** 2, axis=1
            ))
            sample_signal = np.interp(
                np.linspace(0, len(sample_activity) - 1, 120),
                np.arange(len(sample_activity)), sample_activity,
            )
            sample = {
                "model": name,
                "true_label": BASELINE_CLASSES[int(y_validation[0])],
                "predicted_label": BASELINE_CLASSES[int(sample_probabilities.argmax())],
                "confidence": float(sample_probabilities.max()),
                "probabilities": {
                    label: float(value) for label, value in zip(BASELINE_CLASSES, sample_probabilities)
                },
                "signal": sample_signal.round(5).tolist(),
                "activations": activation_summary,
            }
            validation_samples = {**self.status_data["validation_samples"], name: sample}
            self._update(
                generation, history={**self.status_data["history"], name: history[-100:]},
                weights={**self.status_data["weights"], name: current_weights},
                initial_weights={**self.status_data["initial_weights"], name: original_weights},
                weight_deltas={**self.status_data["weight_deltas"], name: deltas},
                gradient_norms=gradient_norms, update_norms=update_norms,
                model_gradient_norms=model_gradients, model_update_norms=model_updates,
                activations=activation_summary, model_activations=model_activations,
                validation_samples=validation_samples,
                current_epoch=epoch, current_model=name,
                message=f"{name.upper()} epoch {epoch}/{epochs}",
            )
            if not self._still_current(generation):
                return

        if best_state is not None:
            model.load_state_dict(best_state)  # chosen on validation only; test takes stay unseen
        model.eval()
        with torch.no_grad():
            test_logits = model(test_x)
            probabilities = torch.softmax(test_logits, dim=1).numpy()
        predicted = probabilities.argmax(axis=1)
        result = metrics(y_test, predicted, list(BASELINE_CLASSES))
        result["test_windows"] = len(y_test)
        result["best_epoch"] = best_epoch
        self.models[name] = model
        current_metrics = copy.deepcopy(self.status_data["metrics"])
        current_metrics[name] = result
        self._update(generation, metrics=current_metrics, completed_models=1)

    def _still_current(self, generation):
        with self.lock:
            return not self.stop_requested and generation == self.generation

    def sample(self, model_name="cnn1d", label=None):
        if model_name != "cnn1d":
            raise ValueError("The simulation lab uses the 1D-CNN.")
        if label is not None and label not in BASELINE_CLASSES:
            raise ValueError("Choose one of the five recorded movement classes.")
        with self.lock:
            model = self.models.get(model_name)
            test_data = self.test_data
            scaler = self.test_scalers.get(model_name)
        if model is None or test_data is None:
            raise RuntimeError("Train the lab 1D-CNN before playing a sample.")
        x_test, y_test = test_data
        candidates = np.arange(len(x_test))
        if label is not None:
            candidates = candidates[y_test == BASELINE_CLASSES.index(label)]
            if not len(candidates):
                raise RuntimeError(f"No held-out test window is available for {label}.")
        index = int(np.random.default_rng().choice(candidates))
        window = x_test[index:index + 1]
        model.eval()
        with torch.no_grad():
            model_input = torch.tensor(deep_input(window, scaler), dtype=torch.float32)
            logits, activations = model(model_input, trace=True)
            probabilities = torch.softmax(logits, dim=1)[0].numpy()
        activation_summary = _activation_summary(activations)
        input_name, input_values = _input_summary(model_input[0])
        activation_summary[input_name] = input_values
        activation_summary["Output · class probabilities"] = probabilities.round(5).tolist()
        activity = np.sqrt(np.mean((window[0] - np.median(window[0], axis=0)) ** 2, axis=1))
        trace = np.interp(np.linspace(0, len(activity) - 1, 120), np.arange(len(activity)), activity)
        return {
            "model": model_name, "true_label": BASELINE_CLASSES[int(y_test[index])],
            "predicted_label": BASELINE_CLASSES[int(probabilities.argmax())],
            "confidence": float(probabilities.max()),
            "probabilities": {label: float(value) for label, value in zip(BASELINE_CLASSES, probabilities)},
            "signal": trace.round(5).tolist(),
            "activations": activation_summary,
        }
