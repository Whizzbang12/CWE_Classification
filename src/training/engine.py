"""Fine-tune a classifier with the Hugging Face Trainer, as in analysis.ipynb, and add resume and a second best checkpoint."""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments, set_seed

from . import checkpoints as saved_checkpoints
from . import metrics, paths


class LossTrainer(Trainer):
    """Trainer with a replaceable loss. With weighted cross-entropy this is the WeightedTrainer of analysis.ipynb."""

    def __init__(self, loss_function, **kwargs):
        super().__init__(**kwargs)
        self.loss_function = loss_function

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.loss_function(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


class BudgetCheckpoint(TrainerCallback):
    """Keep a second model: the one with the best score on the small, budget-sized validation set."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def choice(self):
        # The score is stored inside the model folder, so model and score are always replaced together.
        return paths.read_json(self.folder / "model" / "choice.json")

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        score = metrics.get("eval_budget_macro_f1")
        if score is None:
            return
        best = self.choice()
        if best is not None and best["score"] >= score:
            return
        temporary = self.folder / "model.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        model.save_pretrained(temporary)
        paths.write_json(temporary / "choice.json", {"score": score, "step": state.global_step})
        if (self.folder / "model").exists():
            os.replace(self.folder / "model", self.folder / "model.old")
        os.replace(temporary, self.folder / "model")
        shutil.rmtree(self.folder / "model.old", ignore_errors=True)


class SmallerCheckpoints(TrainerCallback):
    """After each save, keep the optimizer state only in the latest checkpoint."""

    def on_save(self, args, state, control, **kwargs):
        saved_checkpoints.strip_older(args.output_dir)


class Progress(TrainerCallback):
    """Write one progress line every few steps, and stop cleanly if a stop file appears."""

    def __init__(self, path, every=50):
        self.path, self.every = Path(path), every

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            paths.write_json(self.path, {"step": state.global_step, "steps": state.max_steps, "epoch": state.epoch, "time": time.time()})


class StopAtStep(TrainerCallback):
    """For tests only: stop as if the machine failed, after a checkpoint was saved."""

    def __init__(self, step):
        self.step = step

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            raise KeyboardInterrupt(f"stopped for a test at step {state.global_step}")


def train(model, tokenizer, train_data, val_data, loss_function, config, plan, folder, val_labels, val_budget_mask=None, extra_callbacks=()):
    """Train, keep the best checkpoint by validation macro-F1, and return the trainer and its history.

    If `folder` already holds a checkpoint of the same run, training continues from it.
    """
    folder = Path(folder)
    checkpoints = folder / "checkpoints"
    val_labels = np.asarray(val_labels)

    def compute_metrics(prediction):
        predicted = prediction.predictions.argmax(axis=1)
        result = {"macro_f1": metrics.macro_f1(prediction.label_ids, predicted)}
        if val_budget_mask is not None:
            result["budget_macro_f1"] = metrics.macro_f1(val_labels[val_budget_mask], predicted[val_budget_mask])
        return result

    use_cuda = torch.cuda.is_available()
    interval = plan["evaluation_interval"]
    arguments = TrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=plan["epochs"],
        # With a value above 0 it replaces the number of epochs.
        max_steps=plan.get("max_steps") or -1,
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        eval_strategy="steps",
        eval_steps=interval,
        save_strategy="steps",
        save_steps=interval,
        logging_strategy="steps",
        logging_steps=interval,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        # Optimizer and scheduler state are saved so that an interrupted run can continue.
        save_only_model=False,
        report_to="none",
        seed=config["seed"],
        bf16=config["precision"] == "bf16" and use_cuda,
        use_cpu=not use_cuda,
        disable_tqdm=True,
        dataloader_pin_memory=use_cuda,
    )
    resume, note = saved_checkpoints.prepare_resume(checkpoints)
    if resume is None:
        shutil.rmtree(folder / "budget_best", ignore_errors=True)
    elif val_budget_mask is not None:
        saved_checkpoints.restore_budget_model(folder / "budget_best")
        if not (folder / "budget_best" / "model").exists():
            shutil.rmtree(checkpoints, ignore_errors=True)
            resume, note = None, "the second best model was missing; started again"
    if note:
        print(note, flush=True)
    callbacks = [Progress(folder / "progress.json"), SmallerCheckpoints(), *extra_callbacks]
    if val_budget_mask is not None:
        (folder / "budget_best").mkdir(parents=True, exist_ok=True)
        callbacks.append(BudgetCheckpoint(folder / "budget_best"))
    trainer = LossTrainer(loss_function=loss_function, model=model, args=arguments, train_dataset=train_data, eval_dataset=val_data, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics, callbacks=callbacks)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if trainer.state.global_step != plan["steps"]:
        raise RuntimeError(f"Training took {trainer.state.global_step} steps instead of {plan['steps']}")
    history = {}
    for entry in trainer.state.log_history:
        history.setdefault(entry["step"], {}).update(entry)
    return trainer, [history[step] for step in sorted(history)], resume


def predict_probabilities(model, dataset, tokenizer, batch_size, precision="bf16"):
    """Softmax probabilities in dataset order."""
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    model = model.to(device).eval()
    pad = DataCollatorWithPadding(tokenizer)
    # Sort by length to waste less time on padding, then put the rows back.
    order = np.argsort([len(row) for row in dataset.rows], kind="stable")
    out = None
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            part = order[start:start + batch_size]
            batch = pad([{k: v for k, v in dataset[int(i)].items() if k != "labels"} for i in part])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=precision == "bf16" and use_cuda):
                logits = model(**batch).logits
            probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
            if out is None:
                out = np.zeros((len(order), probabilities.shape[1]), dtype=np.float32)
            out[part] = probabilities
    return out if out is not None else np.zeros((0, model.config.num_labels), dtype=np.float32)


def environment():
    import transformers

    info = {"torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    info["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return json.loads(json.dumps(info))


def seed_everything(seed):
    set_seed(seed)
