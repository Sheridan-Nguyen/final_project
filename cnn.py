from transformers import Trainer, TrainingArguments, TimmWrapperForImageClassification, AutoImageProcessor
from PIL import Image
import torch
from datasets import load_dataset
from functools import partial
import numpy as np
from sklearn.metrics import jaccard_score

# get dicts from .txt
def txt2dict(file):
    rads_seq = ""
    with open(file, 'r', encoding='utf-8') as f:
        rads = f.read()
        rads_seq = rads.splitlines()

    label2id = {label:id for id, label in enumerate(rads_seq)}
    id2label = {id:label for label, id in label2id.items()}

    return label2id, id2label

# dataset{['image'] (PNG), ['labels'] (string)} ->
# dict{['pixel_values'] (tensor), ['labels'] (one hot)}
def preprocess_fn(examples, label2id, id2label, processor):
  # i made the labels lists of strings
  # , as is common with datasets i've seen
  text_labels = [labels for labels in examples['labels']]

  # set up a vector of 0s for each label for each example
  labels = torch.zeros(len(examples['labels']), len(id2label))

  # for each set of labels (one set per example)
  for i, label_list in enumerate(text_labels):
    # for each individual label in the set
    for label in label_list:
      # get the id of that label...
      label_id = label2id[label]
      # ... and set the index of the corresponding
      # position in the labels to 1, to indicate
      # that that example has that label
      labels[i,label_id] = 1.

  inputs = processor(images=list(examples['image']))
  inputs['labels'] = labels
  return inputs

# data collation
# mostly converting lists to tensors
def collate_fn(batch):
    return {
        'pixel_values': torch.stack([x['pixel_values'] for x in batch]),
        'labels': torch.stack([x['labels'] for x in batch])
    }

# Jaccard index
# i found this on stackoverflow
def metrics_fn(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = (torch.sigmoid(torch.tensor(logits)) >= 0.5).int().numpy()
    jaccard = jaccard_score(labels.astype(int), predictions, average="samples")

    return {"jaccard": jaccard}

# training loop
# also does validation
def training(model, dataset, eval_dataset, batch_size=16, epochs=3): 
    # evaluate at half-steps
    steps_per_epoch = int(np.ceil(len(dataset) / batch_size))
    eval_steps = max(1, steps_per_epoch // 2)

    training_args = TrainingArguments(
        output_dir="output_models/seres_1476",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size*2,
        num_train_epochs=epochs,
        learning_rate=2e-5,
        weight_decay=0.01,
        fp16=True,
        optim='adamw_torch',
        lr_scheduler_type="cosine",
        
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=eval_steps,
        save_steps=eval_steps,
        logging_strategy="steps",
        logging_steps=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_jaccard",
        greater_is_better=True,

        dataloader_num_workers=4,
        report_to="none",
        remove_unused_columns=False
    )

    trainer = Trainer(
       model=model,
       args=training_args,
       train_dataset=dataset,
       eval_dataset=eval_dataset,
       data_collator=collate_fn,
       compute_metrics=metrics_fn,
    )

    train_result = trainer.train()
    train_loss = train_result.training_loss
    return trainer, train_loss

# testing loop
def do_testing(trainer, test_split):
    results = trainer.evaluate(
        eval_dataset=test_split,
        metric_key_prefix="test"
    )

    test_loss = results["test_loss"]
    test_jaccard = results["test_jaccard"]

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_jaccard:.4f}")

    return test_loss, test_jaccard

if __name__ == "__main__":
    dataset = load_dataset("E:/code/datasets/AHD_U_1476")
    label2id, id2label = txt2dict("BF_labels.txt")

    # model and accelerator
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_name = 'timm/seresnet50.a2_in1k'
    processor = AutoImageProcessor.from_pretrained(model_name)
    processor.size = {
    "height": 64,
    "width": 64
    }
    model = TimmWrapperForImageClassification.from_pretrained(
    model_name,
        num_labels=len(id2label),
        label2id=label2id,
        id2label=id2label,
        problem_type='multi_label_classification',
        ignore_mismatched_sizes=True
    )
    model = model.to(device)

    # input conversion
    pickled_preprocess = partial(
        preprocess_fn,
        label2id=label2id,
        id2label=id2label,
        processor=processor
    )
    dataset.set_transform(pickled_preprocess)
    
    # make splits
    train_split = dataset['train']
    validation_split = dataset['validation']
    test_split = dataset['test']

    # do training, validation, testing
    trainer, train_loss = training(model, train_split, validation_split)
    do_testing(trainer, test_split)

    # cuda occasionally runs out of GPU memory halfway through testing, after which python may fail
    # in which case, comment out lines 177--84, uncomment the section below,
    # put in the right checkpoint, then run again

    # if it does so in training or evaluation, do NOT uncomment the section below nor comment out the one above,
    # just reduce batch size and then run again

    # checkpoint = "seres_0492/checkpoint-15375"
    # model = TimmWrapperForImageClassification.from_pretrained(checkpoint)
    # args = TrainingArguments(
    #     output_dir="output_dense",
    #     per_device_eval_batch_size=16,
    #     report_to="none",
    #     remove_unused_columns=False,
    #     fp16=torch.cuda.is_available()
    # )

    # trainer = Trainer(
    #     model=model,
    #     args=args,
    #     data_collator=collate_fn,
    #     compute_metrics=metrics_fn
    # )

    # do_testing(trainer, test_split)