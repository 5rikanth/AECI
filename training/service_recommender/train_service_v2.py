import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DATA_DIR = "service_recommendation_dataset_v2"
OUTPUT_DIR = "service_recommender_v2_lora"

print("=" * 70)
print("SERVICE RECOMMENDER V2 - LoRA TRAINING")
print("=" * 70)

# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------

dataset = load_dataset(
    "json",
    data_files={
        "train": f"{DATA_DIR}/train.jsonl",
        "validation": f"{DATA_DIR}/validation.jsonl",
    },
)

print(dataset)
print("Train:", len(dataset["train"]))
print("Validation:", len(dataset["validation"]))


# ------------------------------------------------------------
# TOKENIZER
# ------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

model.config.use_cache = False


# ------------------------------------------------------------
# FORMAT CHAT DATA
# ------------------------------------------------------------

def format_example(example):
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )


# ------------------------------------------------------------
# LoRA
# ------------------------------------------------------------

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)


# ------------------------------------------------------------
# TRAINING
# ------------------------------------------------------------

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=2,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=5e-5,

    warmup_ratio=0.05,

    weight_decay=0.01,

    logging_steps=20,

    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,

    fp16=True,

    gradient_checkpointing=True,

    report_to="none",

    max_length=512,

    packing=False,
)


# ------------------------------------------------------------
# TRAINER
# ------------------------------------------------------------

trainer = SFTTrainer(
    model=model,
    args=training_args,

    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],

    processing_class=tokenizer,

    peft_config=lora_config,

    formatting_func=format_example,
)


# ------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

trainer.train()


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

print("\nSaving LoRA adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print("Adapter:", OUTPUT_DIR)
