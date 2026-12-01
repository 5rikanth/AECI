# Service Recommendation Dataset v2

Synthetic multilingual Hinglish/English emergency-service classification dataset.

Classes:
- ambulance
- police
- fire_brigade
- rescue
- multiple
- unknown

Sizes:
- train: 6000
- validation: 1200
- test: 1200
- challenge: 15

Each train/validation/test example uses a chat format compatible with Qwen
instruction tuning.

Important:
This is a synthetic dataset. It is intended for model development and
controlled evaluation, not as evidence of real-world emergency dispatch
performance.

The `multiple` class is explicitly represented for incidents requiring more
than one service. The challenge set contains hand-designed edge cases that
should NOT be used for training.
