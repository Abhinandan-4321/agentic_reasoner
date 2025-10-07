# Agentic Reasoner

This project implements a fine-tuned language model that can solve multiple-choice questions with step-by-step reasoning. The model is trained to analyze problems, provide reasoning, and select the correct answer option.

## Project Structure

- `src/train_agent.py`: Script to fine-tune the model on training data
- `src/infer_agent_with_reasoning.py`: Script to run inference with reasoning steps
- `data/`: Directory containing training and test datasets
- `models/`: Directory where trained models are saved

## Setup

1. Create and activate a virtual environment:

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

To train the model on your dataset:

```bash
python src/train_agent.py
```

This will:
- Load training data from `data/train.csv`
- Fine-tune a Flan-T5 model
- Save the trained model to `models/agent_model/`
- Generate validation results in `validation_results.csv`

### Running Inference

To generate predictions with reasoning on test data:

```bash
python src/infer_agent_with_reasoning.py
```

This will:
- Load the fine-tuned model from `models/agent_model/`
- Process test data from `data/test.csv`
- Generate predictions with reasoning for each question
- Save results to `output.csv`

## Data Format

### Training Data (`data/train.csv`)
- `topic`: Subject area of the question
- `problem_statement`: The question text
- `answer_option_1` through `answer_option_5`: Multiple choice options
- `correct_option_number`: The number of the correct option
- `solution`: The reasoning/explanation for the correct answer

### Test Data (`data/test.csv`)
- Same format as training data, but without `correct_option_number` and `solution`

## Output Format

The inference script generates `output.csv` with:
- `topic`: Subject area of the question
- `problem_statement`: The question text
- `solution`: The model's reasoning
- `correct option`: The model's predicted answer

## Troubleshooting

If you encounter memory issues during training, try:
1. Reducing batch size in `train_agent.py`
2. Using a smaller model like "google/flan-t5-small" instead of "google/flan-t5-base"
3. Disabling fp16 training by setting `fp16=False` in the training arguments
