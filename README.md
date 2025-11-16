# E-commerce Product Description Generator

An AI-powered product description generator using DSPy and Azure OpenAI, with MLflow integration for experiment tracking and monitoring.

## Overview

This project demonstrates how to build an intelligent product description generator for e-commerce applications using:
- **DSPy**: A framework for programming language models
- **Azure OpenAI**: GPT-4o-mini model for text generation
- **MLflow**: Experiment tracking and model management

The system takes product features as bullet points and generates compelling, engaging marketing descriptions automatically.

## Features

- **AI-Powered Generation**: Uses Azure OpenAI GPT-4o-mini for high-quality descriptions
- **MLflow Integration**: Full experiment tracking with traces, metrics, and artifacts
- **Chain-of-Thought Reasoning**: Implements DSPy's ChainOfThought for better outputs
- **Prompt Logging**: Captures and logs DSPy-generated prompts for transparency
- **Modular Design**: Clean separation between basic and MLflow-enabled versions

## Project Structure

```
ecommerce_Product_Desc_Generator/
├── basic_dspy.py          # Basic DSPy implementation without tracking
├── dspy_mlflow.py         # DSPy with MLflow autologging
├── requirements.txt       # Python dependencies
├── sample env file        # Environment variable template
├── description.txt        # Sample output
└── mlartifacts/          # MLflow artifacts directory
```

## Prerequisites

- Python 3.8+
- Azure OpenAI account with API access
- MLflow server running (default: http://localhost:5001)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ecommerce_Product_Desc_Generator
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
# Copy the sample env file
cp "sample env file" .env

# Edit .env and add your credentials
```

## Configuration

Create a `.env` file with the following variables:

```ini
# Azure OpenAI Configuration (Required)
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_STUDENT_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

## Usage

### Basic Version (No Tracking)

Run the basic DSPy implementation:

```bash
python basic_dspy.py
```

This will:
- Configure DSPy with Azure OpenAI
- Generate a product description from sample features
- Display the output in the console

### MLflow Version (With Tracking)

1. Start MLflow server:
```bash
mlflow server --host 127.0.0.1 --port 5001
```

2. Run the MLflow-enabled version:
```bash
python dspy_mlflow.py
```

3. View results in MLflow UI:
```
http://localhost:5001
```

## Code Examples

### Defining a Product Description Signature

```python
class ProductDescription(dspy.Signature):
    """Generate compelling e-commerce product descriptions from features."""
    features = dspy.InputField(desc="Product features as bullet points")
    description = dspy.OutputField(desc="Engaging marketing description")
```

### Creating a Generator Module

```python
class ProductDescriptionGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(ProductDescription)

    def forward(self, features):
        return self.generate(features=features)
```

### Using the Generator

```python
generator = ProductDescriptionGenerator()

features = """
- Smart LED light bulb
- 16 million colors
- Voice control (Alexa, Google)
- Scheduling and scenes
- Energy efficient
"""

description = generator(features=features)
print(description.description)
```

## MLflow Features

The MLflow integration provides:

- **Autologging**: Automatic capture of DSPy traces and metrics
- **Prompt Tracking**: Logs DSPy-generated prompts for transparency
- **Artifact Logging**: Saves input features and output descriptions
- **Experiment Organization**: Groups runs under "product-description-tutorial"
- **Model Versioning**: Track different iterations and configurations

### What's Logged in MLflow

- **Parameters**: Model name, input features
- **Artifacts**: 
  - `dspy_prompt.txt` - Raw DSPy prompt data
  - `prompt_readable.txt` - Human-readable prompt
  - `description.txt` - Generated description
- **Traces**: Full execution trace with LLM calls
- **Metrics**: Latency and usage statistics

## Sample Output

**Input Features:**
```
- Smart LED light bulb
- 16 million colors
- Voice control (Alexa, Google)
- Scheduling and scenes
- Energy efficient
```

**Generated Description:**
```
Transform your home into a vibrant canvas with our Smart LED light bulb, 
featuring an astounding 16 million colors at your fingertips! Easily 
controllable via voice commands using Alexa or Google, this revolutionary 
bulb empowers you to set the mood with just your voice. Whether you're 
hosting a party, indulging in a movie night, or simply winding down after 
a long day, effortlessly create scenes and schedule lighting that reflect 
your lifestyle. Plus, with its energy-efficient design, you'll enjoy a 
beautifully lit home that's light on your energy bill, making it as 
environmentally friendly as it is stylish. Illuminate your space with 
limitless possibilities today!
```

## Troubleshooting

### Warning: Failed to set LM usage
Ensure your DSPy Module's `forward` method returns a `dspy.Prediction` object, not just a string:
```python
# Correct
def forward(self, features):
    return self.generate(features=features)

# Incorrect
def forward(self, features):
    return self.generate(features=features).description
```

### Prompt Section Empty in MLflow
The code includes prompt logging via `lm.inspect_history()` to capture DSPy-generated prompts.

### MLflow Connection Issues
Ensure MLflow server is running on the correct port:
```bash
mlflow server --host 127.0.0.1 --port 5001
```

## Dependencies

- `dspy-ai>=2.5.0` - DSPy framework
- `mlflow>=3.5.1` - Experiment tracking
- `python-dotenv>=1.0.0` - Environment variable management
- `pandas>=2.0.0` - Data handling

## Best Practices

1. **Return Prediction Objects**: Always return `dspy.Prediction` from `forward()` for proper tracking
2. **Use Descriptive Signatures**: Add clear docstrings and field descriptions
3. **Enable Cache Management**: Set `cache=False` for development to ensure fresh calls
4. **Track Experiments**: Use meaningful run names and experiment names
5. **Log Artifacts**: Save important inputs/outputs for reproducibility

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- DSPy team for the amazing framework
- Azure OpenAI for powerful language models
- MLflow for excellent experiment tracking capabilities
