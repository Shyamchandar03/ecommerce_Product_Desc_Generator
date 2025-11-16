import dspy
import mlflow
from dotenv import load_dotenv
import os

# Setup
load_dotenv()

# Configure DSPy with Azure OpenAI
lm = dspy.LM(
    model=f"azure/{os.getenv('AZURE_STUDENT_DEPLOYMENT')}",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_base=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    cache=False  # Disable cache to ensure fresh calls are logged
)
dspy.configure(lm=lm)

# Configure MLflow
mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("product-description-tutorial")

mlflow.dspy.autolog(
    log_traces=True,  # Log execution traces
    log_compiles=True,  # Log optimization workflows
    log_evals=True  # Log evaluation results
)

print("✓ DSPy + MLflow configured")

# Same signature and module as before
class ProductDescription(dspy.Signature):
    """Generate compelling e-commerce product descriptions from features."""
    features = dspy.InputField(desc="Product features as bullet points")
    description = dspy.OutputField(desc="Engaging marketing description")

class ProductDescriptionGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.Predict(ProductDescription)

    def forward(self, features):
        return self.generate(features=features)

# Run experiment with tracking
if __name__ == "__main__":
    with mlflow.start_run(run_name="autolog-demo"):
        mlflow.log_param("model", os.getenv('AZURE_STUDENT_DEPLOYMENT'))

        generator = ProductDescriptionGenerator()
        features = """
        - Smart LED light bulb
        - 16 million colors
        - Voice control (Alexa, Google)
        - Scheduling and scenes
        - Energy efficient
        """

        # Call the generator
        description = generator(features=features)
        
        # Log the DSPy prompt - check LM's inspect_history
        try:
            import json
            history = lm.inspect_history(n=1)
            if history:
                # Log the full prompt/messages
                prompt_data = []
                for entry in history:
                    if hasattr(entry, 'get') or isinstance(entry, dict):
                        prompt_data.append(entry)
                    else:
                        # If it's an object, convert its attributes
                        prompt_data.append(str(entry))
                
                mlflow.log_text(json.dumps(prompt_data, indent=2, default=str), "dspy_prompt.txt")
                
                # Also log a readable version
                readable_prompt = "=== DSPy Generated Prompt ===\n\n"
                for i, entry in enumerate(history, 1):
                    readable_prompt += f"Call {i}:\n{entry}\n\n"
                mlflow.log_text(readable_prompt, "prompt_readable.txt")
        except Exception as e:
            print(f"Could not capture prompt: {e}")
        
        # Log input and output explicitly
        mlflow.log_param("features", features.strip())
        mlflow.log_text(description.description, "description.txt")
        
        print(f"\n{description.description}\n")
        print("✓ Check MLflow UI for traces!")