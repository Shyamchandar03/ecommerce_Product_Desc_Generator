import dspy
import mlflow
from dotenv import load_dotenv
import os

load_dotenv()

# Configure DSPy with Azure OpenAI
lm = dspy.LM(
    model=f"azure/{os.getenv('AZURE_STUDENT_DEPLOYMENT')}",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_base=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)
dspy.configure(lm=lm)

# Configure MLflow
mlflow.set_tracking_uri("http://localhost:5001")

def load_optimized_model(model_uri):
    """Load optimized model from MLflow Model Registry"""
    print(f"Loading model from: {model_uri}")
    model = mlflow.dspy.load_model(model_uri)
    print("✓ Model loaded successfully")
    return model

if __name__ == "__main__":
    # Load model by URI (from gepa_optimizer output)
    # Or register to Model Registry and use: "models:/product-description-generator/1"
    model_uri = "models:/Product_Desc_Gen/latest"

    print("="*60)
    print("PRODUCTION PRODUCT DESCRIPTION GENERATOR")
    print("="*60)
    print()

    # Load model
    generator = load_optimized_model(model_uri)

    # Interactive loop
    print("\nEnter product features (or 'quit' to exit):\n")

    while True:
        print("-" * 60)
        features = input("Features: ").strip()

        if features.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not features:
            continue

        # Generate description
        result = generator(features=features)
        description = result.description if hasattr(result, 'description') else str(result)

        print(f"\nDescription:\n{description}\n")

