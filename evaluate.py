import dspy
import mlflow
from dotenv import load_dotenv
import os
import pandas as pd

load_dotenv()

# Setup Azure OpenAI
lm = dspy.LM(
    model=f"azure/{os.getenv('AZURE_STUDENT_DEPLOYMENT')}",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_base=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)
dspy.configure(lm=lm)

mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("product-description-tutorial")
mlflow.dspy.autolog(log_traces=True, log_evals=True)

# Signature and Module (same as before)
class ProductDescription(dspy.Signature):
    """Generate compelling e-commerce product descriptions from features."""
    features = dspy.InputField(desc="Product features as bullet points")
    description = dspy.OutputField(desc="Engaging marketing description")

class ProductDescriptionGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(ProductDescription)

    def forward(self, features):
        return self.generate(features=features)

# Load dataset
def load_dataset():
    df = pd.read_csv("products.csv")
    examples = []
    for _, row in df.iterrows():
        examples.append(
            dspy.Example(
                features=row['features'],
                ideal_description=row['ideal_description']
            ).with_inputs('features')  # Mark 'features' as input field
        )
    return examples

# Evaluation metric (returns float for DSPy compatibility)
def quality_metric(example, prediction, trace=None):
    """
    Simple metric: Check if generated description is similar length
    and contains key product terms.

    Returns float score (0.0 to 1.0) for DSPy evaluator.
    """
    generated = prediction.description if hasattr(prediction, 'description') else str(prediction)
    ideal = example.ideal_description

    # Check length (should be 150-350 chars)
    length_ok = 150 <= len(generated) <= 350

    # Extract key terms from features
    features_lower = example.features.lower()
    key_terms = [term.strip('- ') for term in features_lower.split('\n') if term.strip()]

    # Check if at least 50% of key terms are mentioned
    mentions = sum(1 for term in key_terms if any(word in generated.lower() for word in term.split()[:3]))
    coverage = mentions / len(key_terms) if key_terms else 0

    # Score: 0.5 for length, 0.5 for coverage
    score = (0.5 if length_ok else 0.0) + (0.5 if coverage >= 0.5 else 0.0)
    return score

# Run evaluation
if __name__ == "__main__":
    print("Loading dataset...")
    dataset = load_dataset()
    print(f"✓ Loaded {len(dataset)} examples")

    # Split train/test
    train_set = dataset[:7]
    test_set = dataset[7:]

    print(f"✓ Train: {len(train_set)}, Test: {len(test_set)}")

    with mlflow.start_run(run_name="baseline-evaluation"):
        mlflow.log_param("model", os.getenv('AZURE_STUDENT_DEPLOYMENT'))
        mlflow.log_param("predictor", "ChainOfThought")
        mlflow.log_param("dataset_size", len(dataset))

        # Create generator
        generator = ProductDescriptionGenerator()

        # Evaluate on test set
        print("\nEvaluating...")
        scores = []
        for i, example in enumerate(test_set):
            prediction = generator(features=example.features)
            score = quality_metric(example, prediction)
            scores.append(score)
            print(f"  Example {i+1}: {score:.2f}")

        avg_score = sum(scores) / len(scores)

        # Log metrics
        mlflow.log_metric("avg_quality_score", avg_score)
        mlflow.log_metric("num_evaluated", len(test_set))

        print(f"\n✓ Average quality score: {avg_score:.2f}")
        print("✓ Logged to MLflow")