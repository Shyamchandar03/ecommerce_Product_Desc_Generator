import dspy
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Configure DSPy with Azure OpenAI (gpt-4o-mini)
lm = dspy.LM(
    model=f"azure/{os.getenv('AZURE_STUDENT_DEPLOYMENT')}",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_base=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)
dspy.configure(lm=lm)

print(f"✓ DSPy configured with Azure OpenAI: {os.getenv('AZURE_STUDENT_DEPLOYMENT')}")

class ProductDescription(dspy.Signature):
    """Generate compelling e-commerce product descriptions from features."""

    features = dspy.InputField(desc="Product features as bullet points")
    description = dspy.OutputField(desc="Engaging marketing description (2-3 sentences)")

class ProductDescriptionGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(ProductDescription)

    def forward(self, features):
        result = self.generate(features=features)
        return result.description

if __name__ == "__main__":
    generator = ProductDescriptionGenerator()

    # Sample product features
    features = """
    - Wireless Bluetooth headphones
    - 30-hour battery life
    - Active noise cancellation
    - Foldable design
    - Available in black, white, silver
    """

    print("\nGenerating description...")
    description = generator(features=features)

    print("\n" + "="*60)
    print("PRODUCT DESCRIPTION:")
    print("="*60)
    print(description)
    print("="*60)    