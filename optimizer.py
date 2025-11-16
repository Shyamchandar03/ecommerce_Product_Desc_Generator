import os
import dspy
import mlflow
import mlflow.dspy
from dotenv import load_dotenv
import pandas as pd

# Load environment variables
load_dotenv()

# Configure MLflow tracking
mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("product-description-gepa")

# Enable MLflow autologging for DSPy
mlflow.dspy.autolog(
    log_compiles=True,
    log_evals=True,
    log_traces_from_compile=True
)

print("="*80)
print("GEPA OPTIMIZATION: Product Description Generator")
print("="*80)

# ============================================================================
# MODEL SETUP
# ============================================================================

def setup_student_model():
    """Configure Azure OpenAI GPT-4o-mini as student model"""
    student_lm = dspy.LM(
        model=f"azure/{os.getenv('AZURE_STUDENT_DEPLOYMENT')}",
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_base=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION")
    )
    return student_lm

def setup_reflection_model():
    """Configure Azure OpenAI GPT-4.1 for GEPA reflection"""
    reflection_lm = dspy.LM(
        model=f"azure/{os.getenv('AZURE_REFLECTION_DEPLOYMENT')}",
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_base=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=1.0  # Higher temperature for diverse reflection
    )
    return reflection_lm

# ============================================================================
# DATA LOADING
# ============================================================================

def load_dataset(csv_path="products.csv", train_ratio=0.7):
    """Load and split training examples from CSV"""
    df = pd.read_csv(csv_path)
    examples = []

    for _, row in df.iterrows():
        example = dspy.Example(
            features=row['features'].strip(),
            ideal_description=row['ideal_description'].strip()
        ).with_inputs('features')
        examples.append(example)

    # Split into train and validation
    split_idx = int(len(examples) * train_ratio)
    trainset = examples[:split_idx]
    valset = examples[split_idx:]

    print(f"\nLoaded {len(examples)} total examples")
    print(f"  Training: {len(trainset)} examples")
    print(f"  Validation: {len(valset)} examples")

    return trainset, valset

# ============================================================================
# DSPY MODULE
# ============================================================================

class ProductDescription(dspy.Signature):
    """
    Generate compelling e-commerce product descriptions from features.

    The description should:
    - Highlight key benefits and use cases
    - Use persuasive, benefit-focused language
    - Be concise (2-3 sentences, 150-300 characters)
    - Mention unique selling points
    """

    features = dspy.InputField(desc="Product features as bullet points")
    description = dspy.OutputField(desc="Engaging marketing description")

class ProductDescriptionGenerator(dspy.Module):
    """DSPy module for generating product descriptions"""

    def __init__(self):
        super().__init__()
        self.generate_description = dspy.Predict(ProductDescription)

    def forward(self, features):
        result = self.generate_description(features=features)
        return result

# ============================================================================
# EVALUATION METRIC (WITH FEEDBACK FOR GEPA)
# ============================================================================

class ScoreWithFeedback(float):
    """
    Float subclass that acts like a number but also carries feedback for GEPA.
    """
    def __new__(cls, score, feedback=""):
        instance = super().__new__(cls, score)
        instance.feedback = feedback
        return instance

    def __getitem__(self, key):
        """Support dict-style access for GEPA"""
        if key == 'score':
            return float(self)
        elif key == 'feedback':
            return self.feedback
        raise KeyError(key)

    def __contains__(self, key):
        """Support 'in' operator"""
        return key in ['score', 'feedback']

def quality_metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
    """
    Comprehensive evaluation metric for product descriptions.
    Returns ScoreWithFeedback for GEPA optimization.
    """
    generated = prediction.description if hasattr(prediction, 'description') else str(prediction)
    ideal = example.ideal_description

    feedback_parts = []
    score_components = []

    # 1. Length check
    length_ok = 150 <= len(generated) <= 350
    score_components.append(1.0 if length_ok else 0.0)
    if not length_ok:
        if len(generated) < 150:
            feedback_parts.append("Too brief; add more benefit details")
        else:
            feedback_parts.append("Too long; be more concise")

    # 2. Coverage of key product features
    features_lower = example.features.lower()
    key_terms = [term.strip('- ') for term in features_lower.split('\n') if term.strip()]
    mentions = sum(1 for term in key_terms if any(word in generated.lower() for word in term.split()[:3]))
    coverage = mentions / len(key_terms) if key_terms else 0
    score_components.append(coverage)

    if coverage < 0.5:
        missing = [term for term in key_terms if not any(word in generated.lower() for word in term.split()[:3])]
        feedback_parts.append(f"Missing features: {', '.join(missing[:2])}")

    # 3. Benefit-focused language
    benefit_words = ['experience', 'enjoy', 'achieve', 'enhance', 'perfect', 'designed', 'featuring']
    has_benefits = any(word in generated.lower() for word in benefit_words)
    score_components.append(1.0 if has_benefits else 0.3)

    if not has_benefits:
        feedback_parts.append("Use benefit-focused language")

    # 4. Sentence structure (should be 2-3 sentences)
    sentences = [s for s in generated.split('.') if s.strip()]
    sentence_count_ok = 2 <= len(sentences) <= 3
    score_components.append(1.0 if sentence_count_ok else 0.5)

    if not sentence_count_ok:
        feedback_parts.append(f"Should have 2-3 sentences, has {len(sentences)}")

    # Calculate final score
    final_score = sum(score_components) / len(score_components)

    # Generate feedback
    if final_score >= 0.85:
        feedback = f"Excellent! Score: {final_score:.2f}"
    elif final_score >= 0.6:
        feedback = f"Good but improvable. Score: {final_score:.2f}. " + " ".join(feedback_parts)
    else:
        feedback = f"Needs work. Score: {final_score:.2f}. " + " ".join(feedback_parts)
        feedback += f"\n  Expected style: {ideal[:100]}..."
        feedback += f"\n  Got: {generated[:100]}..."

    # Return ScoreWithFeedback
    return ScoreWithFeedback(final_score, feedback)

# ============================================================================
# MLFLOW PROMPT REGISTRY
# ============================================================================

def register_dspy_prompt(module, name, commit_message, tags=None):
    """
    Extract and register a DSPy module's prompt to MLflow Prompt Registry.
    Handles ChainOfThought wrappers correctly.
    """
    # Extract the predictor from the module
    predictor = module.generate_description

    # Build prompt representation
    prompt_parts = []

    # For ChainOfThought, access internal predictor
    signature = None
    internal_predictor = None

    if hasattr(predictor, 'named_predictors'):
        for pred_name, pred in predictor.named_predictors():
            if 'predict' in pred_name.lower():
                internal_predictor = pred
                break

    # Get signature from internal predictor if available
    check_predictor = internal_predictor if internal_predictor else predictor

    if hasattr(check_predictor, 'extended_signature'):
        signature = check_predictor.extended_signature
    elif hasattr(check_predictor, 'signature'):
        signature = check_predictor.signature

    if signature:
        prompt_parts.append("=== DSPy Signature ===")
        prompt_parts.append(f"Task: {signature.__doc__ or 'No description'}")
        prompt_parts.append(f"\nInput Fields:")
        for field_name, field in signature.input_fields.items():
            desc = field.json_schema_extra.get('desc', 'No description') if field.json_schema_extra else 'No description'
            prompt_parts.append(f"  - {field_name}: {desc}")

        prompt_parts.append(f"\nOutput Fields:")
        for field_name, field in signature.output_fields.items():
            desc = field.json_schema_extra.get('desc', 'No description') if field.json_schema_extra else 'No description'
            prompt_parts.append(f"  - {field_name}: {desc}")

    # Add GEPA-generated instructions if available
    if hasattr(check_predictor, 'extended_signature') and hasattr(check_predictor.extended_signature, 'instructions'):
        prompt_parts.append(f"\n=== GEPA-Optimized Instructions ===")
        prompt_parts.append(check_predictor.extended_signature.instructions)
    elif hasattr(check_predictor, 'signature') and hasattr(check_predictor.signature, '__doc__'):
        prompt_parts.append(f"\n=== Instructions ===")
        prompt_parts.append(check_predictor.signature.__doc__ or "No instructions")

    # Add demonstrations if available
    if hasattr(predictor, 'demos') and predictor.demos:
        prompt_parts.append(f"\n=== Few-Shot Demonstrations ({len(predictor.demos)} examples) ===")
        for i, demo in enumerate(predictor.demos[:3], 1):
            prompt_parts.append(f"\nExample {i}:")
            for key, value in demo.items():
                if not key.startswith('_'):
                    val_str = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                    prompt_parts.append(f"  {key}: {val_str}")
    else:
        prompt_parts.append(f"\n=== Few-Shot Demonstrations ===")
        prompt_parts.append("No demonstrations (instruction-based optimization)")

    # Combine into template
    template = "\n".join(prompt_parts)

    # Register with MLflow
    default_tags = {"framework": "dspy", "module": module.__class__.__name__}
    if tags:
        default_tags.update(tags)

    try:
        prompt = mlflow.genai.register_prompt(
            name=name,
            template=template,
            commit_message=commit_message,
            tags=default_tags
        )
        print(f"  ✓ Registered prompt '{name}' (version {prompt.version})")
        return prompt
    except Exception as e:
        print(f"  Note: Could not register prompt: {e}")
        return None

# ============================================================================
# MAIN OPTIMIZATION FUNCTION
# ============================================================================

def run_gepa_optimization():
    """Run GEPA optimization with dual-model architecture"""

    # 1. Setup models
    print("\n[1] Configuring dual-model architecture...")
    student_lm = setup_student_model()
    reflection_lm = setup_reflection_model()

    # Set student as default
    dspy.configure(lm=student_lm)

    print(f"  ✓ Student model: {os.getenv('AZURE_STUDENT_DEPLOYMENT')}")
    print(f"  ✓ Reflection model: {os.getenv('AZURE_REFLECTION_DEPLOYMENT')}")

    # 2. Load data
    print("\n[2] Loading training data...")
    trainset, valset = load_dataset()

    # 3. Create baseline module
    print("\n[3] Creating baseline module...")
    baseline_module = ProductDescriptionGenerator()

    # Start MLflow run
    with mlflow.start_run(run_name="gepa-product-description-optimization"):
        # Log configuration
        mlflow.log_param("student_model", os.getenv('AZURE_STUDENT_DEPLOYMENT'))
        mlflow.log_param("reflection_model", os.getenv('AZURE_REFLECTION_DEPLOYMENT'))
        mlflow.log_param("train_size", len(trainset))
        mlflow.log_param("val_size", len(valset))

        # Register baseline prompt
        print("\n[4] Registering baseline prompt...")
        baseline_prompt = register_dspy_prompt(
            baseline_module,
            name="product-description-prompt",
            commit_message="v1: Baseline (zero-shot with gpt-4o-mini)",
            tags={"optimizer": "none", "student": "gpt-4o-mini", "stage": "baseline"}
        )

        # 5. Configure GEPA
        print("\n[5] Configuring GEPA optimizer...")

        gepa = dspy.GEPA(
            metric=quality_metric,
            auto="light",  # Budget: light, medium, or high
            reflection_lm=reflection_lm,
            reflection_minibatch_size=3,
            track_stats=True
        )

        print(f"  ✓ GEPA configured with medium budget")

        # 6. Run GEPA optimization
        print("\n[6] Running GEPA optimization...")
        print("  This will take 10-15 minutes...")
        print("  → GPT-4o-mini generates descriptions")
        print("  → GPT-4.1 analyzes failures and provides feedback")
        print("  → Prompts evolve based on quality patterns\n")

        try:
            optimized_module = gepa.compile(
                baseline_module,
                trainset=trainset,
                valset=valset
            )

            print("\n✓ GEPA optimization complete!")

            # Register optimized prompt
            print("\n[7] Registering optimized prompt...")
            optimized_prompt = register_dspy_prompt(
                optimized_module,
                name="product-description-prompt",
                commit_message="v2: GEPA-optimized (gpt-4o-mini + gpt-4.1 reflection)",
                tags={"optimizer": "GEPA", "student": "gpt-4o-mini", "reflection": "gpt-4.1", "stage": "optimized"}
            )

            # 8. Evaluate on validation set
            print("\n[8] Evaluating on validation set...")

            baseline_scores = []
            optimized_scores = []

            for i, example in enumerate(valset, 1):
                print(f"\n  Example {i}:")
                print(f"    Features: {example.features[:60]}...")

                # Baseline
                baseline_pred = baseline_module(features=example.features)
                baseline_score = quality_metric(example, baseline_pred)
                baseline_scores.append(float(baseline_score))
                print(f"    Baseline score: {baseline_score:.2f}")

                # Optimized
                optimized_pred = optimized_module(features=example.features)
                optimized_score = quality_metric(example, optimized_pred)
                optimized_scores.append(float(optimized_score))
                print(f"    Optimized score: {optimized_score:.2f}")

            # Calculate averages
            avg_baseline = sum(baseline_scores) / len(baseline_scores)
            avg_optimized = sum(optimized_scores) / len(optimized_scores)
            improvement = avg_optimized - avg_baseline

            print(f"\n{'='*80}")
            print("RESULTS:")
            print(f"{'='*80}")
            print(f"  Baseline average:  {avg_baseline:.3f}")
            print(f"  Optimized average: {avg_optimized:.3f}")
            print(f"  Improvement:       {improvement:+.3f} ({improvement/avg_baseline*100:+.1f}%)")
            print(f"{'='*80}")

            # Log metrics
            mlflow.log_metric("baseline_avg_score", avg_baseline)
            mlflow.log_metric("optimized_avg_score", avg_optimized)
            mlflow.log_metric("improvement", improvement)
            mlflow.log_metric("improvement_pct", improvement/avg_baseline*100)

            # 9. Save model with prompt lineage
            print("\n[9] Saving optimized model with prompt lineage...")

            prompt_refs = []
            if baseline_prompt:
                prompt_ref = f"prompts:/{baseline_prompt.name}/{baseline_prompt.version}"
                prompt_refs.append(prompt_ref)
                print(f"  → Linking baseline prompt: {prompt_ref}")

            if optimized_prompt:
                prompt_ref = f"prompts:/{optimized_prompt.name}/{optimized_prompt.version}"
                prompt_refs.append(prompt_ref)
                print(f"  → Linking optimized prompt: {prompt_ref}")

            model_info = mlflow.dspy.log_model(
                dspy_model=optimized_module,
                name="optimized-product-description-generator",
                input_example={"features": trainset[0].features},
                prompts=prompt_refs if prompt_refs else None
            )

            print(f"  ✓ Model saved: {model_info.model_uri}")
            print(f"  ✓ Prompts linked: {len(prompt_refs)} prompt(s)")

        except Exception as e:
            print(f"\n✗ GEPA optimization failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*80}")
    print("View results at: http://localhost:5001")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    run_gepa_optimization()