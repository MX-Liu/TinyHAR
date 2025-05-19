# generate_openai_embeddings_detailed_samples.py
import openai
import os
import torch
import json
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# --- Configuration ---
PAMAP2_ACTIVITY_LABELS = [ # MUST MATCH THE LABELS USED IN descriptions JSON and main HAR script
    "lying", "sitting", "standing", "walking", "running", "cycling",
    "Nordic walking", "ascending stairs", "descending stairs",
    "vacuum cleaning", "ironing", "rope jumping"
]
NUM_CLASSES = len(PAMAP2_ACTIVITY_LABELS)

DESCRIPTIONS_FILE = "pamap2_detailed_activity_descriptions.json"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OUTPUT_FILE = "pamap2_openai_semantic_anchors_detailed_samples.pt" # Note the new name
TSNE_PLOT_CANONICAL_FILE = "pamap2_openai_semantic_anchors_canonical_tsne.png"
TSNE_PLOT_ALL_SAMPLES_FILE = "pamap2_openai_semantic_anchors_allsamples_tsne.png" # Optional plot for all samples

NUM_SAMPLES_PER_ACTIVITY = 100
NOISE_STD_DEV = 0.01 # Standard deviation for the Gaussian noise. Tune this value.

def load_detailed_descriptions(filepath, expected_labels):
    try:
        with open(filepath, "r") as f:
            descriptions_map = json.load(f)
        ordered_descriptions = []
        for label in expected_labels:
            if label not in descriptions_map:
                raise ValueError(f"Label '{label}' not found in descriptions file '{filepath}'.")
            ordered_descriptions.append(descriptions_map[label])
        return ordered_descriptions
    except FileNotFoundError:
        print(f"Error: Descriptions file not found at {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {filepath}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while loading descriptions: {e}")
        return None

def get_openai_embeddings(texts_to_embed, model_name):
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set.")
    client = openai.OpenAI(api_key=api_key)
    try:
        response = client.embeddings.create(input=texts_to_embed, model=model_name)
        embeddings = [item.embedding for item in response.data]
        return torch.tensor(embeddings, dtype=torch.float32)
    except openai.APIError as e:
        print(f"OpenAI API Error: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

def generate_noisy_samples(canonical_embeddings_tensor, num_samples, std_dev):
    """
    Generates noisy samples around canonical embeddings.
    canonical_embeddings_tensor: shape (num_classes, embedding_dim)
    Returns: tensor of shape (num_classes, num_samples, embedding_dim)
    """
    num_classes, embedding_dim = canonical_embeddings_tensor.shape
    all_samples = torch.zeros((num_classes, num_samples, embedding_dim), dtype=torch.float32)

    for i in range(num_classes):
        all_samples[i, 0, :] = canonical_embeddings_tensor[i, :] # First sample is canonical
        for j in range(1, num_samples):
            noise = torch.randn_like(canonical_embeddings_tensor[i, :]) * std_dev
            all_samples[i, j, :] = canonical_embeddings_tensor[i, :] + noise
    return all_samples

def plot_tsne(embeddings_np, labels_for_points, palette_labels, filename, title_suffix=""):
    """
    General t-SNE plotting function.
    embeddings_np: The 2D t-SNE projected embeddings.
    labels_for_points: Text labels for each point (can be individual sample indices or class names).
    palette_labels: Class labels used for coloring points (e.g., PAMAP2_ACTIVITY_LABELS repeated if plotting all samples).
    filename: Output filename.
    """
    plt.figure(figsize=(14, 12)) # Adjusted size
    
    # Determine unique classes for consistent coloring
    unique_palette_labels = sorted(list(set(palette_labels)))
    num_unique_classes = len(unique_palette_labels)
    colors = plt.cm.get_cmap('tab20' if num_unique_classes > 10 else 'tab10', num_unique_classes)
    
    label_to_color_idx = {label: i for i, label in enumerate(unique_palette_labels)}

    for i in range(embeddings_np.shape[0]):
        point_color_label = palette_labels[i]
        color_idx = label_to_color_idx[point_color_label]
        
        plt.scatter(embeddings_np[i, 0], embeddings_np[i, 1], 
                    color=colors(color_idx / num_unique_classes), 
                    s=50 if len(labels_for_points) > NUM_CLASSES else 100, # smaller if many points
                    alpha=0.7 if len(labels_for_points) > NUM_CLASSES else 1.0)
        
        # Only add text labels if it's for canonical embeddings (fewer points)
        if len(labels_for_points) == NUM_CLASSES:
            plt.text(embeddings_np[i, 0] + 0.03, embeddings_np[i, 1] + 0.03, labels_for_points[i], fontsize=9)

    plt.title(f't-SNE of Semantic Anchors ({OPENAI_EMBEDDING_MODEL}) - {title_suffix}')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Create a legend if plotting all samples (many points)
    if len(labels_for_points) > NUM_CLASSES:
        handles = [plt.Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=colors(label_to_color_idx[label] / num_unique_classes), 
                              markersize=10, label=label) for label in unique_palette_labels]
        plt.legend(handles=handles, title="Activities", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout(rect=[0, 0, 0.85, 1]) # Adjust for legend
    else:
        plt.tight_layout()
        
    plt.savefig(filename)
    plt.close()
    print(f"t-SNE plot saved to {filename}")

if __name__ == "__main__":
    print(f"Loading detailed activity descriptions from {DESCRIPTIONS_FILE}...")
    detailed_texts_for_embedding = load_detailed_descriptions(DESCRIPTIONS_FILE, PAMAP2_ACTIVITY_LABELS)

    if detailed_texts_for_embedding:
        print(f"Successfully loaded {len(detailed_texts_for_embedding)} descriptions.")

        print(f"Generating {NUM_CLASSES} canonical semantic anchors using OpenAI model: {OPENAI_EMBEDDING_MODEL}")
        canonical_semantic_anchors = get_openai_embeddings(detailed_texts_for_embedding, OPENAI_EMBEDDING_MODEL)
        
        if canonical_semantic_anchors is not None:
            print(f"Shape of canonical anchors: {canonical_semantic_anchors.shape}")

            print(f"Generating {NUM_SAMPLES_PER_ACTIVITY} samples per activity (total {NUM_CLASSES * NUM_SAMPLES_PER_ACTIVITY}) with noise (std_dev={NOISE_STD_DEV})...")
            all_semantic_samples = generate_noisy_samples(canonical_semantic_anchors, NUM_SAMPLES_PER_ACTIVITY, NOISE_STD_DEV)
            
            torch.save(all_semantic_samples, OUTPUT_FILE)
            print(f"All {NUM_SAMPLES_PER_ACTIVITY} semantic samples per activity saved to {OUTPUT_FILE}")
            print(f"Shape of saved samples tensor: {all_semantic_samples.shape}") # (NUM_CLASSES, 100, embedding_dim)

            # --- Plot t-SNE of the 12 CANONICAL embeddings ---
            print("\nPlotting t-SNE for CANONICAL embeddings...")
            canonical_embeddings_np = canonical_semantic_anchors.cpu().numpy()
            perplexity_canonical = min(5.0, float(canonical_embeddings_np.shape[0] - 1))
            if canonical_embeddings_np.shape[0] <= perplexity_canonical: perplexity_canonical = max(1.0, float(canonical_embeddings_np.shape[0]-2))

            if perplexity_canonical > 0:
                tsne_canonical = TSNE(n_components=2, random_state=42, perplexity=perplexity_canonical,
                                    n_iter=1000, init='pca', learning_rate='auto')
                canonical_embeddings_2d = tsne_canonical.fit_transform(canonical_embeddings_np)
                plot_tsne(canonical_embeddings_2d, PAMAP2_ACTIVITY_LABELS, PAMAP2_ACTIVITY_LABELS,
                          TSNE_PLOT_CANONICAL_FILE, title_suffix="Canonical")
            else:
                print("Skipping t-SNE for canonical: not enough samples.")

            # --- Optional: Plot t-SNE of ALL 1200 samples ---
            print("\nPlotting t-SNE for ALL generated samples (this might take a moment)...")
            # Reshape for t-SNE: (num_classes * num_samples, embedding_dim)
            all_samples_flat_np = all_semantic_samples.reshape(-1, all_semantic_samples.shape[-1]).cpu().numpy()
            
            # Create corresponding labels for each of the 1200 points for coloring
            all_samples_labels_for_coloring = []
            for i in range(NUM_CLASSES):
                all_samples_labels_for_coloring.extend([PAMAP2_ACTIVITY_LABELS[i]] * NUM_SAMPLES_PER_ACTIVITY)

            # For text labels on points, it's too many, so pass empty or just indices if needed
            # For simplicity, we won't add text labels to individual points for the all-samples plot.
            # `plot_tsne` will handle this based on length of `labels_for_points`.

            perplexity_all = min(30.0, float(all_samples_flat_np.shape[0] - 1)) # Standard perplexity for more points

            if all_samples_flat_np.shape[0] > perplexity_all and perplexity_all > 0:
                tsne_all = TSNE(n_components=2, random_state=42, perplexity=perplexity_all,
                                n_iter=1000, init='pca', learning_rate='auto') # Can try `method='exact'` if n_samples < 4000
                all_samples_embeddings_2d = tsne_all.fit_transform(all_samples_flat_np)
                # Pass a list of dummy labels for text annotations, or let plot_tsne handle it.
                # Here, we pass palette_labels for coloring and rely on the legend.
                plot_tsne(all_samples_embeddings_2d, 
                          all_samples_labels_for_coloring, # This is used for text labels if logic was different
                          all_samples_labels_for_coloring, # This is used for coloring
                          TSNE_PLOT_ALL_SAMPLES_FILE, title_suffix="All Samples (with Noise)")
            else:
                print("Skipping t-SNE for all samples: not enough samples or perplexity issue.")

        else:
            print("Failed to generate canonical semantic anchors.")
    else:
        print("Could not proceed due to issues loading descriptions.")