# generate_hapt_openai_embeddings_samples.py
import openai
import os
import torch
import json
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# --- Configuration for HAPT ---
HAPT_ACTIVITY_LABELS = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
    "STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE",
    "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"
]
NUM_CLASSES = len(HAPT_ACTIVITY_LABELS)

# Input file from hapt_descriptions_generator.py
DESCRIPTIONS_FILE = "hapt_detailed_activity_descriptions.json"

# OpenAI model and output files
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OUTPUT_FILE = "hapt_openai_semantic_anchors_samples.pt"
TSNE_PLOT_CANONICAL_FILE = "hapt_openai_semantic_anchors_canonical_tsne.png"
TSNE_PLOT_ALL_SAMPLES_FILE = "hapt_openai_semantic_anchors_allsamples_tsne.png"

# Parameters for generating samples
NUM_SAMPLES_PER_ACTIVITY = 100
NOISE_STD_DEV = 0.01 # Tune this value.

# --- (Keep load_detailed_descriptions, get_openai_embeddings, generate_noisy_samples, plot_tsne functions as they are in the MotionSense version) ---
def load_detailed_descriptions(filepath, expected_labels):
    """Loads detailed descriptions from a JSON file."""
    try:
        with open(filepath, "r") as f:
            descriptions_map = json.load(f)
        ordered_descriptions = []
        for label in expected_labels:
            if label not in descriptions_map:
                raise ValueError(f"Label '{label}' not found in descriptions file '{filepath}'. Ensure it matches HAPT_ACTIVITY_LABELS.")
            ordered_descriptions.append(descriptions_map[label])
        return ordered_descriptions
    except FileNotFoundError:
        print(f"Error: Descriptions file not found at {filepath}")
        print("Please run 'hapt_descriptions_generator.py' first.")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {filepath}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while loading descriptions: {e}")
        return None

def get_openai_embeddings(texts_to_embed, model_name):
    """Generates embeddings using OpenAI API."""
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
    """Generates noisy samples around canonical embeddings."""
    num_classes_local, embedding_dim = canonical_embeddings_tensor.shape # Renamed num_classes to avoid conflict
    all_samples = torch.zeros((num_classes_local, num_samples, embedding_dim), dtype=torch.float32)

    for i in range(num_classes_local):
        all_samples[i, 0, :] = canonical_embeddings_tensor[i, :] # First sample is canonical
        for j in range(1, num_samples):
            noise = torch.randn_like(canonical_embeddings_tensor[i, :]) * std_dev
            all_samples[i, j, :] = canonical_embeddings_tensor[i, :] + noise
    return all_samples

def plot_tsne(embeddings_np, labels_for_points, palette_labels, filename, title_suffix=""):
    """General t-SNE plotting function."""
    plt.figure(figsize=(14, 12)) # Larger figure for 12 classes
    
    unique_palette_labels = sorted(list(set(palette_labels)))
    num_unique_classes = len(unique_palette_labels)
    cmap_name = 'tab20' # Good for up to 20 distinct colors
    colors = plt.cm.get_cmap(cmap_name, num_unique_classes)
    
    label_to_color_idx = {label: i for i, label in enumerate(unique_palette_labels)}

    for i in range(embeddings_np.shape[0]):
        point_color_label = palette_labels[i]
        color_idx = label_to_color_idx[point_color_label]
        
        plt.scatter(embeddings_np[i, 0], embeddings_np[i, 1], 
                    color=colors(color_idx), # Direct index for tab20
                    s=100 if len(labels_for_points) == num_unique_classes else 50, # Point size
                    alpha=1.0 if len(labels_for_points) == num_unique_classes else 0.6) # Alpha for many points
        
        if len(labels_for_points) == num_unique_classes: # Only add text labels for canonical
            plt.text(embeddings_np[i, 0] + 0.03, embeddings_np[i, 1] + 0.03, labels_for_points[i], fontsize=8) # Smaller fontsize

    plt.title(f't-SNE of HAPT Semantic Anchors ({OPENAI_EMBEDDING_MODEL}) - {title_suffix}')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    if len(labels_for_points) > num_unique_classes: # Legend for all samples plot
        handles = [plt.Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=colors(label_to_color_idx[label]), 
                              markersize=8, label=label) for label in unique_palette_labels]
        plt.legend(handles=handles, title="Activities", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        plt.tight_layout(rect=[0, 0, 0.83, 1]) # Adjust for legend width
    else:
        plt.tight_layout()
        
    plt.savefig(filename)
    plt.close()
    print(f"t-SNE plot saved to {filename}")


if __name__ == "__main__":
    print(f"--- Generating Semantic Embeddings for HAPT Dataset ---")
    print(f"Loading detailed activity descriptions from: {DESCRIPTIONS_FILE}")
    detailed_texts_for_embedding = load_detailed_descriptions(DESCRIPTIONS_FILE, HAPT_ACTIVITY_LABELS)

    if detailed_texts_for_embedding:
        print(f"Successfully loaded {len(detailed_texts_for_embedding)} descriptions for HAPT activities.")

        print(f"Generating {NUM_CLASSES} canonical semantic anchors using OpenAI model: {OPENAI_EMBEDDING_MODEL}")
        canonical_semantic_anchors = get_openai_embeddings(detailed_texts_for_embedding, OPENAI_EMBEDDING_MODEL)
        
        if canonical_semantic_anchors is not None:
            print(f"Shape of canonical HAPT anchors: {canonical_semantic_anchors.shape}")

            print(f"Generating {NUM_SAMPLES_PER_ACTIVITY} samples per activity (total {NUM_CLASSES * NUM_SAMPLES_PER_ACTIVITY}) with noise (std_dev={NOISE_STD_DEV})...")
            all_semantic_samples = generate_noisy_samples(canonical_semantic_anchors, NUM_SAMPLES_PER_ACTIVITY, NOISE_STD_DEV)
            
            torch.save(all_semantic_samples, OUTPUT_FILE)
            print(f"All {NUM_SAMPLES_PER_ACTIVITY} HAPT semantic samples per activity saved to: {OUTPUT_FILE}")
            print(f"Shape of saved samples tensor: {all_semantic_samples.shape}")

            # --- Plot t-SNE of the CANONICAL HAPT embeddings ---
            print("\nPlotting t-SNE for CANONICAL HAPT embeddings...")
            canonical_embeddings_np = canonical_semantic_anchors.cpu().numpy()
            perplexity_canonical = min(5.0, float(canonical_embeddings_np.shape[0] - 1)) 
            if canonical_embeddings_np.shape[0] <= perplexity_canonical: perplexity_canonical = max(1.0, float(canonical_embeddings_np.shape[0]-2))

            if perplexity_canonical > 0:
                tsne_canonical = TSNE(n_components=2, random_state=42, perplexity=perplexity_canonical,
                                    n_iter=1000, init='pca', learning_rate='auto')
                canonical_embeddings_2d = tsne_canonical.fit_transform(canonical_embeddings_np)
                plot_tsne(canonical_embeddings_2d, HAPT_ACTIVITY_LABELS, HAPT_ACTIVITY_LABELS,
                          TSNE_PLOT_CANONICAL_FILE, title_suffix="Canonical")
            else:
                print("Skipping t-SNE for canonical HAPT embeddings: not enough samples.")

            # --- Plot t-SNE of ALL HAPT samples ---
            print("\nPlotting t-SNE for ALL generated HAPT samples (this might take a moment)...")
            all_samples_flat_np = all_semantic_samples.reshape(-1, all_semantic_samples.shape[-1]).cpu().numpy()
            
            all_samples_labels_for_coloring = []
            for i in range(NUM_CLASSES):
                all_samples_labels_for_coloring.extend([HAPT_ACTIVITY_LABELS[i]] * NUM_SAMPLES_PER_ACTIVITY)

            perplexity_all = min(30.0, float(all_samples_flat_np.shape[0] - 1))

            if all_samples_flat_np.shape[0] > perplexity_all and perplexity_all > 0:
                tsne_all = TSNE(n_components=2, random_state=42, perplexity=perplexity_all,
                                n_iter=1000, init='pca', learning_rate='auto')
                all_samples_embeddings_2d = tsne_all.fit_transform(all_samples_flat_np)
                plot_tsne(all_samples_embeddings_2d, 
                          all_samples_labels_for_coloring, 
                          all_samples_labels_for_coloring, 
                          TSNE_PLOT_ALL_SAMPLES_FILE, title_suffix="All Samples (with Noise)")
            else:
                print("Skipping t-SNE for all HAPT samples: not enough samples or perplexity issue.")
        else:
            print("Failed to generate canonical HAPT semantic anchors.")
    else:
        print("Could not proceed with HAPT embedding generation due to issues loading descriptions.")