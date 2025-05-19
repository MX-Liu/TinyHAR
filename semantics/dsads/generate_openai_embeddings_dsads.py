# generate_openai_embeddings_dsads.py
import openai
import os
import torch
import json
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# --- Configuration for DSADS ---
DSADS_ACTIVITY_LABELS = [ # MUST MATCH THE LABELS USED IN descriptions JSON
    "Sitting", "Standing", "Lying on Back", "Lying on Right Side",
    "Ascending Stairs", "Descending Stairs", "Standing in an Elevator Still",
    "Moving in an Elevator Up/Down", "Walking in a Parking Lot",
    "Walking on a Treadmill (flat)", "Walking on a Treadmill (15 deg incline)",
    "Running on a Treadmill (8 km/h)", "Exercising on a Stepper",
    "Exercising on a Cross Trainer", "Cycling on an Exercise Bike (horizontal)",
    "Cycling on an Exercise Bike (vertical)", "Rowing", "Jumping", "Playing Basketball"
]
NUM_DSADS_CLASSES = len(DSADS_ACTIVITY_LABELS)

DESCRIPTIONS_FILE = "dsads_detailed_activity_descriptions.json"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OUTPUT_FILE = "dsads_openai_semantic_anchors_detailed_samples.pt"
TSNE_PLOT_CANONICAL_FILE = "dsads_openai_semantic_anchors_canonical_tsne.png"
TSNE_PLOT_ALL_SAMPLES_FILE = "dsads_openai_semantic_anchors_allsamples_tsne.png"

NUM_SAMPLES_PER_ACTIVITY = 100
NOISE_STD_DEV = 0.01

# --- (Copy load_detailed_descriptions, get_openai_embeddings, generate_noisy_samples, plot_tsne functions AS IS) ---
# These functions are generic.
def load_detailed_descriptions(filepath, expected_labels):
    # (Same exact function)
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
    # (Same exact function)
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
    # (Same exact function)
    num_classes, embedding_dim = canonical_embeddings_tensor.shape
    all_samples = torch.zeros((num_classes, num_samples, embedding_dim), dtype=torch.float32)
    for i in range(num_classes):
        all_samples[i, 0, :] = canonical_embeddings_tensor[i, :]
        for j in range(1, num_samples):
            noise = torch.randn_like(canonical_embeddings_tensor[i, :]) * std_dev
            all_samples[i, j, :] = canonical_embeddings_tensor[i, :] + noise
    return all_samples

def plot_tsne(embeddings_np, labels_for_points, palette_labels, filename, title_suffix=""):
    # (Same exact function, ensure NUM_CLASSES here refers to NUM_DSADS_CLASSES for plot details)
    plt.figure(figsize=(16, 14)) # Larger plot for more classes
    
    unique_palette_labels = sorted(list(set(palette_labels)))
    num_unique_classes_for_plot = len(unique_palette_labels)
    # Use a colormap that supports more distinct colors, like 'tab20' or 'gist_ncar' if needed
    colors = plt.cm.get_cmap('tab20' if num_unique_classes_for_plot > 10 else 'tab10', num_unique_classes_for_plot)
    if num_unique_classes_for_plot > 20: # Fallback for very many classes
         colors = plt.cm.get_cmap('gist_ncar', num_unique_classes_for_plot)

    label_to_color_idx = {label: i for i, label in enumerate(unique_palette_labels)}

    for i in range(embeddings_np.shape[0]):
        point_color_label = palette_labels[i]
        color_idx = label_to_color_idx[point_color_label]
        
        plt.scatter(embeddings_np[i, 0], embeddings_np[i, 1], 
                    color=colors(color_idx / num_unique_classes_for_plot), 
                    s=30 if len(labels_for_points) > num_unique_classes_for_plot else 80, # Smaller for many points
                    alpha=0.6 if len(labels_for_points) > num_unique_classes_for_plot else 1.0)
        
        # Only add text labels if it's for canonical embeddings (fewer points)
        if len(labels_for_points) == num_unique_classes_for_plot:
            plt.text(embeddings_np[i, 0] + 0.02, embeddings_np[i, 1] + 0.02, labels_for_points[i], fontsize=7) # Smaller font

    plt.title(f't-SNE of DSADS Semantic Anchors ({OPENAI_EMBEDDING_MODEL}) - {title_suffix}')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    if len(labels_for_points) > num_unique_classes_for_plot: # Legend for all_samples plot
        handles = [plt.Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=colors(label_to_color_idx[label] / num_unique_classes_for_plot), 
                              markersize=8, label=label) for label in unique_palette_labels]
        plt.legend(handles=handles, title="Activities", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize='small')
        plt.tight_layout(rect=[0, 0, 0.88, 1]) # Adjust for legend
    else:
        plt.tight_layout()
        
    plt.savefig(filename)
    plt.close()
    print(f"t-SNE plot saved to {filename}")


if __name__ == "__main__":
    print(f"DSADS: Loading detailed activity descriptions from {DESCRIPTIONS_FILE}...")
    detailed_texts_for_embedding = load_detailed_descriptions(DESCRIPTIONS_FILE, DSADS_ACTIVITY_LABELS)

    if detailed_texts_for_embedding:
        print(f"DSADS: Successfully loaded {len(detailed_texts_for_embedding)} descriptions.")

        print(f"DSADS: Generating {NUM_DSADS_CLASSES} canonical semantic anchors using OpenAI model: {OPENAI_EMBEDDING_MODEL}")
        canonical_semantic_anchors = get_openai_embeddings(detailed_texts_for_embedding, OPENAI_EMBEDDING_MODEL)
        
        if canonical_semantic_anchors is not None:
            print(f"DSADS: Shape of canonical anchors: {canonical_semantic_anchors.shape}")

            print(f"DSADS: Generating {NUM_SAMPLES_PER_ACTIVITY} samples per activity with noise (std_dev={NOISE_STD_DEV})...")
            all_semantic_samples = generate_noisy_samples(canonical_semantic_anchors, NUM_SAMPLES_PER_ACTIVITY, NOISE_STD_DEV)
            
            torch.save(all_semantic_samples, OUTPUT_FILE)
            print(f"DSADS: All {NUM_SAMPLES_PER_ACTIVITY} semantic samples per activity saved to {OUTPUT_FILE}")
            print(f"DSADS: Shape of saved samples tensor: {all_semantic_samples.shape}")

            # --- Plot t-SNE of the CANONICAL embeddings ---
            print("\nDSADS: Plotting t-SNE for CANONICAL embeddings...")
            canonical_embeddings_np = canonical_semantic_anchors.cpu().numpy()
            perplexity_canonical = min(5.0, float(canonical_embeddings_np.shape[0] - 1)) # Adjust for 19 points
            if canonical_embeddings_np.shape[0] <= perplexity_canonical: perplexity_canonical = max(1.0, float(canonical_embeddings_np.shape[0]-2))
            
            if perplexity_canonical > 0 and canonical_embeddings_np.shape[0] > 1 :
                if canonical_embeddings_np.shape[0] <= perplexity_canonical:
                    perplexity_canonical = float(canonical_embeddings_np.shape[0] -1) if canonical_embeddings_np.shape[0] > 1 else 1.0

                if canonical_embeddings_np.shape[0] > 1 and perplexity_canonical > 0:
                    tsne_canonical = TSNE(n_components=2, random_state=42, perplexity=perplexity_canonical,
                                        n_iter=1000, init='pca', learning_rate='auto') # n_jobs=-1 for parallel processing if slow
                    canonical_embeddings_2d = tsne_canonical.fit_transform(canonical_embeddings_np)
                    plot_tsne(canonical_embeddings_2d, DSADS_ACTIVITY_LABELS, DSADS_ACTIVITY_LABELS,
                              TSNE_PLOT_CANONICAL_FILE, title_suffix="Canonical")
                else:
                    print("DSADS: Skipping t-SNE for canonical: not enough samples or valid perplexity.")

            else:
                print("DSADS: Skipping t-SNE for canonical: not enough samples.")


            # --- Plot t-SNE of ALL samples ---
            print("\nDSADS: Plotting t-SNE for ALL generated samples (this might take a moment)...")
            all_samples_flat_np = all_semantic_samples.reshape(-1, all_semantic_samples.shape[-1]).cpu().numpy()
            all_samples_labels_for_coloring = []
            for i in range(NUM_DSADS_CLASSES):
                all_samples_labels_for_coloring.extend([DSADS_ACTIVITY_LABELS[i]] * NUM_SAMPLES_PER_ACTIVITY)
            
            perplexity_all = min(30.0, float(all_samples_flat_np.shape[0] - 1)) # Standard perplexity

            if all_samples_flat_np.shape[0] > perplexity_all and perplexity_all > 0:
                tsne_all = TSNE(n_components=2, random_state=42, perplexity=perplexity_all,
                                n_iter=1000, init='pca', learning_rate='auto') # n_jobs=-1
                all_samples_embeddings_2d = tsne_all.fit_transform(all_samples_flat_np)
                plot_tsne(all_samples_embeddings_2d, 
                          all_samples_labels_for_coloring, 
                          all_samples_labels_for_coloring, 
                          TSNE_PLOT_ALL_SAMPLES_FILE, title_suffix="All Samples (with Noise)")
            else:
                print("DSADS: Skipping t-SNE for all samples: not enough samples or perplexity issue.")
        else:
            print("DSADS: Failed to generate canonical semantic anchors.")
    else:
        print("DSADS: Could not proceed due to issues loading descriptions.")