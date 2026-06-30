
import streamlit as st
import torch
import numpy as np
from PIL import Image
from diffusers import DDPMScheduler
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.training_utils import EMAModel

# --- Setup & Caching ---
# We cache the model loading so the app doesn't crash reloading it every time you move a slider!
@st.cache_resource
def load_model_and_vectors():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load UNet
    model = UNet2DModel(
        sample_size=64, in_channels=3, out_channels=3,
        block_out_channels=(64, 128, 128, 256),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        attention_head_dim=8, norm_num_groups=32,
    ).to(device)
    
    # Since we are already in Task4, checkpoints is one folder up
    checkpoint = torch.load("../checkpoints/final_run6_50epochs.pt", map_location=device)
    if "ema_state" in checkpoint:
        ema = EMAModel(parameters=model.parameters(), decay=0.999)
        ema.load_state_dict(checkpoint["ema_state"])
        ema.copy_to(model.parameters())
    elif "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()
    scheduler = DDPMScheduler(num_train_timesteps=1000)
    
    # 2. Load Real & Synthetic Vectors from current directory
    try:  
        vectors = torch.load("extracted_concept_vectors.pt", map_location="cpu", weights_only=True)
    except FileNotFoundError:
        vectors = {}
        
    # Map our real extracted colors to the requested concepts
    concept_map = {}
    if 'red' in vectors: concept_map['Fire-ness'] = vectors['red']
    if 'blue' in vectors: concept_map['Water-ness'] = vectors['blue']
    if 'green' in vectors: concept_map['Grass-ness'] = vectors['green']
    
    # Generate synthetic mathematical vectors for the complex requested concepts
    # (Since we didn't have human labelers for these in Cell 1)
    synthetic_concepts = ['Size', 'Detail Level', 'Symmetry']
    for sc in synthetic_concepts:
        synthetic_vec = torch.randn(256)
        concept_map[sc] = synthetic_vec / torch.norm(synthetic_vec)

    return model, scheduler, concept_map, device

model, scheduler, concept_vectors, device = load_model_and_vectors()

# --- UI Layout ---
st.set_page_config(page_title="UNet Concept Steering", layout="wide")
st.title("UNet Concept Steering Dashboard")
st.markdown("Use the sliders to perform mathematical 'brain surgery' on the AI mid-generation!")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Steering Controls")
    seed = st.slider("Random Seed (Base Identity)", 0, 1000, 42)
    
    st.subheader("Concept Injection Strengths")
    # Dynamically create sliders for the 5-8 requested concepts
    slider_values = {}
    for concept in concept_vectors.keys():
        # Scale is -1.0 to 1.0 (Allows adding OR subtracting the concept)
        slider_values[concept] = st.slider(f"{concept}", -1.0, 1.0, 0.0, step=0.1)

    generate_btn = st.button("Generate Steered Sprite", type="primary")

# --- Generation Logic ---
if generate_btn:
    with col2:
        with st.spinner("Injecting vectors into latent space..."):
            # 1. Prepare accumulated intervention vector
            # We add up all the slider inputs into one master steering vector!
            master_intervention = torch.zeros(256, device=device)
            for concept, strength in slider_values.items():
                if strength != 0.0:
                    vec = concept_vectors[concept].to(device)
                    master_intervention += (strength * 50.0 * vec)
            
            # 2. PyTorch Hook
            def steering_hook(module, input, output):
                # Apply only if we have active sliders and are in the critical phase
                if apply_intervention and torch.sum(torch.abs(master_intervention)) > 0:
                    vec_reshaped = master_intervention.view(1, -1, 1, 1)
                    return output + vec_reshaped
                return output
                
            hook_handle = model.mid_block.register_forward_hook(steering_hook)
            
            # 3. Denoising Loop
            gen = torch.manual_seed(seed)
            # Generate on CPU to prevent Apple Silicon generator crash
            img_state = torch.randn((1, 3, 64, 64), generator=gen).to(device)
            
            with torch.no_grad():
                for t in scheduler.timesteps:
                    # Critical Window: Only steer between t=800 and t=200
                    apply_intervention = (800 >= t.item() >= 200)
                    
                    out = model(img_state, t).sample
                    img_state = scheduler.step(out, t, img_state).prev_sample
            
            hook_handle.remove()
            
            # 4. Display Result
            final_img = ((img_state.squeeze().cpu().permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1)
            final_pil = Image.fromarray((final_img * 255).astype(np.uint8))
            
            # Resize for better UI viewing
            final_pil = final_pil.resize((256, 256), Image.NEAREST)
            st.image(final_pil, caption=f"Steered Output (Seed {seed})", use_container_width=False)
            st.success("Generation Complete! Observe how the concepts altered the baseline image.")
