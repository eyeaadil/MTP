# Phase 4: Generative AI Scenario Construction (Conditional VAE)

## Overview
Phase 4 elevates the Digital Twin from a mere "predictor" to a "Generative Twin." Once the TimeMixer forecaster (Phase 3) predicts the baseline future trajectory of the network, a **Conditional Variational Autoencoder (CVAE)** generates a whole distribution of plausible "what-if" futures around that baseline (e.g., flash crowds, demand drops, queue build-ups), which are then clustered into a small set of representative scenarios with probabilities, confidence intervals, and recommended actions.

## What is Implemented
1. **Conditional VAE (`scenario_generation/vae_generator.py`):** A PyTorch encoder/decoder pair trained on historical Digital Twin windows. Given the network state at time $t$ (the condition), the encoder compresses the *true next 12 steps* of the core features (task demand, queue length, delay, CPU, bandwidth) into a latent Gaussian $\mathcal{N}(\mu, \sigma^2)$; the decoder reconstructs them. Training minimizes Reconstruction Loss + $\beta \cdot$ KL-Divergence with KL warm-up to prevent posterior collapse.
2. **Latent-Space Sampling:** At inference, sampling $z \sim \mathcal{N}(0, I)$ conditioned on the current state decodes into hundreds of correlated, physically realistic 12-step future trajectories. Because the CVAE learned the *joint* distribution, generated demand surges automatically co-occur with rising queues and delays — no hand-tuned noise or covariance needed.
3. **Forecast Re-Centering:** The trajectory ensemble is re-centered on the Phase 3 TimeMixer point forecast: the forecaster supplies the expected path, the CVAE supplies realistic state-dependent variability around it.
4. **Scenario Clustering (`scenario_builder.py`):** Gaussian Mixture Model clustering (with BIC-based adaptive selection of K) reduces the sample cloud to 3–6 representative scenarios, each with an occurrence probability, 95% prediction intervals, an AI-classified congestion level (RandomForest trained on historical queue quantiles), XAI explanations, and Digital-Twin action recommendations.

## How it Works
1. Phase 3 predicts the baseline 12-step future (e.g., demand ≈ 25 tasks/slot).
2. The CVAE — trained on ~13,500 historical windows — is conditioned on the latest network state and sampled 300 times.
3. The samples are re-centered on the TimeMixer baseline and clustered into scenarios such as *Low Demand (11%)*, *Normal (78%)*, *High Demand (11%)*.
4. The scenario set is written back into the Twin (`future_scenarios.json`) so the decision phases (5–9) can plan against volatility *before* it happens.

## Expected Output in Graphs
The dashboard intentionally contains only the three required figures:
*   **`vae_training_loss.png` — Generative Loss Curve:** Reconstruction Loss and KL-Divergence dropping smoothly over training, proving the Generative AI is learning to construct physically realistic scenarios.
*   **`scenario_forecasts.png` — Scenario Fan Chart:** Recent Twin history followed by the per-scenario 12-step trajectories with shaded 95% prediction intervals for demand, queue, delay, and CPU.
*   **`scenario_risk_profile.png` — Risk Profile:** Scenario occurrence probabilities colored by the AI-classified congestion level.
