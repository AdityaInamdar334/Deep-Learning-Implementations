# Figure placement guide

Upload cover.png as the main cover. Insert the remaining images at matching markers in article.md. Remove each marker after insertion.

- `cover.png`: Illustration: the exact posterior and the optimal independent approximation share the same mean, but not the same uncertainty.
- `inference.png`: Figure 1. A generative model explains observations through latent causes; inference reverses the relationship.
- `scaling.png`: Figure 2. The exponential growth of a binary latent space.
- `collider.png`: Figure 3. Conditioning on a common consequence can create posterior dependence between independent causes.
- `elbo.png`: Figure 4. At fixed model parameters, the gap between the ELBO and log evidence is the reverse KL divergence.
- `kl.png`: Figure 5. Illustrative mass-covering and mode-seeking Gaussian approximations to a bimodal target.
- `em_cycle.png`: Figure 6. EM alternates posterior inference and parameter estimation.
- `em.png`: Figure 7. Original measured EM likelihood trajectory.
- `sparse.png`: Figure 8. A sparse code selects a subset of reusable dictionary atoms.
- `threshold.png`: Figure 9. Soft thresholding removes small coefficients exactly.
- `ista.png`: Figure 10. Measured optimization trajectory, not a guarantee of support recovery.
- `meanfield.png`: Figure 11. Mean field removes posterior dependencies; structured inference can preserve some of them.
- `explaining_away.png`: Figure 12. Original exact and approximate joint probabilities for two competing causes.
- `gaussian.png`: Figure 13. Original analytical posterior contour comparison at correlation 0.99.
- `variance.png`: Figure 14. The optimal mean-field variance as a function of correlation.
- `amortized.png`: Figure 15. Per-observation optimization versus shared neural inference.
- `amortization.png`: Figure 16. Original comparison of a restricted inference mapping and the exact posterior.
- `lista.png`: Figure 17. Algorithm unrolling replaces fixed optimization steps with trainable refinement stages.
- `vae.png`: Figure 18. The encoder predicts a distribution, reparameterization samples a latent, and the decoder defines an observation likelihood.
- `flow.png`: Figure 19. An invertible transformation changes both samples and their density.
- `sbi.png`: Figure 20. Neural posterior estimation trains on known parameters and simulated observations, then applies the learned estimator to new observations.
