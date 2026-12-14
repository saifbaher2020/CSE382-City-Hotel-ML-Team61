## Additional training and validation checks

- MiniBatch K-Means: searched 54 configurations fitted on all 56,354 training
  bookings and scored on the full training split. The selected K=7 configuration
  remains a balance of Silhouette, Davies–Bouldin Index, and cluster sizes.
- GMM: searched 24 configurations fitted on all 56,354 training bookings and
  evaluated on all 11,284 validation bookings. Spherical K=2 has the highest
  validation Silhouette (0.4604), but places 92.4% of bookings in one cluster.
  Spherical K=4 is selected for four interpretable booking segments and its
  lower validation Davies–Bouldin Index (1.6722 versus 2.2464 for K=2).
- Agglomerative Ward: compared K=3 and K=4 on two separate 10,000-row training
  samples. This is a sampling robustness check, not a full-training fit.
  One sample produced a singleton cluster, so its high score should not be
  interpreted as a robust improvement. The selected Ward configuration is K=3.

These experiments use no test-set rows for parameter selection.