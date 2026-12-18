# Descriptive cluster labels for the original selected binaries

These names interpret the saved **validation profiles** and only apply to the saved label IDs. They are summaries, not guarantees for every booking. K-Means numeric profiles are medians; GMM and Ward numeric profiles are means. Use the accompanying CSV counts and categorical distributions in the GUI.

| Model | Cluster ID | Suggested display label | Profile cue |
| --- | ---: | --- | --- |
| MiniBatch K-Means K=7 | 0 | Short-stay couple | Median lead time 58 days, two adults, two weeknights |
| MiniBatch K-Means K=7 | 1 | Longer-stay couple | Median two weekend nights and five weeknights |
| MiniBatch K-Means K=7 | 2 | Single guest, short lead | Median one adult, lead time 30 days |
| MiniBatch K-Means K=7 | 3 | Booking with a baby | Median one baby; small group (45 of 11,284 validation rows) |
| MiniBatch K-Means K=7 | 4 | Family with a child | Median one child and two adults |
| MiniBatch K-Means K=7 | 5 | Weekend couple | Median two weekend nights, two adults |
| MiniBatch K-Means K=7 | 6 | Early-booked couple | Median lead time 281 days, two adults |
| GMM spherical K=4 | 0 | Couple booking | Mean lead time 75 days, about two adults, no children |
| GMM spherical K=4 | 1 | Family stay | Mean 0.92 children and 3.46 weeknights |
| GMM spherical K=4 | 2 | Very early booking | Mean lead time 307 days, about two adults |
| GMM spherical K=4 | 3 | Single guest, short stay | Mean one adult, lead time 57 days |
| Ward K=3, saved sample only | 0 | Couple booking | Mean 2.06 adults, lead time 126 days |
| Ward K=3, saved sample only | 1 | Family stay | Mean 1.40 children |
| Ward K=3, saved sample only | 2 | Single guest, shorter stay | Mean one adult, lead time 59 days |

Ward is a historical sample visualization; never use these Ward names as if an unseen booking were assigned to Ward natively.
