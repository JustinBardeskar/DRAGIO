"""DRAGIO Dragonfly Biomimetic ML Package (`ml_dragonfly/`).

Implements the full dragonfly-inspired 1-minute prediction & adaptive learning loop:
- Paginated Exness M1 Bid/Ask historical data collector
- Online Kalman state-space estimator + 16-feature TSDN vector + dynamic regime adaptation
- Real Bid/Ask Triple-Barrier labeling with Fast-Abort time horizon
- Custom PyTorch `DragonflyNet` (Compound-Eye Motion Encoder, Predictive-Coding GRU,
  CSTMD1 Sparse Attention Gate, 16-neuron TSDN Bottleneck, Calibrated LightGBM Meta-Head)
- 2-Speed Closed-Loop Learning: SQLite Experience Memory + Counterfactual Tracker +
  Purged Walk-Forward Trainer with Shadow Promotion Gate
"""
