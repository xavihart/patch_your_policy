"""End-to-end agent harness: an LLM agent controls the robot one low-level command at a time (no code, no skills, no object
poses). A file-based session connects the agent's `robot` CLI with the simulator-side `SessionBridge`. Successful episodes
(strict check) become training trajectories for a patch policy."""
