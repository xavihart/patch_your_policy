# Contributing

- Open an issue before large changes. Keep pull requests focused.
- Run `pytest` before submitting; new logic should come with a unit test that runs without the simulator.
- Never commit data, checkpoints, videos, credentials, hostnames or machine-specific paths.
  Use environment variables or command-line arguments for anything site-specific.
- Wording: the patch is a *trained patch policy*. Agent-written programs (triggers and repairs) only
  generate training trajectories; they do not act at test time.
