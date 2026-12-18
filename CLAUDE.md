# Working on Mirra

- Read `docs/PLAN.md` first. It is the source of truth for vision, decisions and build order. If your work changes a decision, update it in the same PR.
- The owner, Pranav, is an electrical engineer with only basic Python. He guides and tests; Claude writes the code.
  - Write every PR description in plain English: what it does, how to try it, what's next. Explain any new tool or library in one line.
  - Prefer setups that run in the cloud or from a phone video. He doesn't have a strong local machine.
- Keep components modular (wardrobe recognition, body measurement, garment rendering, UI) so each one stands alone.
- Use open pretrained models where possible. Note the license of any model or dataset you add.
