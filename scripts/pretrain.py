from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Aibys2 pretraining entrypoint skeleton.")
    parser.add_argument("--config", default="configs/mini.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    print(f"pretrain skeleton ready: config={args.config} data={args.data} steps={args.steps}")
    print("Implement dataset scale-up and checkpointing before launching real training.")


if __name__ == "__main__":
    main()
