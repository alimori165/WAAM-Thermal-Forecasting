import os

steps = [
    "dataset_builder.py",
    "cross_validate.py",
]

for step in steps:

    print("="*70)
    print(step)
    print("="*70)

    status = os.system(f"python {step}")

    if status != 0:
        print(f"\nPipeline stopped at {step}")
        break

print("\nFinished.")