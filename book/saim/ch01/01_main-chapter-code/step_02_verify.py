"""Inspect the original PTFS v1 scores before changing any rule."""
from ptfs.tasks import verify_completion
from step_01_replies import REPLIES, TASK


def evaluate(replies):
    return {k: verify_completion(TASK, v) for k, v in replies.items()}


if __name__ == "__main__":
    print("id   schema  exact  clean  reward")
    for name, v in evaluate(REPLIES).items():
        print(f"{name}    {v.schema_valid:6d}  {v.exact_correct:5d}"
              f"  {v.no_extra_text:5d}  {v.reward:6.2f}")
