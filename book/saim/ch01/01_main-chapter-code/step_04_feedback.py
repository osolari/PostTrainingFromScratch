"""Build three data views without updating the policy."""
from step_01_replies import REPLIES
from step_02_verify import evaluate
from step_03_success import success


def feedback(replies):
    accepted = [k for k, text in replies.items() if success(text)]
    rejected = [k for k in replies if k not in accepted]
    pairs = [(a, b) for a in accepted for b in rejected]
    rewards = {k: v.reward for k, v in evaluate(replies).items()}
    return accepted, pairs, rewards


if __name__ == "__main__":
    targets, pairs, rewards = feedback(REPLIES)
    print("Targets", *targets)
    print("Pairs  ", *(f"{a}>{b}" for a, b in pairs))
    print("Rewards", *(f"{k}={r:.2f}" for k, r in rewards.items()))
