"""Keep annotations separate from the model's own scores."""
from step_01_model import PLAIN, TECH

PAIR = ("child", PLAIN, TECH)
DEMO = PAIR[:2]
REVERSE = ("student", TECH, PLAIN)


def five_words(text):
    return int(len(text.split()) == 5)


if __name__ == "__main__":
    audience, chosen, other = PAIR
    print("demo", *DEMO, sep=" | ")
    for a, first, second in (PAIR, REVERSE):
        print(f"{a:7}  {first.split()[0]} > {second.split()[0]}")
    print("length check", five_words(chosen), five_words(other))
