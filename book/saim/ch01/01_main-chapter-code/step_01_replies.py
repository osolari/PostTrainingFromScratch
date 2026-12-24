"""Four authored responses to the same sorting request."""
from ptfs.schemas import TaskRecord

TASK = TaskRecord(
    id="sort-312", split="example", family="transformation",
    template_id="sort_asc", difficulty=1,
    instruction="Sort [3,1,2] in ascending order.",
    expected_answer=[1, 2, 3],
)
FORMAT = 'Return only a JSON object with the key "answer".'
REPLIES = {
    "A": '{"answer":[1,2,3]}',
    "B": '{"answer":[1,3,2]}',
    "C": 'The answer is {"answer":[1,2,3]}',
    "D": '{"answer":[1,2,3]} extra',
}

if __name__ == "__main__":
    print(TASK.instruction, FORMAT)
    for name, text in REPLIES.items():
        print(name, text)
