from pydantic import BaseModel, ConfigDict

class RefundResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )
    answer: int

def validate_refund(text):
    return RefundResult.model_validate_json(
        text
    )

if __name__ == "__main__":
    example = '{"answer": 30}'
    result = validate_refund(example)
    print(result.answer)
