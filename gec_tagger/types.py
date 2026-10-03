from dataclasses import dataclass, field


@dataclass
class EditSpan:
    token_index: int
    source_token: str
    tag: str
    iteration: int = 0  # which correction pass (0-based) produced this edit


@dataclass
class CorrectionResult:
    original: str
    corrected: str
    edits: list[EditSpan] = field(default_factory=list)
    iterations: int = 0

    @property
    def was_corrected(self) -> bool:
        return self.original != self.corrected


@dataclass
class IterationState:
    """One step of Predictor.correct_streaming()."""

    sentence_index: int  # index into the input batch
    iteration: int
    source_tokens: list[str]  # includes the leading $START
    tags: list[str]
    is_final: bool
