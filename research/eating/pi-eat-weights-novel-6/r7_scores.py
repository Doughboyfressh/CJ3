"""Score a recorded model response against each reference independently."""


def fresh_scores(outputs, truth, predictions=None):
    def matches(reference):
        return sum(answer is not None and answer == expected
                   for answer, expected in zip(outputs, reference, strict=True))

    report = {"n": len(outputs), "model_correct": matches(truth)}
    if predictions is not None:
        report["program_matches_model"] = matches(predictions)
    report["model_outputs"] = outputs
    return report
