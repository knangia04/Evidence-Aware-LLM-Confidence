
def create_evidence_conditions(supporting_sentences):
    complete = []
    missing = []

    for fact in supporting_sentences:
        complete.append(fact["text"])

    # Remove the final supporting sentence
    missing = complete[:-1]

    return {
        "complete": complete,
        "missing": missing
    }
