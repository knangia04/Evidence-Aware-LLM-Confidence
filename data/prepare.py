
def extract_supporting_sentences(example):
    supporting_facts = example["supporting_facts"]
    context = example["context"]

    supporting_sentences = []

    for title, sentence_id in zip(
        supporting_facts["title"],
        supporting_facts["sent_id"]
    ):
        for article_title, sentences in zip(
            context["title"],
            context["sentences"]
        ):
            if title == article_title:
                if 0 <= sentence_id < len(sentences):
                    supporting_sentences.append({
                        "title": title,
                        "sentence_id": sentence_id,
                        "text": sentences[sentence_id]
                    })
                break

    return supporting_sentences
