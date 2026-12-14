"""Пороговая выдача и изолируемая от модели логика отказа."""
REFUSAL = 'Недостаточно информации'


def rag_answer(question, search_fn, generate_fn, threshold, k=1):
    _, hits = search_fn(question, k=k, correct=False)
    selected = [h for h in hits if h['score'] >= threshold]
    if not selected:
        return {'answer': REFUSAL, 'sources': []}
    return {'answer': generate_fn(question, selected), 'sources': selected}
