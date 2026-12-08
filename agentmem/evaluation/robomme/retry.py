"""Three-attempt format validation without changing observations or memory."""
from copy import deepcopy


def request_validated(session, url, request, validate):
    """Request at most three generations and return only validated predictions.

    Args:
        session: HTTP session used for the existing VLM endpoint.
        url: Chat completions URL.
        request: Original request, including unchanged images and sampling settings.
        validate: Callable validating response text without modifying memory.

    Returns:
        Prediction or None, final response body, and all generation attempt records.
    """
    attempts = []
    error = None
    for attempt in range(3):
        payload = deepcopy(request)
        if error is not None:
            payload['messages'].append({'role': 'user', 'content': (
                f'Generation attempt {attempt + 1}/3. Previous validation error: {error}. '
                'Return only a valid JSON object following the required schema. '
                'Hint labels must be grasp_target, place_target, or move_target. '
                'Do not include markdown fences or explanations.'
            )})
        response = session.post(url, json=payload, timeout=180)
        response.raise_for_status()
        body = response.json()
        raw = body['choices'][0]['message']['content']
        record = {'attempt': attempt + 1, 'response': raw, 'request_id': body.get('id'), 'usage': body.get('usage')}
        try:
            prediction = validate(raw)
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)
            record['error'] = error
            attempts.append(record)
        else:
            attempts.append(record)
            return prediction, body, attempts
    return None, body, attempts
