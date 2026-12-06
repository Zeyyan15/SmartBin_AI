
import re


def normalize_text(text):
    """Normalize text before calculating WER."""
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def calculate_wer(reference, hypothesis):
    """Calculate substitutions, deletions, insertions and WER."""

    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()

    rows = len(ref) + 1
    cols = len(hyp) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):

            cost = 0 if ref[i - 1] == hyp[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    i, j = len(ref), len(hyp)
    substitutions = deletions = insertions = 0

    while i > 0 or j > 0:

        if (
            i > 0 and j > 0
            and ref[i - 1] == hyp[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            i -= 1
            j -= 1

        elif (
            i > 0 and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            substitutions += 1
            i -= 1
            j -= 1

        elif (
            i > 0
            and dp[i][j] == dp[i - 1][j] + 1
        ):
            deletions += 1
            i -= 1

        else:
            insertions += 1
            j -= 1

    word_count = len(ref)

    wer = (
        (substitutions + deletions + insertions) / word_count
        if word_count else (0.0 if not hyp else 1.0)
    )

    return {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "reference_words": word_count,
        "wer": wer,
        "wer_percentage": wer * 100
    }


def evaluate_and_save(
    reference_text,
    recognized_text,
    audio_file=None,
    model="base.en",
    transcription_time=None,
    database=None
):
    """Calculate WER and optionally save it to SQLite."""

    result = calculate_wer(
        reference_text,
        recognized_text
    )

    if database is not None:
        database.log_voice_evaluation(
            audio_file=audio_file,
            model=model,
            reference_text=reference_text,
            recognized_text=recognized_text,
            substitutions=result["substitutions"],
            deletions=result["deletions"],
            insertions=result["insertions"],
            reference_words=result["reference_words"],
            wer=result["wer"],
            transcription_time=transcription_time
        )

    return result
