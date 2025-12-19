from dataclasses import dataclass

import nltk
from comet import download_model, load_from_checkpoint
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU, CHRF


@dataclass
class MetricResults:
    """Container for all evaluation metrics."""

    bleu: float
    chrf: float
    chrfpp: float
    rouge1: float
    rouge2: float
    rougeL: float
    meteor: float
    comet: float | None = None


def _ensure_nltk_data():
    """Ensure required NLTK data is downloaded."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)


def calculate_bleu(hypotheses: list[str], references: list[str]) -> float:
    """Calculate corpus-level BLEU score."""
    bleu = BLEU()
    result = bleu.corpus_score(hypotheses, [references])
    return result.score


def calculate_chrf(hypotheses: list[str], references: list[str]) -> tuple[float, float]:
    """Calculate corpus-level chrF and chrF++ scores."""
    chrf = CHRF()
    chrfpp = CHRF(word_order=2)

    chrf_score = chrf.corpus_score(hypotheses, [references])
    chrfpp_score = chrfpp.corpus_score(hypotheses, [references])

    return chrf_score.score, chrfpp_score.score


def calculate_rouge(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """Calculate average ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L)."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

    scores = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    count = 0

    for hyp, ref in zip(hypotheses, references):
        if not hyp:
            continue
        result = scorer.score(ref, hyp)
        scores["rouge1"] += result["rouge1"].fmeasure
        scores["rouge2"] += result["rouge2"].fmeasure
        scores["rougeL"] += result["rougeL"].fmeasure
        count += 1

    if count > 0:
        scores = {k: v / count for k, v in scores.items()}

    return scores


def calculate_meteor(hypotheses: list[str], references: list[str]) -> float:
    """Calculate average METEOR score."""
    _ensure_nltk_data()
    from nltk.translate.meteor_score import meteor_score

    total = 0.0
    count = 0

    for hyp, ref in zip(hypotheses, references):
        if not hyp:
            continue
        hyp_tokens = nltk.word_tokenize(hyp)
        ref_tokens = nltk.word_tokenize(ref)
        total += meteor_score([ref_tokens], hyp_tokens)
        count += 1

    return total / count if count > 0 else 0.0


def calculate_comet(
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
    model_name: str = "Unbabel/wmt22-comet-da",
) -> float:
    """Calculate COMET score.

    Args:
        sources: Source texts
        hypotheses: Model translations
        references: Reference translations
        model_name: COMET model to use

    Returns:
        COMET score (system-level)
    """
    model_path = download_model(model_name)
    model = load_from_checkpoint(model_path)

    data = [
        {"src": src, "mt": hyp, "ref": ref}
        for src, hyp, ref in zip(sources, hypotheses, references)
        if hyp  # Skip empty translations
    ]

    if not data:
        return 0.0

    output = model.predict(data, batch_size=8, gpus=0, num_workers=1)
    return output.system_score


def calculate_comet_per_sample(
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
    model_name: str = "Unbabel/wmt22-comet-da",
) -> tuple[list[float], float]:
    """Calculate per-sample and system-level COMET scores.

    Args:
        sources: Source texts
        hypotheses: Model translations
        references: Reference translations
        model_name: COMET model to use

    Returns:
        Tuple of (per-sample scores list, system-level score)
        Per-sample scores are 0.0 for empty hypotheses
    """
    model_path = download_model(model_name)
    model = load_from_checkpoint(model_path)

    # Track which indices have valid data
    valid_indices = []
    data = []
    for i, (src, hyp, ref) in enumerate(zip(sources, hypotheses, references)):
        if hyp:
            valid_indices.append(i)
            data.append({"src": src, "mt": hyp, "ref": ref})

    if not data:
        return [0.0] * len(sources), 0.0

    output = model.predict(data, batch_size=8, gpus=0, num_workers=1)

    # Map scores back to original indices
    per_sample_scores = [0.0] * len(sources)
    for idx, score in zip(valid_indices, output.scores):
        per_sample_scores[idx] = score

    return per_sample_scores, output.system_score


def evaluate_all(
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
    include_comet: bool = True,
) -> MetricResults:
    """Calculate all translation quality metrics.

    Args:
        sources: Source texts
        hypotheses: Model translations
        references: Reference translations
        include_comet: Whether to calculate COMET (slower)

    Returns:
        MetricResults with all scores
    """
    # Filter out empty translations for consistent evaluation
    valid_data = [
        (src, hyp, ref)
        for src, hyp, ref in zip(sources, hypotheses, references)
        if hyp
    ]

    if not valid_data:
        return MetricResults(
            bleu=0.0,
            chrf=0.0,
            chrfpp=0.0,
            rouge1=0.0,
            rouge2=0.0,
            rougeL=0.0,
            meteor=0.0,
            comet=None,
        )

    valid_sources, valid_hyps, valid_refs = zip(*valid_data)
    valid_hyps = list(valid_hyps)
    valid_refs = list(valid_refs)
    valid_sources = list(valid_sources)

    print("Calculating BLEU...")
    bleu = calculate_bleu(valid_hyps, valid_refs)

    print("Calculating chrF/chrF++...")
    chrf, chrfpp = calculate_chrf(valid_hyps, valid_refs)

    print("Calculating ROUGE...")
    rouge = calculate_rouge(valid_hyps, valid_refs)

    print("Calculating METEOR...")
    meteor = calculate_meteor(valid_hyps, valid_refs)

    comet = None
    if include_comet:
        print("Calculating COMET (this may take a while)...")
        comet = calculate_comet(valid_sources, valid_hyps, valid_refs)

    return MetricResults(
        bleu=bleu,
        chrf=chrf,
        chrfpp=chrfpp,
        rouge1=rouge["rouge1"],
        rouge2=rouge["rouge2"],
        rougeL=rouge["rougeL"],
        meteor=meteor,
        comet=comet,
    )
