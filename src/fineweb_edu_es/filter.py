import argparse
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MIN_LENGTH_RATIO = 1.0
DEFAULT_MAX_LENGTH_RATIO = 1.4


def read_jsonl(path: str):
    """Yield valid JSON objects from a JSONL file."""
    with open(path, "r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped_line = line.strip()

            if not stripped_line:
                continue

            try:
                record = json.loads(stripped_line)
            except json.JSONDecodeError as exc:
                yield {
                    "_invalid_json": True,
                    "_line_number": line_number,
                    "_error": str(exc),
                }
                continue

            record["_line_number"] = line_number
            yield record


def write_jsonl_record(
    output_file: Any,
    record: Dict[str, Any],
) -> None:
    """Write one dictionary as a JSONL record."""
    output_file.write(
        json.dumps(
            record,
            ensure_ascii=False,
            default=str,
        )
        + "\n"
    )


def normalize_text(value: Any) -> str:
    """Normalize a text field without crashing on malformed values."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    return str(value).strip()


def calculate_length_ratio(
    input_text: str,
    refined_text: str,
) -> Optional[float]:
    """Return refined/input character ratio."""
    input_length = len(input_text)

    if input_length == 0:
        return None

    return len(refined_text) / input_length


def detect_model_explanation(text: str) -> bool:
    """Detect common model explanations instead of refined text."""
    normalized = text.strip().lower()

    suspicious_prefixes = (
        "here is the refined text",
        "here's the refined text",
        "refined text:",
        "texto refinado:",
        "aquí está el texto refinado",
        "el texto refinado es",
        "i cannot",
        "i can't",
        "lo siento",
        "no puedo",
    )

    return normalized.startswith(suspicious_prefixes)


def evaluate_record(
    record: Dict[str, Any],
    min_length_ratio: float,
    max_length_ratio: float,
    reject_unchanged: bool,
) -> Tuple[bool, List[str], Optional[float]]:
    """
    Evaluate whether a refined record should be accepted.

    The ratio is calculated against text_original because the new pipeline
    processes the complete document and only splits it internally into chunks.
    """
    reasons: List[str] = []

    if record.get("_invalid_json"):
        reasons.append("invalid_json")
        return False, reasons, None

    status = record.get("status")

    if status != "refined":
        reasons.append(f"invalid_status:{status}")

    finish_reason = record.get("finish_reason")

    if finish_reason and "length" in str(finish_reason):
        reasons.append("incomplete_generation")

    original_text_value = record.get("text_original", "")
    refined_text_value = record.get("text_refined", "")

    invalid_original_text_type = (
        original_text_value is not None
        and not isinstance(original_text_value, str)
    )
    invalid_refined_text_type = (
        refined_text_value is not None
        and not isinstance(refined_text_value, str)
    )

    if invalid_original_text_type:
        reasons.append("invalid_text_original_type")

    if invalid_refined_text_type:
        reasons.append("invalid_text_refined_type")

    original_text = normalize_text(original_text_value)
    refined_text = normalize_text(refined_text_value)

    if not original_text:
        reasons.append("empty_input")

    if not refined_text:
        reasons.append("empty_refined_text")

    length_ratio = None

    if not invalid_original_text_type and not invalid_refined_text_type:
        length_ratio = calculate_length_ratio(
            input_text=original_text,
            refined_text=refined_text,
        )

        if length_ratio is not None:
            if length_ratio < min_length_ratio:
                reasons.append("refined_text_too_short")

            if length_ratio > max_length_ratio:
                reasons.append("refined_text_too_long")

    if reject_unchanged and original_text == refined_text:
        reasons.append("unchanged_text")

    if refined_text.startswith("```") or refined_text.endswith("```"):
        reasons.append("markdown_fence_detected")

    if detect_model_explanation(refined_text):
        reasons.append("model_explanation_detected")

    return len(reasons) == 0, reasons, length_ratio


def build_filtered_record(
    record: Dict[str, Any],
    accepted: bool,
    reasons: List[str],
    length_ratio: Optional[float],
) -> Dict[str, Any]:
    """Add filtering information to the original refined record."""
    output_record = {
        key: value for key, value in record.items() if not key.startswith("_")
    }

    output_record["filter_status"] = "accepted" if accepted else "rejected"
    output_record["filter_reasons"] = reasons
    output_record["length_ratio"] = (
        round(length_ratio, 4) if length_ratio is not None else None
    )

    return output_record


def create_report(
    input_path: str,
    accepted_output: str,
    rejected_output: str,
    total_records: int,
    accepted_records: int,
    rejected_records: int,
    rejection_reasons: Counter,
    min_length_ratio: float,
    max_length_ratio: float,
    reject_unchanged: bool,
) -> Dict[str, Any]:
    """Build the final filtering report."""
    acceptance_rate = accepted_records / total_records if total_records else 0.0

    return {
        "input_file": input_path,
        "accepted_output": accepted_output,
        "rejected_output": rejected_output,
        "total_records": total_records,
        "accepted_records": accepted_records,
        "rejected_records": rejected_records,
        "acceptance_rate": round(acceptance_rate, 4),
        "rejection_reasons": dict(rejection_reasons),
        "filter_configuration": {
            "min_length_ratio": min_length_ratio,
            "max_length_ratio": max_length_ratio,
            "reject_unchanged": reject_unchanged,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Filter refined FineWeb-Edu Spanish documents."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Refined JSONL file generated by refine.py.",
    )

    parser.add_argument(
        "--accepted-output",
        default=None,
        help="JSONL file for accepted documents.",
    )

    parser.add_argument(
        "--rejected-output",
        default=None,
        help="JSONL file for rejected documents.",
    )

    parser.add_argument(
        "--report-output",
        default=None,
        help="JSON report output path.",
    )

    parser.add_argument(
        "--min-length-ratio",
        type=float,
        default=DEFAULT_MIN_LENGTH_RATIO,
        help="Minimum refined/original length ratio. Default: 1.0.",
    )

    parser.add_argument(
        "--max-length-ratio",
        type=float,
        default=DEFAULT_MAX_LENGTH_RATIO,
        help="Maximum refined/original length ratio. Default: 1.4.",
    )

    parser.add_argument(
        "--reject-unchanged",
        action="store_true",
        help=(
            "Reject records whose refined text is identical " "to the original text."
        ),
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Validate command-line arguments."""
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    if args.min_length_ratio < 0:
        raise ValueError("--min-length-ratio cannot be negative.")

    if args.max_length_ratio <= 0:
        raise ValueError("--max-length-ratio must be greater than zero.")

    if args.min_length_ratio > args.max_length_ratio:
        raise ValueError(
            "--min-length-ratio cannot be greater than " "--max-length-ratio."
        )


def get_default_output_paths(
    input_path: str,
) -> Tuple[str, str, str]:
    """Build output paths based on the input filename."""
    input_directory = os.path.dirname(input_path) or "."
    input_filename = os.path.basename(input_path)
    filename_without_extension = os.path.splitext(input_filename)[0]

    accepted_output = os.path.join(
        input_directory,
        f"{filename_without_extension}_accepted.jsonl",
    )

    rejected_output = os.path.join(
        input_directory,
        f"{filename_without_extension}_rejected.jsonl",
    )

    report_output = os.path.join(
        input_directory,
        f"{filename_without_extension}_filter_report.json",
    )

    return accepted_output, rejected_output, report_output


def main() -> None:
    """Run the refined-document filtering process."""
    args = parse_args()
    validate_args(args)

    (
        default_accepted_output,
        default_rejected_output,
        default_report_output,
    ) = get_default_output_paths(args.input)

    accepted_output = args.accepted_output or default_accepted_output
    rejected_output = args.rejected_output or default_rejected_output
    report_output = args.report_output or default_report_output

    for path in (
        accepted_output,
        rejected_output,
        report_output,
    ):
        directory = os.path.dirname(path)

        if directory:
            os.makedirs(directory, exist_ok=True)

    total_records = 0
    accepted_records = 0
    rejected_records = 0
    rejection_reasons: Counter = Counter()

    with (
        open(
            accepted_output,
            "w",
            encoding="utf-8",
        ) as accepted_file,
        open(
            rejected_output,
            "w",
            encoding="utf-8",
        ) as rejected_file,
    ):
        for record in read_jsonl(args.input):
            total_records += 1

            accepted, reasons, length_ratio = evaluate_record(
                record=record,
                min_length_ratio=args.min_length_ratio,
                max_length_ratio=args.max_length_ratio,
                reject_unchanged=args.reject_unchanged,
            )

            output_record = build_filtered_record(
                record=record,
                accepted=accepted,
                reasons=reasons,
                length_ratio=length_ratio,
            )

            if accepted:
                accepted_records += 1
                write_jsonl_record(
                    accepted_file,
                    output_record,
                )
            else:
                rejected_records += 1
                rejection_reasons.update(reasons)
                write_jsonl_record(
                    rejected_file,
                    output_record,
                )

    report = create_report(
        input_path=args.input,
        accepted_output=accepted_output,
        rejected_output=rejected_output,
        total_records=total_records,
        accepted_records=accepted_records,
        rejected_records=rejected_records,
        rejection_reasons=rejection_reasons,
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
        reject_unchanged=args.reject_unchanged,
    )

    with open(
        report_output,
        "w",
        encoding="utf-8",
    ) as report_file:
        json.dump(
            report,
            report_file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Accepted documents: {accepted_records}")
    print(f"Rejected documents: {rejected_records}")
    print(f"Accepted output: {accepted_output}")
    print(f"Rejected output: {rejected_output}")
    print(f"Report saved to: {report_output}")


if __name__ == "__main__":
    main()