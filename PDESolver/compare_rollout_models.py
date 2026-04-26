import argparse
import json
from datetime import datetime
from pathlib import Path

from evaluate_rollout_mse import evaluate_checkpoint
from training.utils import write_json


SECTION_START = "<!-- ROLLOUT_COMPARISON_START -->"
SECTION_END = "<!-- ROLLOUT_COMPARISON_END -->"


def parse_args():
    parser = argparse.ArgumentParser(description="对比 world / fno / deeponet 的多步 rollout 测试结果，并写入实验报告")
    parser.add_argument("--world-checkpoint", required=True)
    parser.add_argument("--fno-checkpoint", required=True)
    parser.add_argument("--deeponet-checkpoint", default=None)
    parser.add_argument("--rollout-steps", type=int, default=10)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--subset", default=None, choices=["bc", "geo", "prop", "all"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--report-path", default="./results/experiment_report.md")
    return parser.parse_args()


def build_section(payload: dict) -> str:
    lines = []
    lines.append(f"{SECTION_START}\n")
    lines.append("## 10步 Rollout 对比测试\n\n")
    lines.append(f"- 生成时间：`{payload['timestamp']}`\n")
    lines.append(f"- rollout_steps：`{payload['rollout_steps']}`\n")
    lines.append(f"- device：`{payload['device']}`\n")
    lines.append(f"- subset：`{payload['subset']}`\n\n")

    lines.append("| 模型 | Avg MSE | Final Step MSE | Avg MAE | Final Step MAE |\n")
    lines.append("| --- | ---: | ---: | ---: | ---: |\n")
    for item in payload["models"]:
        metrics = item["metrics"]
        lines.append(
            f"| {item['model']} | {metrics['avg_mse']:.8e} | {metrics['final_step_mse']:.8e} | "
            f"{metrics['avg_mae']:.8e} | {metrics['final_step_mae']:.8e} |\n"
        )
    lines.append("\n")

    lines.append("### 逐步 MSE\n\n")
    header = "| Step | " + " | ".join([f"{item['model']} MSE" for item in payload["models"]]) + " |\n"
    align = "| --- | " + " | ".join(["---:" for _ in payload["models"]]) + " |\n"
    lines.append(header)
    lines.append(align)
    per_step_groups = [item["metrics"]["per_step"] for item in payload["models"]]
    for step_bundle in zip(*per_step_groups):
        step_idx = step_bundle[0]["step"]
        values = " | ".join([f"{item['mse']:.8e}" for item in step_bundle])
        lines.append(f"| {step_idx} | {values} |\n")
    lines.append("\n")

    lines.append("### Checkpoint\n\n")
    for item in payload["models"]:
        lines.append(f"- `{item['model']}`: `{item['checkpoint']}`\n")
    lines.append(f"{SECTION_END}\n")
    return "".join(lines)


def upsert_section(report_path: Path, section_text: str):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        report_text = report_path.read_text(encoding="utf-8")
    else:
        report_text = "# 实验报告\n\n"

    if SECTION_START in report_text and SECTION_END in report_text:
        start_idx = report_text.index(SECTION_START)
        end_idx = report_text.index(SECTION_END) + len(SECTION_END)
        if end_idx < len(report_text) and report_text[end_idx:end_idx + 1] == "\n":
            end_idx += 1
        report_text = report_text[:start_idx] + section_text + report_text[end_idx:]
    else:
        if not report_text.endswith("\n"):
            report_text += "\n"
        report_text += "\n" + section_text

    report_path.write_text(report_text, encoding="utf-8")


def main():
    args = parse_args()
    world_payload = evaluate_checkpoint(
        checkpoint_path=Path(args.world_checkpoint),
        model_name="world",
        rollout_steps=args.rollout_steps,
        device_arg=args.device,
        data_root=args.data_root,
        subset=args.subset,
        batch_size=args.batch_size,
        max_eval_batches=args.max_eval_batches,
    )
    fno_payload = evaluate_checkpoint(
        checkpoint_path=Path(args.fno_checkpoint),
        model_name="fno",
        rollout_steps=args.rollout_steps,
        device_arg=args.device,
        data_root=args.data_root,
        subset=args.subset,
        batch_size=args.batch_size,
        max_eval_batches=args.max_eval_batches,
    )

    model_payloads = [world_payload, fno_payload]
    if args.deeponet_checkpoint:
        deeponet_payload = evaluate_checkpoint(
            checkpoint_path=Path(args.deeponet_checkpoint),
            model_name="deeponet",
            rollout_steps=args.rollout_steps,
            device_arg=args.device,
            data_root=args.data_root,
            subset=args.subset,
            batch_size=args.batch_size,
            max_eval_batches=args.max_eval_batches,
        )
        model_payloads.append(deeponet_payload)

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "rollout_steps": args.rollout_steps,
        "device": world_payload["device"],
        "subset": world_payload["config"]["subset"],
        "models": model_payloads,
    }

    if args.output_json:
        output_json = Path(args.output_json)
    else:
        output_json = Path(args.report_path).parent / f"rollout_compare_{args.rollout_steps}step.json"
    write_json(output_json, payload)

    upsert_section(Path(args.report_path), build_section(payload))

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\n对比结果已保存到: {output_json}")
    print(f"实验报告已更新: {args.report_path}")


if __name__ == "__main__":
    main()
