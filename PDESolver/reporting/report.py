import argparse
import json
from pathlib import Path


def build_report(run_summary: dict) -> str:
    lines = []
    lines.append("# 实验报告\n\n")
    lines.append(f"- 运行时间：`{run_summary['run_timestamp']}`\n")
    lines.append(f"- 结果目录：`{run_summary['run_dir']}`\n")
    lines.append(f"- 设备：`{run_summary['device']}`\n")
    lines.append(f"- 数据集子集：`{run_summary['dataset_summary']['subset']}`\n")
    lines.append(
        f"- 数据划分：train `{run_summary['dataset_summary']['train_size']}` / "
        f"val `{run_summary['dataset_summary']['val_size']}` / "
        f"test `{run_summary['dataset_summary']['test_size']}`\n\n"
    )

    lines.append("## 核心配置\n\n")
    lines.append(f"- batch_size=`{run_summary['config']['batch_size']}`\n")
    lines.append(f"- num_epochs=`{run_summary['config']['num_epochs']}`\n")
    lines.append(f"- learning_rate=`{run_summary['config']['learning_rate']}`\n")
    lines.append(f"- rollout_steps=`{run_summary['config']['rollout_steps']}`\n")
    lines.append(f"- rollout_loss_decay=`{run_summary['config']['rollout_loss_decay']}`\n\n")

    lines.append("## 结果总览\n\n")
    rollout_steps = run_summary["config"]["rollout_steps"]
    lines.append(
        f"| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | {rollout_steps}步 Avg MSE | {rollout_steps}步 Final MSE |\n"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for model in run_summary["models"]:
        lines.append(
            f"| {model['model_name']} | {model['param_count']:,} | {model['best_epoch']} | "
            f"{model['best_val_loss']:.6f} | {model['test_metrics']['mse']:.6f} | "
            f"{model['rollout_metrics']['avg_mse']:.6f} | {model['rollout_metrics']['final_step_mse']:.6f} |\n"
        )
    lines.append("\n")

    lines.append("## 逐步 Rollout\n\n")
    for model in run_summary["models"]:
        per_step = ", ".join([f"step{item['step']}: {item['mse']:.6f}" for item in model["rollout_metrics"]["per_step"]])
        lines.append(f"- `{model['model_name']}`: {per_step}\n")
    lines.append("\n")

    lines.append("## 文件输出\n\n")
    for model in run_summary["models"]:
        lines.append(
            f"- `{model['model_name']}`: "
            f"[summary.json]({model['summary_json_rel']}), "
            f"[training_curve.png]({model['curve_rel']}), "
            f"[prediction.png]({model['prediction_rel']}), "
            f"[rollout_prediction.png]({model['rollout_prediction_rel']})\n"
        )
    lines.append("\n")
    return "".join(lines)


def write_experiment_report(run_summary_path: Path, output_path: Path):
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_report(run_summary), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="根据 run_summary.json 生成实验报告 Markdown")
    parser.add_argument("--run-summary", required=True)
    parser.add_argument("--output", default="./results/experiment_report.md")
    return parser.parse_args()


def main():
    args = parse_args()
    write_experiment_report(Path(args.run_summary), Path(args.output))
    print(f"实验报告已生成：{args.output}")


if __name__ == "__main__":
    main()
