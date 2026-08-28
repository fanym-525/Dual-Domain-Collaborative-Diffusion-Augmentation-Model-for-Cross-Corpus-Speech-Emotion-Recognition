import os
import time
import json
import copy

from src.utils import load_yaml, set_seed, ensure_dir, get_device
from src.dataio import (
    build_spec_params_from_config,
    infer_label_set_from_datasets,
    load_samples_from_label_dirs,
    Sample,
)
from src.logger import MemoryStore
from src.llm_ollama import OllamaLLM
from src.models import SERModel, UNetStyleAdapter
from src.prototype_bank import PrototypeBankBuilder
from src.evaluation import compute_source_stats
from src.agent import ReActBatchRAGAgent
from src.visualization import RunVisualizer
from src.prompts import PromptManager
from src.logger import TrajectoryEvent
from src.trainer import pretrain_ser_on_source
from src.utils import now_iso


def _label_counts(samples):
    counts = {}
    for s in samples:
        counts[s.emotion_label] = counts.get(s.emotion_label, 0) + 1
    return counts


def _bounded_int(value, default, lo, hi):
    try:
        v = int(value)
    except Exception:
        v = int(default)
    return max(lo, min(hi, v))


def _bounded_float(value, default, lo, hi):
    try:
        v = float(value)
    except Exception:
        v = float(default)
    return max(lo, min(hi, v))


def _llm_generate_json(llm, system, user):
    try:
        out = llm.generate(system, user)
        return out if isinstance(out, dict) else {}
    except Exception as exc:
        return {"_error": str(exc), "_fallback_used": True}


def plan_source_pretrain(cfg, llm, memory, run_id, source_train, source_eval, label_set):
    defaults = dict(cfg.get("source_pretrain", {}))
    variables = {
        "source_train_size": len(source_train),
        "source_eval_size": len(source_eval),
        "label_set": label_set,
        "source_label_counts": _label_counts(source_train),
        "defaults": defaults,
    }
    system, user = PromptManager.build("Prompt_SourcePretrainPlan", variables)
    out = _llm_generate_json(llm, system, user)
    memory.append(TrajectoryEvent(
        run_id=run_id,
        round=-1,
        module="SourcePretrainPlan",
        prompt_id="Prompt_SourcePretrainPlan",
        prompt={"system": system, "user": user},
        llm_output=out,
        tool_calls=[],
        timestamp=now_iso(),
    ))

    raw_plan = out.get("pretrain", out)
    plan = {
        "enabled": bool(raw_plan.get("enabled", defaults.get("enabled", True))),
        "epochs": _bounded_int(raw_plan.get("epochs", defaults.get("epochs", 12)), defaults.get("epochs", 12), 1, 200),
        "batch_size": _bounded_int(raw_plan.get("batch_size", defaults.get("batch_size", 16)), defaults.get("batch_size", 16), 1, 256),
        "lr": _bounded_float(raw_plan.get("lr", defaults.get("lr", 1e-3)), defaults.get("lr", 1e-3), 1e-6, 1.0),
        "weight_decay": _bounded_float(raw_plan.get("weight_decay", defaults.get("weight_decay", 1e-4)), defaults.get("weight_decay", 1e-4), 0.0, 1.0),
        "use_adapter": bool(raw_plan.get("use_adapter", defaults.get("use_adapter", True))),
    }
    return plan


def plan_prototype_bank(cfg, llm, memory, run_id, source_samples, label_set, pretrain_info):
    defaults = dict(cfg.get("prototype_bank", {}))
    variables = {
        "source_size": len(source_samples),
        "label_set": label_set,
        "source_label_counts": _label_counts(source_samples),
        "pretrain_summary": {
            "mode": pretrain_info.get("mode"),
            "source_eval": pretrain_info.get("source_eval", {}),
            "source_train": pretrain_info.get("source_train", {}),
        },
        "defaults": defaults,
    }
    system, user = PromptManager.build("Prompt_PrototypeBankPlan", variables)
    out = _llm_generate_json(llm, system, user)
    memory.append(TrajectoryEvent(
        run_id=run_id,
        round=-1,
        module="PrototypeBankPlan",
        prompt_id="Prompt_PrototypeBankPlan",
        prompt={"system": system, "user": user},
        llm_output=out,
        tool_calls=[],
        timestamp=now_iso(),
    ))

    raw_plan = out.get("prototype_bank", out)
    return {
        "k_per_label": _bounded_int(raw_plan.get("k_per_label", defaults.get("k_per_label", 4)), defaults.get("k_per_label", 4), 1, 32),
        "exemplars_per_cluster": _bounded_int(
            raw_plan.get("exemplars_per_cluster", defaults.get("exemplars_per_cluster", 2)),
            defaults.get("exemplars_per_cluster", 2),
            1,
            16,
        ),
    }


def run_one_pair(cfg, device, data_root, run_root, spec, label_set, source_name, target_name):
    source_dir = f"{data_root}/{source_name}"
    target_dir = f"{data_root}/{target_name}"

    source_train, source_eval = load_samples_from_label_dirs(
        source_dir,
        domain_name="source",
        spec=spec,
        eval_ratio=cfg["experiment"]["eval_ratio"],
        seed=cfg["seed"],
    )
    source_samples = source_train + source_eval

    target_train, target_eval = load_samples_from_label_dirs(
        target_dir,
        domain_name="target",
        spec=spec,
        eval_ratio=cfg["experiment"]["eval_ratio"],
        seed=cfg["seed"],
    )

    if len(source_samples) == 0:
        raise RuntimeError(f"Source dataset empty: {source_name}")
    if len(target_train) == 0 or len(target_eval) == 0:
        raise RuntimeError(f"Target dataset invalid split: {target_name}")

    run_id = f"{source_name}_to_{target_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = f"{run_root}/{run_id}"
    ensure_dir(run_dir)

    with open(f"{run_dir}/resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    memory = MemoryStore(run_dir)
    visualizer = RunVisualizer(run_dir)

    llm = OllamaLLM(
        model=cfg["ollama"]["model"],
        host=cfg["ollama"]["host"],
        temperature=cfg["ollama"]["temperature"],
    )

    ser_model = SERModel(
        mel_bins=spec.mel_bins,
        emb_dim=cfg["model"]["emb_dim"],
        num_classes=len(label_set),
    ).to(device)

    label_to_idx = {label: i for i, label in enumerate(label_set)}
    pretrain_plan = plan_source_pretrain(cfg, llm, memory, run_id, source_train, source_eval, label_set)
    pretrain_info = pretrain_ser_on_source(
        ser_model=ser_model,
        source_train=source_train,
        source_eval=source_eval,
        label_to_idx=label_to_idx,
        label_set=label_set,
        cfg_pretrain=pretrain_plan,
        device=device,
    )
    memory.append_simple(
        run_id,
        -1,
        "SourcePretrainExec",
        {"plan": pretrain_plan, "result": pretrain_info},
    )

    ser_frozen = SERModel(
        mel_bins=spec.mel_bins,
        emb_dim=cfg["model"]["emb_dim"],
        num_classes=len(label_set),
    ).to(device)
    ser_frozen.load_state_dict(copy.deepcopy(ser_model.state_dict()))

    proto_plan = plan_prototype_bank(cfg, llm, memory, run_id, source_samples, label_set, pretrain_info)
    unet = UNetStyleAdapter(cond_dim=cfg["model"]["emb_dim"]).to(device)

    builder = PrototypeBankBuilder(
        emb_dim=cfg["model"]["emb_dim"],
        k_per_label=proto_plan["k_per_label"],
        exemplars_per_cluster=proto_plan["exemplars_per_cluster"],
        device=device,
        seed=cfg["seed"],
    )
    proto_bank = builder.build(source_samples, ser_model)
    memory.append_simple(
        run_id,
        -1,
        "PrototypeBankBuild",
        {
            "plan": proto_plan,
            "source_samples": len(source_samples),
            "clusters": len(proto_bank.clusters),
            "label_counts": _label_counts(source_samples),
        },
    )

    source_stats = compute_source_stats(source_samples, ser_model, device)

    source_labels = sorted(list(set(s.emotion_label for s in source_samples)))
    target_labels = sorted(list(set(s.emotion_label for s in target_eval)))

    agent = ReActBatchRAGAgent(
        run_id=run_id,
        config=cfg,
        llm=llm,
        memory=memory,
        label_set=label_set,
        sample_cls=Sample,
        ser_model=ser_model,
        ser_frozen=ser_frozen,
        unet=unet,
        proto_bank=proto_bank,
        source_stats=source_stats,
        device=device,
        calibration_samples=source_eval,
        visualizer=visualizer,
    )

    result = agent.run(
        rounds=cfg["experiment"]["rounds"],
        source_labels=source_labels,
        target_labels=target_labels,
        source_samples=source_samples,
        target_train=target_train,
        target_eval=target_eval,
    )

    with open(f"{run_dir}/final_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nRun dir: {run_dir}")
    print(f"Trajectory log: {result['final']['log_path']}")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])

    device = get_device(cfg["device"])
    data_root = cfg["paths"]["data_root"]
    run_root = cfg["paths"]["run_root"]
    ensure_dir(run_root)

    # 不再从 /data/config 读取
    spec = build_spec_params_from_config(cfg)

    dataset_names = cfg["experiment"].get("dataset_names", [])

    if len(dataset_names) > 0:
        pairs = []
        for s in dataset_names:
            for t in dataset_names:
                if s != t:
                    pairs.append((s, t))
    else:
        source_name = cfg["experiment"]["source_dataset"]
        target_name = cfg["experiment"]["target_dataset"]
        pairs = [(source_name, target_name)]
        dataset_names = [source_name, target_name]

    # 统一 label_set 自动从数据集子目录推断
    label_set = infer_label_set_from_datasets(data_root, dataset_names)
    if len(label_set) == 0:
        raise RuntimeError("Failed to infer label_set from dataset directories.")

    all_results = {}

    for source_name, target_name in pairs:
        print(f"\n===== Running: source={source_name} -> target={target_name} =====")
        result = run_one_pair(
            cfg=cfg,
            device=device,
            data_root=data_root,
            run_root=run_root,
            spec=spec,
            label_set=label_set,
            source_name=source_name,
            target_name=target_name,
        )
        all_results[f"{source_name}_to_{target_name}"] = result

    if len(pairs) > 1:
        summary_path = f"{run_root}/batch_summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\nBatch summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
