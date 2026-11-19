"""Compare two Linux DirectML UNet steps against saved Windows DDIM checkpoints.

The saved Windows conditioner output, start tensor, noise, schedule, and CPU
update arithmetic are reused. This isolates UNet inference without running
the VAE, vocoder, or a complete AudioSR job.
"""

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from linux_dml_backend import LATENT_SCALE, checkpoint_weights


def metrics(reference: np.ndarray, actual: np.ndarray) -> dict:
    difference = reference.astype(np.float64) - actual.astype(np.float64)
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    scale = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    return {"rmse": rmse, "relative_rmse": rmse / max(scale, 1e-12),
            "max_abs_difference": float(np.max(np.abs(difference)))}


def windows_step(sample, noise, v_cond, v_uncond, alpha, previous, sigma,
                 guidance):
    """Use the Windows worker's NumPy update to isolate model inference."""
    v = v_uncond + guidance * (v_cond - v_uncond)
    sqrt_alpha = np.sqrt(alpha)
    sqrt_one_alpha = np.sqrt(np.float32(1) - alpha)
    eps = sqrt_alpha * v + sqrt_one_alpha * sample
    pred_x0 = sqrt_alpha * sample - sqrt_one_alpha * v
    direction = np.sqrt(np.maximum(np.float32(1) - previous - sigma ** 2,
                                   np.float32(0))) * eps
    return np.ascontiguousarray(np.sqrt(previous) * pred_x0 + direction +
                                sigma * noise, dtype=np.float32)


def run(args) -> dict:
    import torch
    import torch_directml
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.openaimodel import UNetModel

    matches = sorted(args.windows_work.glob(
        "stage-reuse-*/channel_00_chunk_00000/ddim_fixture.npz"))
    if len(matches) != 1:
        raise ValueError(f"Expected one saved first-window DDIM fixture, got {len(matches)}")
    folder = matches[0].parent
    with np.load(matches[0], allow_pickle=False) as packed:
        fixture = {key: packed[key].copy() for key in
                   ("cond", "start", "noises", "times", "alpha_t",
                    "alpha_prev", "sigmas", "guidance")}
    shape = fixture["start"].shape
    if (shape != (1, 16, 64, 32) or fixture["cond"].shape != shape or
            len(fixture["times"]) not in (50, 100) or
            not 1 <= args.probe_steps <= len(fixture["times"])):
        raise ValueError("Unexpected saved DDIM geometry or probe length")
    checkpoint = args.checkpoint
    if checkpoint is None:
        config_path = (Path.home() / ".local/share/Audacity/Audacity4/extensions/"
                       "openvino-bridge/bridge_config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        checkpoint = Path(config["super_resolution"]["pytorch_checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    saved_run = json.loads((args.windows_work / "run.json").read_text(encoding="utf-8"))
    expected_size = saved_run.get("vocoder_checkpoint_size")
    if expected_size is not None and checkpoint.stat().st_size != expected_size:
        raise ValueError("Linux checkpoint size differs from saved Windows job")
    print(f"probe=fixture-ready shape={shape} steps={len(fixture['times'])} "
          f"probe_steps={args.probe_steps}", flush=True)
    torch.set_num_threads(2)
    config = get_basic_config()["model"]["params"]["unet_config"]["params"]
    model = UNetModel(**config).eval()
    model.load_state_dict(checkpoint_weights(checkpoint,
                          "model.diffusion_model."), strict=True)
    gc.collect()
    device = torch_directml.device()
    started = time.monotonic()
    model.to(device=device, dtype=torch.float32)
    print(f"probe=model-ready seconds={time.monotonic()-started:.2f}", flush=True)
    cond = torch.from_numpy(fixture["cond"]).float()
    uncond = torch.full_like(cond, -11.4981)
    cond_gpu = (cond * LATENT_SCALE).to(device)
    uncond_gpu = (uncond * LATENT_SCALE).to(device)
    times = fixture["times"]
    rows = []
    chained_sample = fixture["start"].copy()
    for step in range(args.probe_steps):
        index = len(times) - step - 1
        if args.chained:
            reference_input = chained_sample
        elif step == 0:
            reference_input = fixture["start"]
        else:
            reference_input = np.load(folder / "steps" / f"step_{step:03d}.npy",
                                      allow_pickle=False)
        reference_output = np.load(folder / "steps" / f"step_{step+1:03d}.npy",
                                   allow_pickle=False)
        if reference_input.shape != shape or reference_output.shape != shape:
            raise ValueError("Saved DDIM checkpoint shape differs")
        ts = torch.tensor([int(times[index])], dtype=torch.long, device=device)
        x = torch.from_numpy(reference_input.copy()).to(device)
        started = time.monotonic()
        with torch.no_grad():
            v_cond = model(torch.cat((x, cond_gpu), 1), ts,
                           context_list=[], context_attn_mask_list=[]).float().cpu().numpy()
            v_uncond = model(torch.cat((x, uncond_gpu), 1), ts,
                             context_list=[], context_attn_mask_list=[]).float().cpu().numpy()
        result = windows_step(reference_input, fixture["noises"][step],
                              v_cond, v_uncond, fixture["alpha_t"][index],
                              fixture["alpha_prev"][index], fixture["sigmas"][index],
                              fixture["guidance"])
        row = {"step": step + 1, "seconds": round(time.monotonic()-started, 3),
               **metrics(reference_output, result)}
        rows.append(row)
        if args.chained:
            chained_sample = result
        if step < 2 or (step + 1) % 10 == 0 or step + 1 == args.probe_steps:
            print(f"probe=step-complete {json.dumps(row)}", flush=True)
    return {"status": "measured", "windows_work": str(args.windows_work),
            "checkpoint_size": checkpoint.stat().st_size,
            "steps": len(times), "chained": args.chained, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-work", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--probe-steps", type=int, default=2)
    parser.add_argument("--chained", action="store_true",
                        help="Feed each Linux output into the next DDIM step")
    args = parser.parse_args()
    result = run(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        raise FileExistsError(args.report)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"probe=report path={args.report}", flush=True)


if __name__ == "__main__":
    main()
