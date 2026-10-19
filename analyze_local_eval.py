import json
from pathlib import Path

import torch
import torchvision.transforms.functional as tf
from PIL import Image, ImageDraw, ImageFont

from lpipsPyTorch import lpips
from utils.image_utils import psnr
from utils.loss_utils import ssim


ROOT = Path("output/saint_joseph_mixgs_a2_100k_aabb_analysis")
VIEW_ROOT = ROOT / "test" / "ours_100000"
RENDER_ROOT = VIEW_ROOT / "renders"
GT_ROOT = VIEW_ROOT / "gt"


def tensor(path: Path) -> torch.Tensor:
    return tf.to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).cuda()


names = sorted(path.name for path in RENDER_ROOT.glob("*.png"))
rows = []
for name in names:
    rendered = tensor(RENDER_ROOT / name)
    gt = tensor(GT_ROOT / name)
    rows.append(
        {
            "view": name,
            "l1": torch.abs(rendered - gt).mean().item(),
            "psnr": psnr(rendered, gt).mean().item(),
            "ssim": ssim(rendered, gt).mean().item(),
            "lpips": lpips(rendered, gt, net_type="vgg").item(),
        }
    )

summary = {
    metric: sum(row[metric] for row in rows) / len(rows)
    for metric in ("l1", "psnr", "ssim", "lpips")
}
ranked = sorted(rows, key=lambda row: row["psnr"])
report = {
    "iteration": 100000,
    "test_views": len(rows),
    "summary": summary,
    "worst_by_psnr": ranked[:6],
    "best_by_psnr": list(reversed(ranked[-3:])),
    "per_view": rows,
}
(ROOT / "local_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

selected = ranked[:4] + [ranked[len(ranked) // 2], ranked[-1]]
thumb_w, thumb_h = 504, 378
label_h = 48
sheet = Image.new("RGB", (thumb_w * 3, (thumb_h + label_h) * len(selected) + 42), "white")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
for col, title in enumerate(("Ground truth", "A2 100k render", "Absolute error x4")):
    draw.text((col * thumb_w + 12, 9), title, fill="black", font=font)

for row_idx, metrics in enumerate(selected):
    name = metrics["view"]
    gt = Image.open(GT_ROOT / name).convert("RGB")
    rendered = Image.open(RENDER_ROOT / name).convert("RGB")
    gt_t = torch.from_numpy(__import__("numpy").array(gt, dtype="float32"))
    rendered_t = torch.from_numpy(__import__("numpy").array(rendered, dtype="float32"))
    error = torch.clamp(torch.abs(gt_t - rendered_t) * 4.0, 0, 255).byte().numpy()
    images = (gt, rendered, Image.fromarray(error))
    y = 42 + row_idx * (thumb_h + label_h)
    for col, image in enumerate(images):
        sheet.paste(image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (col * thumb_w, y))
    label = (
        f"{name}   PSNR {metrics['psnr']:.2f} dB   SSIM {metrics['ssim']:.3f}   "
        f"LPIPS {metrics['lpips']:.3f}   L1 {metrics['l1']:.4f}"
    )
    draw.text((12, y + thumb_h + 10), label, fill="black", font=small)

sheet.save(ROOT / "analysis_contact_sheet.jpg", quality=92)
print(json.dumps(report, indent=2))
