#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import json
import time
import yaml
import os
import torch
import torchvision
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import prefilter_voxel, render_mix
import sys
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from scene import LargeScene, MixGSModel
from scene.datasets import GSDataset, CacheDataLoader
from utils.camera_utils import loadCam
from utils.general_utils import safe_state, parse_cfg
from tqdm import tqdm
from os import makedirs
from utils.image_utils import psnr
from utils.log_utils import tensorboard_log_image, wandb_log_image
from utils.scale_diagnostics import (
    a3_hard_failure_reasons,
    should_log_a3_diagnostics,
    summarize_a3_attributes,
    summarize_gradient_group,
    summarize_scale_tensor,
)
from utils.training_control import should_stop_before_iteration
from argparse import ArgumentParser, Namespace
from lpipsPyTorch import lpips
from fused_ssim import fused_ssim


def training(dataset, opt, pipe, testing_iterations, saving_iterations, refilter_iterations, checkpoint_iterations,
             checkpoint, max_cache_num, diagnostic_interval, debug_from):
    first_iter = 0
    log_writer, image_logger = prepare_output_and_logger(dataset)

    modules = __import__('scene')
    model_config = dataset.model_config
    gaussians = getattr(modules, model_config['name'])(dataset.sh_degree, **model_config['kwargs'])

    mixgs = MixGSModel(
        hash_args=dataset.hash_args,
        fine_hash_args=dataset.fine_hash_args,
        net_args=dataset.network_args,
        growth_args=dataset.growth_args,
    )
    mixgs.train_setting(opt)

    scene = LargeScene(dataset, gaussians)
    gs_dataset = GSDataset(scene.getTrainCameras(), scene, dataset, pipe)
    if len(gs_dataset) > 0:
        print(f"Using maximum cache size of {max_cache_num} for {len(gs_dataset)} training images")
        data_loader = CacheDataLoader(gs_dataset, max_cache_num=max_cache_num, seed=42, batch_size=1, shuffle=True, num_workers=8)

    gaussians.training_setup(opt)
    growth_state = None
    mixgs_state = None
    if checkpoint:
        checkpoint_data = torch.load(checkpoint)
        if len(checkpoint_data) == 2:
            model_params, first_iter = checkpoint_data
        else:
            model_params, checkpoint_mixgs_state, first_iter = checkpoint_data
            if set(checkpoint_mixgs_state) == {
                "encoder", "decoder", "optimizer", "growth", "scale_reference"
            }:
                mixgs_state = checkpoint_mixgs_state
            elif set(checkpoint_mixgs_state) == {"encoder", "decoder", "optimizer", "growth"}:
                raise RuntimeError(
                    "A2 checkpoints cannot resume as A3 because they do not contain "
                    "the frozen initial scale reference"
                )
            else:
                # Compatibility with the earlier growth-only checkpoint format.
                growth_state = checkpoint_mixgs_state
        gaussians.restore(model_params, opt)
    mixgs.initialize_growth(gaussians.get_xyz.shape[0], gaussians.get_xyz.device)
    if mixgs_state is not None:
        mixgs.load_training_state_dict(mixgs_state)
    else:
        mixgs.initialize_scale_reference(gaussians.get_scaling)
        if growth_state is not None:
            mixgs.load_growth_state_dict(growth_state)
    hash_domain_stats = mixgs.encoder.validate_hash_domain(
        gaussians.get_xyz.detach(), context="training Gaussian centers"
    )
    print(
        "Hash domain check: "
        f"{hash_domain_stats['total'] - hash_domain_stats['outside']}/{hash_domain_stats['total']} centers inside"
    )

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0
    ema_time_render = 0.0
    ema_time_loss = 0.0
    ema_time_densify = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    iteration = first_iter
    while iteration <= opt.iterations:
        if len(gs_dataset) == 0:
            print("No training data found")
            print("\n[ITER {}] Saving Gaussians".format(iteration))
            scene.save(iteration, dataset)
            break

        for dataset_index, (cam_info, gt_image) in enumerate(data_loader):
            iter_start.record()

            # Render
            start = time.time()
            if (iteration - 1) == debug_from:
                pipe.debug = True

            vis_mask = prefilter_voxel(cam_info, gaussians, pipe, background)
            visible_global_ids = torch.nonzero(vis_mask, as_tuple=False).squeeze(1)
            hash_input = [gaussians.get_xyz[vis_mask].detach(), gaussians.get_scaling[vis_mask].detach(), gaussians.get_rotation[vis_mask].detach()]
            grown_visible = mixgs.growth_manager.grown_mask[visible_global_ids]
            fine_visible = mixgs.growth_manager.fine_mask[visible_global_ids]
            gs2_activation = mixgs.gs2_activation(visible_global_ids[grown_visible], iteration)
            decoded_data = mixgs.step(
                hash_input,
                cam_info['world_view_transform'][-1, :-1],
                visible_global_ids=visible_global_ids,
                gs2_visible_mask=grown_visible,
                gs2_activation=gs2_activation,
                fine_visible_mask=fine_visible,
            )

            if iteration == opt.joint_start_iter:
                gaussians.gaussian_training()

            render_pkg = render_mix(cam_info, gaussians, pipe, background, vis_mask, decoded_data)

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg[
                "viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
            end = time.time()
            ema_time_render = 0.4 * (end - start) + 0.6 * ema_time_render

            # Loss
            start = time.time()
            gt_image = gt_image.cuda()
            residual_error_map = (image.detach() - gt_image.detach()).abs().mean(dim=0)
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)))

            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite training loss at iteration {iteration}")

            loss.backward()
            if should_log_a3_diagnostics(iteration, diagnostic_interval):
                attribute_stats = summarize_a3_attributes(
                    raw_scaling=decoded_data["raw_scaling"],
                    scale_ratio=decoded_data["scale_ratio"],
                    scaling=decoded_data["d_scaling"],
                    color=torch.sigmoid(decoded_data["d_color"]),
                    opacity=decoded_data["d_opacity"],
                    live_coarse_scale=hash_input[1],
                    reference_scale=mixgs.visible_scale_reference(
                        visible_global_ids, visible_global_ids.shape[0]
                    ),
                    ratio_min=mixgs.scale_min_ratio,
                    ratio_max=mixgs.scale_max_ratio,
                )
                gradient_groups = {
                    "rgb_head": summarize_gradient_group(mixgs.decoder.gaussian_color.parameters()),
                    "scale_head": summarize_gradient_group(mixgs.decoder.gaussian_scaling.parameters()),
                    "opacity_head": summarize_gradient_group(mixgs.decoder.gaussian_opacity.parameters()),
                    "base_hash": summarize_gradient_group(mixgs.encoder.xyz_encoding.parameters()),
                    "fine_hash": summarize_gradient_group(mixgs.encoder.fine_xyz_encoding.parameters()),
                }
                hard_failures = a3_hard_failure_reasons(attribute_stats)
                for group_name, gradient_stats in gradient_groups.items():
                    if gradient_stats["nonfinite_fraction"] > 0.0:
                        hard_failures.append(f"nonfinite {group_name} gradient")
                alerts = []
                if (
                    attribute_stats["scale_ratio_near_lower_fraction"] > 0.20
                    or attribute_stats["scale_ratio_near_upper_fraction"] > 0.20
                ):
                    alerts.append("more than 20% of scale ratios are near a bound")
                if (
                    attribute_stats["live_reference_ratio_lt_0_25_fraction"] > 0.05
                    or attribute_stats["live_reference_ratio_gt_4_fraction"] > 0.05
                ):
                    alerts.append("more than 5% of live coarse scales moved beyond [0.25x, 4x]")
                if attribute_stats["rgb_gt_0_98_fraction"] > 0.50:
                    alerts.append("more than 50% of decoded RGB channels exceed 0.98")
                diagnostic_event = {
                    "event": "a3_training_diagnostics",
                    "iteration": iteration,
                    "attributes": attribute_stats,
                    "gradients": gradient_groups,
                    "alerts": alerts,
                    "hard_failures": hard_failures,
                    "grown_count": int(mixgs.growth_manager.grown_mask.sum().item()),
                    "fine_count": int(mixgs.growth_manager.fine_mask.sum().item()),
                    "gpu_allocated_bytes": int(torch.cuda.memory_allocated()),
                    "gpu_reserved_bytes": int(torch.cuda.memory_reserved()),
                }
                diagnostic_json = json.dumps(diagnostic_event, sort_keys=True)
                print(diagnostic_json)
                with open(os.path.join(scene.model_path, "a3_diagnostics.jsonl"), "a") as diagnostics_file:
                    diagnostics_file.write(diagnostic_json + "\n")
                if log_writer:
                    diagnostic_metrics = {
                        f"diagnostics/{key}": value
                        for key, value in attribute_stats.items()
                    }
                    for group_name, gradient_stats in gradient_groups.items():
                        diagnostic_metrics.update({
                            f"diagnostics/gradient_{group_name}_{key}": value
                            for key, value in gradient_stats.items()
                        })
                    log_writer.log_metrics(diagnostic_metrics, iteration)
                if hard_failures:
                    raise FloatingPointError(
                        f"A3 health check failed at iteration {iteration}: {', '.join(hard_failures)}"
                    )
            tail_stats = mixgs.update_tail_sensitivity()
            residual_stats = mixgs.update_residual_statistics(
                residual_error_map,
                visible_global_ids,
                hash_input[0],
                render_pkg["base_original_radii"],
                cam_info["full_proj_transform"],
            )
            new_grown_ids = mixgs.grow(iteration, gaussians)
            growth_stats = {}
            if tail_stats is not None:
                growth_stats.update(tail_stats)
            if residual_stats is not None:
                growth_stats.update(residual_stats)
            growth_stats.update(mixgs.growth_diagnostics(new_grown_ids))
            growth_stats["growth_new"] = int(new_grown_ids.numel())
            growth_stats["growth_total"] = int(mixgs.growth_manager.grown_mask.sum().item())
            growth_stats["gs2_base_ratio"] = (
                growth_stats["growth_total"] / max(int(mixgs.growth_manager.grown_mask.numel()), 1)
            )
            end = time.time()
            ema_time_loss = 0.4 * (end - start) + 0.6 * ema_time_loss

            iter_end.record()

            with torch.no_grad():
                # Progress bar
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if iteration % 10 == 0:
                    progress = {"Loss": f"{ema_loss_for_log:.{7}f}"}
                    if residual_stats is not None:
                        progress.update({
                            "R": f"{residual_stats['residual_mean']:.3e}",
                            "Rτ": f"{residual_stats['residual_threshold']:.3e}",
                            "Rvis": residual_stats["residual_visible"],
                        })
                    elif tail_stats is not None:
                        progress.update({
                            "T": f"{tail_stats['tail_pressure_mean']:.2e}",
                            "P": f"{tail_stats['tail_ratio_mean']:.3f}",
                            "vis": tail_stats["visible"],
                        })
                    progress_bar.set_postfix(progress)
                    progress_bar.update(10)
                if iteration == opt.iterations:
                    progress_bar.close()

                grads = gaussians.xyz_gradient_accum / gaussians.denom
                grads[grads.isnan()] = 0.0
                ema_time = {
                    "render": ema_time_render,
                    "loss": ema_time_loss,
                    "densify": ema_time_densify,
                    "num_points": radii.shape[0],
                    "mean_grad": grads.mean().item(),
                }

                lr = {}
                for param_group in gaussians.optimizer.param_groups:
                    lr[param_group['name']] = param_group['lr']

                for param_group in mixgs.optimizer.param_groups:
                    lr[param_group['name']] = param_group['lr']

                # Log and save
                training_report(dataset, log_writer, image_logger, iteration, Ll1, loss, l1_loss, ema_time, lr,
                                iter_start.elapsed_time(iter_end), testing_iterations, scene, mixgs, (pipe, background),
                                growth_stats)

                if iteration in saving_iterations or iteration in checkpoint_iterations:
                    hash_domain_stats = mixgs.encoder.validate_hash_domain(
                        gaussians.get_xyz.detach(), context=f"Gaussian centers at iteration {iteration}"
                    )
                    print(
                        "Hash domain check: "
                        f"{hash_domain_stats['total'] - hash_domain_stats['outside']}/"
                        f"{hash_domain_stats['total']} centers inside at iteration {iteration}"
                    )

                if (iteration in saving_iterations):
                    print("\n[ITER {}] Saving Gaussians".format(iteration))
                    # log_writer.log_dir
                    scene.save(iteration, log_writer.log_dir)
                    mixgs.save_weights(log_writer.log_dir, iteration)

                if (iteration in refilter_iterations):
                    print("\n[ITER {}] Refiltering Training Data".format(iteration))
                    gs_dataset = GSDataset(scene.getTrainCameras(), scene, dataset, pipe)

                # Optimizer step
                if iteration < opt.iterations:
                    gaussians.optimizer.step()
                    gaussians.update_learning_rate(iteration)
                    mixgs.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)
                    mixgs.optimizer.zero_grad()
                    mixgs.update_learning_rate(iteration)

                if (iteration in checkpoint_iterations):
                    print("\n[ITER {}] Saving Checkpoint".format(iteration))
                    checkpoint_path = os.path.join(scene.model_path, f"chkpnt{iteration}.pth")
                    torch.save(
                        (gaussians.capture(), mixgs.training_state_dict(), iteration),
                        checkpoint_path,
                    )
                    if not os.path.isfile(checkpoint_path) or os.path.getsize(checkpoint_path) == 0:
                        raise RuntimeError(f"Checkpoint save did not produce a valid file: {checkpoint_path}")
                    for checkpoint_name in os.listdir(scene.model_path):
                        if (
                            checkpoint_name.startswith("chkpnt")
                            and checkpoint_name.endswith(".pth")
                            and checkpoint_name not in {"chkpnt49999.pth", os.path.basename(checkpoint_path)}
                        ):
                            old_checkpoint_path = os.path.join(scene.model_path, checkpoint_name)
                            if os.path.isfile(old_checkpoint_path):
                                os.remove(old_checkpoint_path)

            iteration += 1
            if should_stop_before_iteration(iteration, opt.iterations):
                break


def prepare_output_and_logger(args):
    if not args.model_path:
        config_name = os.path.splitext(os.path.basename(args.config))[0]
        # time_stamp = time.strftime("%Y%m%d%H%M%S", time.localtime(time.time()))
        args.model_path = os.path.join("./output/", config_name)
        if args.block_id >= 0:
            if args.block_id < args.block_dim[0] * args.block_dim[1] * args.block_dim[2]:
                args.model_path = f"{args.model_path}/cells/cell{args.block_id}"
                if args.logger_config is not None:
                    args.logger_config['name'] = f"{args.logger_config['name']}_cell{args.block_id}"
            else:
                raise ValueError("Invalid block_id: {}".format(args.block_id))

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # build logger
    log_writer = None
    image_logger = None
    logger_args = {
        "save_dir": args.model_path
    }
    if args.logger_config is None or args.logger_config['logger'] == "tensorboard":
        log_writer = TensorBoardLogger(**logger_args)
        image_logger = tensorboard_log_image
    elif args.logger_config['logger'] == "wandb":
        logger_args.update(name=args.logger_config['name'])
        logger_args.update(project=args.logger_config['project'])
        log_writer = WandbLogger(**logger_args)
        image_logger = wandb_log_image
    else:
        raise ValueError("Unknown logger: {}".format(args.logger_config['logger']))

    return log_writer, image_logger


def training_report(dataset, log_writer, image_logger, iteration, Ll1, loss, l1_loss, ema_time, lr, elapsed,
                    testing_iterations, scene: LargeScene, mixgs, renderArgs, growth_stats=None):
    if log_writer:
        metrics_to_log = {
            "train_loss_patches/l1_loss": Ll1.item(),
            "train_loss_patches/total_loss": loss.item(),
            "train_time/render": ema_time["render"],
            "train_time/loss": ema_time["loss"],
            "train_time/densify": ema_time["densify"],
            "train_time/num_points": ema_time["num_points"],
            "train_time/mean_grad": ema_time["mean_grad"],
            "iter_time": elapsed,
        }
        for key, value in lr.items():
            metrics_to_log["trainer/" + key] = value
        if growth_stats is not None:
            for key, value in growth_stats.items():
                metrics_to_log["growth/" + key] = value
        log_writer.log_metrics(metrics_to_log, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssims_test = 0.0
                lpips_test = 0.0
                gs1_scale_batches = []
                for idx, camera in enumerate(config['cameras']):
                    viewpoint_cam = loadCam(dataset, id, camera, 1)
                    viewpoint = {
                        "FoVx": viewpoint_cam.FoVx,
                        "FoVy": viewpoint_cam.FoVy,
                        "image_name": viewpoint_cam.image_name,
                        "image_height": viewpoint_cam.image_height,
                        "image_width": viewpoint_cam.image_width,
                        "camera_center": viewpoint_cam.camera_center,
                        "world_view_transform": viewpoint_cam.world_view_transform,
                        "full_proj_transform": viewpoint_cam.full_proj_transform,
                    }
                    org_img = viewpoint_cam.original_image

                    vis_mask = prefilter_voxel(viewpoint, scene.gaussians, *renderArgs)
                    visible_global_ids = torch.nonzero(vis_mask, as_tuple=False).squeeze(1)

                    hash_input = [scene.gaussians.get_xyz[vis_mask].detach(), scene.gaussians.get_scaling[vis_mask].detach(),
                                  scene.gaussians.get_rotation[vis_mask].detach()]
                    gs2_visible_mask = mixgs.growth_manager.grown_mask[visible_global_ids]
                    fine_visible_mask = mixgs.growth_manager.fine_mask[visible_global_ids]
                    gs2_activation = mixgs.gs2_activation(visible_global_ids[gs2_visible_mask], iteration)
                    decoded_data = mixgs.step(
                        hash_input,
                        viewpoint['world_view_transform'][-1, :-1],
                        visible_global_ids=visible_global_ids,
                        gs2_visible_mask=gs2_visible_mask,
                        gs2_activation=gs2_activation,
                        fine_visible_mask=fine_visible_mask,
                    )
                    if config['name'] == 'test':
                        gs1_scale_batches.append(decoded_data["d_scaling"].detach().cpu())

                    render_pkg = render_mix(viewpoint, scene.gaussians, *renderArgs, vis_mask, decoded_data)

                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    gt_image = torch.clamp(org_img.to("cuda"), 0.0, 1.0)

                    if log_writer and (idx < 5):
                        grid = torchvision.utils.make_grid(torch.concat([image, gt_image], dim=-1))
                        image_logger(
                            log_writer=log_writer,
                            tag=config['name'] + "_view_{}".format(viewpoint["image_name"]),
                            image_tensor=grid,
                            step=iteration,
                        )
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssims_test += ssim(image, gt_image).mean().double()
                    lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssims_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])

                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {} LPIPS {}".format(iteration, config['name'], l1_test, psnr_test, ssims_test, lpips_test))
                if config['name'] == 'test' and gs1_scale_batches:
                    scale_diagnostics = summarize_scale_tensor(
                        torch.cat(gs1_scale_batches, dim=0),
                        scale_min=renderArgs[0].scale_min,
                    )
                    scale_event = {
                        "event": "gs1_scale_diagnostics",
                        "entry_point": "train_validation",
                        "run_id": dataset.model_path,
                        "iteration": iteration,
                        "split": "test",
                        "view_weighted": True,
                        **scale_diagnostics,
                    }
                    print(json.dumps(scale_event, sort_keys=True))
                    if log_writer:
                        log_writer.log_metrics(
                            {
                                "diagnostics/gs1_raw_nonpositive_axis_fraction": scale_diagnostics[
                                    "raw_nonpositive_axis_fraction"
                                ],
                                "diagnostics/gs1_raw_any_nonpositive_fraction": scale_diagnostics[
                                    "raw_any_nonpositive_gaussian_fraction"
                                ],
                                "diagnostics/gs1_rendered_floor_axis_fraction": scale_diagnostics[
                                    "rendered_floor_axis_fraction"
                                ],
                                "diagnostics/gs1_raw_axis_p50": scale_diagnostics["raw_axis_p50"],
                                "diagnostics/gs1_rendered_axis_p50": scale_diagnostics[
                                    "rendered_axis_p50"
                                ],
                                "diagnostics/gs1_rendered_geomean_p50": scale_diagnostics[
                                    "rendered_geomean_p50"
                                ],
                            },
                            iteration,
                        )
                if log_writer:
                    metrics_to_log = {
                        config['name'] + '/loss_viewpoint/l1_loss': l1_test,
                        config['name'] + '/loss_viewpoint/psnr': psnr_test,
                        config['name'] + '/loss_viewpoint/ssim': ssims_test,
                        config['name'] + '/loss_viewpoint/lpips': lpips_test,
                    }
                    log_writer.log_metrics(metrics_to_log, iteration)

        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--config', type=str, help='train config file path')
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6007)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--block_id', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)

    parser.add_argument("--test_iterations", nargs="+", type=int, default=[200_000, 250_000, 300_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[200_000, 250_000, 300_000])

    parser.add_argument("--refilter_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--max_cache_num", type=int, default=32)
    parser.add_argument("--diagnostic_interval", type=int, default=0)
    args = parser.parse_args(sys.argv[1:])
    with open(args.config) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
        lp, op, pp = parse_cfg(cfg, args)
        args.save_iterations.append(op.iterations)

    print("Optimizing " + lp.model_path)

    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, [11264, 65535])

    safe_state(args.quiet)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp, op, pp, args.test_iterations, args.save_iterations, args.refilter_iterations,
             args.checkpoint_iterations, args.start_checkpoint, args.max_cache_num,
             args.diagnostic_interval, args.debug_from)

    # All done
    print("\nTraining complete.")
