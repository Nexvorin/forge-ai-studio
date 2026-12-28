"""An allowlisted, unconditional RGB Diffusers UNet2DModel interchange profile."""
from forge.ml.checkpoints import read_json
from forge.paths import managed

from .settings import BAD_MODEL, DDPM, bounded, require

UNET = {
    "_class_name": "UNet2DModel", "act_fn": "silu", "attention_head_dim": None,
    "center_input_sample": False,
    "down_block_types": ["DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"],
    "downsample_padding": 0, "flip_sin_to_cos": False, "freq_shift": 1,
    "in_channels": 3, "layers_per_block": 2, "mid_block_scale_factor": 1, "norm_eps": 1e-6,
    "out_channels": 3, "sample_size": 32, "time_embedding_type": "positional",
    "up_block_types": ["UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"],
}
DEFAULTS = {
    "mid_block_type": "UNetMidBlock2D", "dropout": 0.0, "time_embedding_dim": None,
    "downsample_type": "conv", "upsample_type": "conv", "attn_norm_num_groups": None,
    "resnet_time_scale_shift": "default", "add_attention": True, "class_embed_type": None,
    "num_class_embeds": None, "num_train_timesteps": None,
}
SCHEDULE = {
    "_class_name": "DDPMScheduler", "beta_start": 0.0001, "beta_end": 0.02,
    "beta_schedule": "linear", "clip_sample": True, "num_train_timesteps": 1000,
    "trained_betas": None, "variance_type": "fixed_large",
}
SCHEDULE_DEFAULTS = {
    "prediction_type": "epsilon", "thresholding": False, "clip_sample_range": 1.0,
    "steps_offset": 0, "rescale_betas_zero_snr": False, "dynamic_thresholding_ratio": 0.995,
    "sample_max_value": 1.0, "timestep_spacing": "leading",
}
UNSUPPORTED = "Поддерживается профиль DDPM CIFAR-10 с моделью UNet2DModel 32 × 32 и линейным расписанием."


def validate_unet(config):
    require(set(config) == {"architecture", "width", "height", "channels", "groups"}
            and config["architecture"] == DDPM and config["width"] == config["height"] == 32, BAD_MODEL)
    channels = bounded(config["channels"], 8, 128)
    groups = bounded(config["groups"], 1, 32)
    require(channels % 8 == 0 and channels % groups == 0, UNSUPPORTED)
    return dict(config)


def _matches(raw, required, optional):
    clean = {k: v for k, v in raw.items() if k not in ("_diffusers_version", "_name_or_path", "_use_default_values")}
    for k, expected in (optional | required).items():
        value = clean.get(k, optional.get(k, object()))
        require(value == expected and isinstance(value, bool) == isinstance(expected, bool), UNSUPPORTED)
    require(not clean.keys() - (required | optional).keys(), UNSUPPORTED)


def from_diffusers(root):
    # Ignore all pipeline scripts, pickle weights, dynamic model indices and unspecified files.
    cfg = read_json(managed(root, "config.json"), 65536)
    schedule = read_json(managed(root, "scheduler_config.json"), 65536)
    widths, groups = cfg.get("block_out_channels"), cfg.get("norm_num_groups")
    require(isinstance(widths, list) and len(widths) == 4, UNSUPPORTED)
    c = bounded(widths[0], 8, 128)
    _matches(cfg, UNET | {"block_out_channels": [c, 2*c, 2*c, 2*c], "norm_num_groups": groups}, DEFAULTS)
    _matches(schedule, SCHEDULE, SCHEDULE_DEFAULTS)
    return validate_unet(dict(architecture=DDPM, channels=c, groups=groups, width=32, height=32))


def canonical_key(name):
    if ".attentions." in name:
        for new, old in [("to_q", "query"), ("to_k", "key"), ("to_v", "value"), ("to_out.0", "proj_attn")]:
            name = name.replace(f".{new}.", f".{old}.")
    return name


def count_unet(config, rank):
    """Count the exact supported layer shapes without loading torch in the controller."""
    c = config["channels"]
    width = [c, 2*c, 2*c, 2*c]
    time = 4*c
    projections = [(c, time), (time, time)]

    def conv(i, o, kernel=3):
        return (i * kernel**2 + 1) * o

    def residual(i, o):
        projections.append((time, o))
        return 2*(i+o) + conv(i, o) + conv(o, o) + (conv(i, o, 1) if i != o else 0)

    def attention(o):
        projections.extend([(o, o)] * 4)
        return 2*o

    parameters = conv(3, c) + 2*c + conv(c, 3)
    current, skips = c, [c]
    for level, output in enumerate(width):
        for _ in range(2):
            parameters += residual(current, output) + (attention(output) if level == 1 else 0)
            skips.append(output)
            current = output
        if level < 3:
            parameters += conv(output, output)
            skips.append(output)
    parameters += residual(current, current) + attention(current) + residual(current, current)
    for level in reversed(range(4)):
        output = width[level]
        for _ in range(3):
            parameters += residual(current + skips.pop(), output) + (attention(output) if level == 1 else 0)
            current = output
        if level:
            parameters += conv(output, output)
    return (parameters + sum((i + 1) * o for i, o in projections),
            sum((i + o) * rank for i, o in projections))
