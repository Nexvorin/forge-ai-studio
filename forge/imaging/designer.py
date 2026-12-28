"""Shape algebra for the configurable backbones. Safe to run in the control process."""
from dataclasses import dataclass

UNET = "forge-unet-v1"
DIT = "forge-dit-v1"
CUSTOM = (UNET, DIT)
TOKEN_BRIDGE = "tokens"
TOKEN_DEFAULTS = {"cross_heads": 4, "cross_full": True}
# Tensor dimensions, file addressing and the shared image decoder, not a local GPU profile.
INT = (1 << 31) - 1
IMAGE_SIDE = 16_384
IMAGE_PIXELS = 24_000_000
MODEL_DEFAULTS = {
    "objective": "diffusion", "depth": 2, "levels": 2, "heads": 4, "patch": 4, "mlp_ratio": 4,
    "text_encoder": "transformer", "text_width": 32, "text_heads": 4, "text_depth": 2, "context": 96,
    "bridge": "projection", "bridge_width": 64, "bridge_grid": 4, "encoder": None,
    "vae": False, "latent_channels": 4, "vae_width": 16, "vae_levels": 2, "vae_depth": 1,
}
DESIGN_KEYS = ("architecture", "width", "height", "hidden", *MODEL_DEFAULTS)
OPT_DEFAULTS = {
    "vae_steps": 0, "vae_weight": 1.0, "vae_kl": 0.0001, "caption_dropout": .12, "freeze_text": False,
    "freeze_vae": False, "validation_percent": 10, "validation_examples": 32, "sample_steps": 12,
    "backbone_mode": "all", "freeze_bridge": False, "lr_text": None, "lr_bridge": None, "lr_vae": None,
    "encoder_id": None, "encoder_sha256": None, "snapshot_step": 0,
}
TEXT_KEYS = ("text_encoder", "text_width", "text_heads", "text_depth", "context",
             "bridge", "bridge_width", "bridge_grid", "encoder")


def extra_keys(config):
    # Keep both the schema and the resume fingerprint of earlier v1 bundles intact.
    return tuple(TOKEN_DEFAULTS) if config.get("bridge") == TOKEN_BRIDGE else ()


def design(params):
    return {k: params[k] for k in DESIGN_KEYS + extra_keys(params)}


def validate(config):
    from .settings import bounded, require
    require(isinstance(config, dict) and config.keys() == set(DESIGN_KEYS + extra_keys(config))
            and config["architecture"] in CUSTOM)
    cfg = dict(config)
    w, h = (bounded(cfg[k], 8, IMAGE_SIDE) for k in ("width", "height"))
    require(w*h <= IMAGE_PIXELS, "Размер превышает 24 мегапикселя. Уменьшите одну из сторон.")
    require(cfg["objective"] in ("diffusion", "flow"))
    require(cfg["text_encoder"] in ("none", "hash", "transformer", "external") and type(cfg["vae"]) is bool)
    require(cfg["bridge"] in ("projection", "attention", TOKEN_BRIDGE))
    if cfg["text_encoder"] == "external":
        from .encoders import validate_encoder
        cfg["encoder"] = validate_encoder(cfg["encoder"])
    else:
        require(cfg["encoder"] is None)
    for k in ("depth", "levels", "patch", "mlp_ratio", "text_heads", "text_depth", "context",
              "latent_channels", "vae_levels", "vae_depth", "bridge_width", "bridge_grid"):
        bounded(cfg[k], 1, INT)
    bounded(cfg["vae_width"], 2, INT)
    bounded(cfg["heads"], 0 if cfg["architecture"] == UNET else 1, INT)
    if cfg["bridge"] == TOKEN_BRIDGE:
        require(cfg["text_encoder"] in ("transformer", "external"),
                "Для потокенного внимания выберите Transformer или локальный энкодер.")
        require(not cfg["bridge_width"] % bounded(cfg["cross_heads"], 1, INT),
                "Ширина моста должна делиться на число голов потокенного внимания.")
        require(type(cfg["cross_full"]) is bool and (cfg["cross_full"] or cfg["architecture"] == UNET
                and cfg["levels"] > 1), "Отключить внимание на полной сетке можно в многоуровневой U-Net.")
    hidden = bounded(cfg["hidden"], 4, INT)
    require(hidden % 4 == 0, "Ширина сети должна делиться на четыре для позиционного кодирования.")
    tw = bounded(cfg["text_width"], 4, INT)
    if cfg["text_encoder"] == "transformer":
        require(not tw % 2 and not tw % cfg["text_heads"],
                "Ширина текста должна быть чётной и делиться на число голов текстового энкодера.")
    if cfg["vae"]:
        require(cfg["vae_levels"] < min(w, h).bit_length(),
                "Слишком много уровней VAE для выбранного разрешения.")
        scale = 2 ** cfg["vae_levels"]
        require(w % scale == 0 and h % scale == 0, "Стороны должны делиться на коэффициент сжатия VAE.")
        w, h = w // scale, h // scale
    if cfg["architecture"] == UNET:
        require(cfg["levels"] <= min(w, h).bit_length(),
                "Слишком много уровней U-Net для выбранного разрешения.")
        scale = 2 ** (cfg["levels"] - 1)
        require(not w % scale and not h % scale, "Сетка U-Net должна делиться на шаг всех уменьшений.")
        require(not cfg["heads"] or hidden * scale % cfg["heads"] == 0,
                "Ширина центрального блока U-Net должна делиться на число голов внимания.")
    else:
        require(not w % cfg["patch"] and not h % cfg["patch"],
                "Размер обеих сторон сетки DiT должен делиться на сторону патча.")
        require(hidden % cfg["heads"] == 0, "Ширина DiT должна делиться на число голов внимания.")
    shape = geometry(cfg)
    # Bound input complexity before constructing modules, including hostile manifests.
    # An optimizer checkpoint holds up to four safetensors entries per parameter tensor.
    require(shape.tensors <= 131072 and shape.parameters < (1 << 61),
            "Размер модели превышает диапазон файлов весов или бюджета метаданных Safetensors.")
    return cfg


def validate_options(p, config):
    from .settings import bounded, require
    for k in ("freeze_text", "freeze_vae", "freeze_bridge"):
        require(type(p[k]) is bool)
    require(p["backbone_mode"] in ("all", "head", "frozen"))
    for k in ("lr_text", "lr_bridge", "lr_vae"):
        if p[k] is not None:
            bounded(p[k], 1e-10, 1, real=True)
    bounded(p["snapshot_step"], 0, p["steps"]-1)
    bounded(p["caption_dropout"], 0, .99, real=True)
    bounded(p["vae_weight"], 1e-8, 1e4, real=True)
    bounded(p["vae_kl"], 0, 1e4, real=True)
    bounded(p["vae_steps"], 0, INT)
    bounded(p["validation_percent"], 0, 50)
    bounded(p["validation_examples"], 1, INT)
    bounded(p["sample_steps"], 1, 1000)
    if config["architecture"] not in CUSTOM:
        p.update(vae_steps=0, freeze_text=False, freeze_vae=False, backbone_mode="all", freeze_bridge=False)
        return
    require(config["text_encoder"] != "transformer" or config["context"] >= 2,
            "Оставьте хотя бы один байт для текста после начального токена.")
    if p["mode"] == "scratch":
        require(not p["freeze_vae"] and not p["freeze_bridge"] and p["backbone_mode"] == "all" and
                (not p["freeze_text"] or config["text_encoder"] == "external"),
                "При обучении с нуля нельзя замораживать случайные веса.")
    if p["mode"] == "condition":
        require(not p["freeze_bridge"], "При добавлении текста оставьте мост обучаемым.")
    if p["mode"] == "lora":
        p.update(vae_steps=0, freeze_vae=True, freeze_text=False, backbone_mode="all", freeze_bridge=False)
    if not config["vae"] or p["freeze_vae"]:
        p["vae_steps"] = 0
    require(p["vae_steps"] < p["steps"], "Оставьте хотя бы один шаг для обучения генератора после VAE.")
    require(not p["snapshot_step"] or p["snapshot_step"] > p["vae_steps"],
            "Промежуточная версия доступна после первых шагов генератора.")
    stats = geometry(config)
    trainable = components(stats, p)
    require(sum(v["total"] for v in trainable.values()) < (1 << 61),
            "Размер модели превышает диапазон файлов весов или бюджета метаданных Safetensors.")
    require(sum(v["trainable"] for k, v in trainable.items() if k != "vae") > 0,
            "Выберите хотя бы один обучаемый компонент генератора.")


def training_config(store, p, base):
    from .settings import require
    from forge.paths import identifier
    if p["mode"] == "condition":
        require(base and base["architecture"] in CUSTOM and base["text_encoder"] == "none",
                "Для добавления текста выберите безусловную модель U-Net или DiT.")
        require(p["text_encoder"] != "none", "Выберите текстовый энкодер для нового моста.")
        base = base | {k: p[k] for k in TEXT_KEYS + extra_keys(p)}
    config = dict(base) if base else design(p)
    external = p["mode"] in ("condition", "scratch") and config["text_encoder"] == "external"
    if external:
        require(p["encoder_id"], "Сначала подключите локальный текстовый энкодер.")
        from .encoders import describe_encoder
        spec = describe_encoder(store, identifier(p["encoder_id"]))
        require(p["encoder_sha256"] == spec["sha256"] and
                (not p.get("encoder") or p["encoder"] == spec),
                "Версия текстового энкодера изменилась. Выберите его заново.")
        config["encoder"] = spec
    else:
        p.update(encoder_id=None, encoder_sha256=None)
        if config["text_encoder"] != "external":
            config["encoder"] = None
    cfg = validate(config)
    p.update(cfg)
    if cfg["text_encoder"] == "none":
        p["prompt"] = ""
    return cfg


def components(shape, p, *, generate=False):
    rows = {
        "backbone": shape.parameters - shape.text - shape.bridge - shape.vae,
        "text": shape.text, "bridge": shape.bridge, "vae": shape.vae,
    }
    active = dict(rows)
    if generate:
        active = {k: 0 for k in rows}
    elif p["mode"] == "lora":
        active = {k: 0 for k in rows}
        active["adapter"] = rows["adapter"] = shape.rank_unit * p["rank"]
    else:
        if p["backbone_mode"] == "head":
            active["backbone"] = shape.head
        if p["backbone_mode"] == "frozen":
            active["backbone"] = 0
        for key in ("text", "bridge", "vae"):
            if p["freeze_" + key]:
                active[key] = 0
    return {key: {"total": value, "trainable": active[key]} for key, value in rows.items()}


def grid(c):
    divisor = 2**c["vae_levels"] if c["vae"] else 1
    return c["width"] // divisor, c["height"] // divisor, c["latent_channels"] if c["vae"] else 3


@dataclass
class Geometry:
    parameters: int = 0
    tensors: int = 0
    rank_unit: int = 0
    text: int = 0
    bridge: int = 0
    head: int = 0
    vae: int = 0
    retained: int = 0
    boundaries: int = 0
    permanent: int = 0
    peak: int = 0
    tokens: int = 0

    def add(self, parameters, tensors=2, *, lora=0, repeat=1):
        self.parameters += parameters * repeat
        self.tensors += tensors * repeat
        self.rank_unit += lora * repeat

    def linear(self, a, b, n=1):
        self.add((a + 1) * b, lora=a+b, repeat=n)

    def conv(self, a, b, kernel=3, n=1):
        self.add((a * kernel**2 + 1) * b, repeat=n)

    def norm(self, d, n=1):
        self.add(2*d, repeat=n)

    def residual(self, pixels, a, b, timestep=0, n=1):
        if not n:
            return
        self.norm(a, n)
        self.conv(a, b, n=n)
        self.norm(b, n)
        self.conv(b, b, n=n)
        if a != b:
            self.conv(a, b, 1, n)
        if timestep:
            self.linear(timestep, b*2, n)
        self.block(6 * pixels * (a+b), pixels * a, n)

    def attention(self, d, heads, length, *, expand=0, n=1):
        self.linear(d, d*3, n)
        self.linear(d, d, n)
        if expand:
            self.linear(d, d*expand, n)
            self.linear(d*expand, d, n)
        # SDPA may fall back to the full attention matrix on an unsupported device.
        self.block(length*d*(13 + 2*expand) + 2*heads*length**2, length*d, n)

    def cross_attention(self, visual, text, width, heads, queries, tokens, n=1):
        self.norm(visual, n)
        self.norm(text, n)
        self.linear(visual, width, n)
        self.linear(text, 2*width, n)
        self.linear(width, visual, n)
        # Account for an unfused SDPA fallback with explicit scores and probabilities.
        storage = queries * (5*visual + 4*width) + tokens * (3*text + 4*width) + 2*heads*queries*tokens
        self.block(storage, queries*visual + tokens*text, n)
        self.tokens = max(self.tokens, queries)

    def block(self, elements, boundary, repeats=1):
        self.retained += elements * repeats
        self.boundaries += boundary * repeats
        self.peak = max(self.peak, elements)

    def activation_bytes(self, checkpointing=False, inference=False):
        if inference:
            return 4 * (self.peak + self.boundaries)
        estimate = self.retained if not checkpointing else self.boundaries + self.peak + self.permanent
        return 4 * (estimate + self.peak)


def geometry(c):
    """Count all learned weights and bound intermediate activations without importing torch."""
    w, h, channels = grid(c)
    d, count, heads = c["hidden"], c["depth"], c["heads"]
    model = Geometry()
    tw = 1024
    tokens = 1
    if c["text_encoder"] == "transformer":
        tw, n = c["text_width"], c["text_depth"]
        model.add(258*tw, 1)
        model.norm(tw, n*2+1)
        tokens = c["context"]
        model.attention(tw, c["text_heads"], tokens, expand=4, n=n)
    if c["text_encoder"] == "external":
        spec = c["encoder"]
        tw, tokens = spec["width"], spec["context"]
        model.add(spec["parameters"], tensors=spec.get("tensors", 0))
        # Recompute is implemented in Forge visual blocks and ByteTransformer.
        # A third-party text model may still retain all its layers during tuning.
        e = spec["config"]
        if spec["kind"] == "forge":
            from forge.ml.config import head_size
            depth, attended, size, inner = e["layers"], e["heads"], head_size(e)*e["heads"], e["ffn"]
        elif spec["kind"] == "t5":
            depth, attended, size, inner = e["num_layers"], e["num_heads"], e["num_heads"]*e["d_kv"], e["d_ff"]
        else:
            depth, attended, size, inner = e["num_hidden_layers"], e["num_attention_heads"], tw, e["intermediate_size"]
        retained = tokens * (8*tw + 6*size + 3*inner) + 2*attended*tokens*tokens
        model.block(retained, tw*tokens, depth)
        model.permanent += (retained - tw*tokens)*depth
    model.text = model.parameters
    if c["bridge"] == TOKEN_BRIDGE:
        args = tw, c["bridge_width"], c["cross_heads"]
        if c["architecture"] == DIT:
            model.cross_attention(d, *args, w*h // c["patch"]**2, tokens, count)
        else:
            for level in range(c["levels"]):
                queries = w*h >> (2*level)
                layers = (2 if level or c["cross_full"] else 0) + int(level == c["levels"] - 1)
                if layers:
                    model.cross_attention(d << level, *args, queries, tokens, layers)
        model.bridge = model.parameters - model.text
    elif c["text_encoder"] != "none":
        bridge = c["bridge_width"]
        if c["bridge"] == "attention":
            model.linear(d, bridge)
            model.linear(tw, bridge)
            factors = min(bridge, max(4, d//4))
            model.linear(bridge, factors * c["bridge_grid"]**2)
            model.linear(factors, d)
            model.block(d * c["bridge_grid"]**2 + d*w*h, bridge)
            model.block(tokens*bridge*4, tokens*tw)
        model.linear(tw, bridge)
        model.linear(bridge, d)
        model.bridge = model.parameters - model.text
    model.linear(d, d, 2)
    if c["architecture"] == UNET:
        model.conv(channels, d)
        for level in range(c["levels"]):
            width = d << level
            area = w*h >> (2*level)
            model.residual(area, width, width, d, 2*count-1)
            model.residual(area, 2*width, width, d)
            if level+1 < c["levels"]:
                model.conv(width, 2*width)
                model.conv(2*width, width)
            else:
                model.residual(area, width, width, d, 2)
                if heads:
                    model.norm(width)
                    model.attention(width, heads, area)
                    model.tokens = max(model.tokens, area)
        start = model.parameters
        model.norm(d)
        model.conv(d, channels)
        model.head = model.parameters - start
    else:
        patch = c["patch"]
        elements = channels*patch**2
        model.tokens = w*h // (patch**2)
        model.conv(channels, d, kernel=patch)
        model.linear(d, d*6, count)
        model.attention(d, heads, model.tokens, expand=c["mlp_ratio"], n=count)
        start = model.parameters
        model.linear(d, d*2)
        model.linear(d, elements)
        model.head = model.parameters - start
    if c["vae"]:
        prior = model.parameters
        v, levels, repeats = c["vae_width"], c["vae_levels"], c["vae_depth"]
        model.conv(3, v)
        for i in range(levels):
            width = v << i
            area = c["width"] * c["height"] >> (2*i)
            model.residual(area, width, width, n=2*repeats)
            model.conv(width, 2*width)
            model.conv(2*width, width)
        model.norm(v << levels)
        model.conv(v << levels, channels*2)
        model.conv(channels, v << levels)
        model.norm(v)
        model.conv(v, 3)
        model.vae = model.parameters - prior
    return model
