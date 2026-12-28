"""Training objectives and their matching samplers for conditional and unconditional generators."""
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .designer import grid
from .network import image_tensor, schedule


def phase(p, step):
    if p["vae_steps"] and step <= p["vae_steps"]:
        return "vae"
    if p["vae"] and not p["vae_steps"] and not p["freeze_vae"]:
        return "joint"
    return "generator"


def objective(net, p, step, clean, captions, generator, alpha, *, training):
    """Epsilon prediction or straight-line flow. Latents are detached from denoising gradients."""
    device, count = clean.device, clean.shape[0]
    stage = phase(p, step)
    metrics = {}
    total = clean.new_zeros(())
    if net.vae is not None:
        with torch.set_grad_enabled(training and stage in ("vae", "joint")):
            mean, log_var = net.vae.encode(clean)
            latent = mean + torch.exp(.5*log_var) * torch.randn(
                mean.shape, generator=generator, device=device)
            if stage != "generator":
                reconstruction = net.vae.decode(latent)
                rec = F.mse_loss(reconstruction.float(), clean)
                kl = .5 * (mean.square() + log_var.exp() - log_var - 1).mean()
                metrics.update(reconstruction_loss=rec.detach(), kl_loss=kl.detach())
                total = rec * p["vae_weight"] + kl * p["vae_kl"]
            if stage == "vae":
                return total, metrics
        clean = latent.detach()
    if training and net.text is not None and p["caption_dropout"]:
        keep = (torch.rand(count, device=device, generator=generator) >= p["caption_dropout"]).tolist()
        captions = [s if present else "" for s, present in zip(captions, keep)]
    text = net.condition(captions, device)
    noise = torch.randn(clean.shape, device=device, generator=generator)
    if p["objective"] == "flow":
        t = torch.rand(count, device=device, generator=generator)
        noisy = torch.lerp(clean, noise, t[:, None, None, None])
        target = noise - clean
    else:
        indices = torch.randint(0, 1000, (count,), device=device, generator=generator)
        t = (indices.float() + 1) / 1000
        a = alpha[indices][:, None, None, None]
        noisy = a.sqrt() * clean + (1-a).sqrt() * noise
        target = noise
    estimate = net(noisy, t, text)
    generator_loss = F.mse_loss(estimate.float(), target)
    metrics["generator_loss"] = generator_loss.detach()
    return total + generator_loss, metrics


def draw(model, cfg, p, source, mask, on_step):
    w, h, channels = grid(cfg)
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(p["seed"])
    noise = torch.randn((1, channels, h, w), generator=rng, device=device)
    condition = model.condition([p["negative"], p["prompt"]], device)
    t0 = p["strength"] if source is not None else 1.0
    original = region = None
    if source is not None:
        original = image_tensor(source, cfg).unsqueeze(0).to(device)
        if model.vae:
            original = model.vae.encode(original)[0]
    if mask is not None:
        small = mask.resize((w, h), Image.Resampling.BOX)
        region = torch.from_numpy(np.array(small)).to(device).float().div_(255).view(1, 1, h, w)

    def predict(x, t):
        if condition is None:
            return model(x, x.new_full((1,), t), None)
        values = model(x.expand(2, -1, -1, -1), x.new_full((2,), t), condition)
        prior, requested = values.chunk(2)
        return prior + p["guidance"] * (requested - prior)

    if cfg["objective"] == "flow":
        steps = p["steps"]
        x = noise if source is None else torch.lerp(original, noise, t0)
        dt = -t0/steps
        for i in range(steps):
            t = t0 + i*dt
            velocity = predict(x, t)
            if p["algorithm"] == "heun":
                second = predict(x + dt*velocity, max(0, t+dt))
                velocity = (velocity+second)*.5
            x = x + dt*velocity
            if region is not None:
                x = torch.lerp(torch.lerp(original, noise, max(0, t+dt)), x, region)
            if on_step:
                on_step(i+1, steps)
    else:
        alpha = schedule(cfg, device)
        start = max(0, round(t0*1000)-1)
        steps = min(p["steps"], start+1)
        times = torch.linspace(start, 0, steps).round().long().tolist() + [-1]
        x = noise if source is None else alpha[start].sqrt()*original + (1-alpha[start]).sqrt()*noise
        for i, (now, after) in enumerate(zip(times, times[1:]), 1):
            a = alpha[now]
            b = alpha[after] if after >= 0 else alpha.new_ones(())
            eps = predict(x, (now+1)/1000)
            clean = (x - (1-a).sqrt()*eps) / a.sqrt()
            bound = 6 if model.vae else 1
            clean = clean.clamp(-bound, bound)
            ancestral = p["algorithm"] == "ancestral" and after >= 0
            variance = (1-b) / (1-a) * (1-a/b) if ancestral else 0
            x = b.sqrt()*clean + (1-b-variance).clamp_min(0).sqrt()*eps
            if ancestral:
                x = x + variance.clamp_min(0).sqrt()*torch.randn(x.shape, device=device, generator=rng)
            if region is not None:
                x = torch.lerp(b.sqrt()*original + (1-b).sqrt()*noise, x, region)
            if on_step:
                on_step(i, steps)
    return model.vae.decode(x) if model.vae else x
