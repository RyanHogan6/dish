import torch

from src.vae import ConvVAE, vae_loss


def test_vae_shapes_and_loss():
    model = ConvVAE(latent_dim=64)
    images = torch.rand(4, 3, 64, 64)
    recon, mu, logvar = model(images)
    assert recon.shape == images.shape
    assert mu.shape == (4, 64)
    assert logvar.shape == (4, 64)
    loss, recon_term, kl = vae_loss(recon, images, mu, logvar, beta=0.5)
    assert torch.isfinite(loss)
    assert float(recon_term) >= 0.0
    assert float(kl) >= -1e-5
