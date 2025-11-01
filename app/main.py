import io
import os
import torch
import matplotlib
matplotlib.use("Agg")  # ✅ Prevent MacOS GUI crash (no window backend)
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse, HTMLResponse, Response
import base64

# ---- helper imports ----
from helper_lib.model import Generator, Discriminator
from helper_lib.checkpoints_gan import save_gan_checkpoint, load_gan_checkpoint

# -------------------------------------------------
# ⚙️ FastAPI App Setup
# -------------------------------------------------
app = FastAPI(title="MNIST GAN Demo")

device = torch.device(
    "mps" if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else "cpu"
)
print(f"🧩 Using device: {device}")

# -------------------------------------------------
# ⚙️ Model + Checkpoint setup
# -------------------------------------------------
z_dim = 100
checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)
gan_ckpt = os.path.join(checkpoint_dir, "gan_epoch_005.pth")

gen = Generator(z_dim=z_dim).to(device)
disc = Discriminator().to(device)

# -------------------------------------------------
# 📚 Dataset (MNIST)
# -------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=not os.path.exists("./data/MNIST"),
    transform=transform
)
loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

# -------------------------------------------------
# 🧠 Load existing checkpoint or train new GAN
# -------------------------------------------------
checkpoint_found = os.path.exists(gan_ckpt) and os.path.getsize(gan_ckpt) > 0

if checkpoint_found:
    print(f"✅ Found GAN checkpoint — loading from {gan_ckpt}")
    opt_gen = torch.optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.999))

    try:
        epoch, loss_g, loss_d = load_gan_checkpoint(
            gen, disc, opt_gen, opt_disc, gan_ckpt, device=device
        )
        gen.eval()
        disc.eval()
        print(f"✅ Loaded checkpoint at epoch {epoch} | G_loss={loss_g:.4f}, D_loss={loss_d:.4f}")
    except Exception as e:
        print(f"⚠️ Failed to load checkpoint ({e}). Retraining from scratch...")
        checkpoint_found = False
else:
    print("⚙️ No valid checkpoint found — starting GAN training...")
    checkpoint_found = False

# -------------------------------------------------
# 🏋️ Train GAN if no checkpoint found
# -------------------------------------------------
if not checkpoint_found:
    opt_gen = torch.optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.999))
    criterion = torch.nn.BCELoss()

    epochs = 5
    for epoch in range(epochs):
        for imgs, _ in loader:
            imgs = imgs.to(device)
            b = imgs.size(0)
            real_labels = torch.ones(b, 1, device=device)
            fake_labels = torch.zeros(b, 1, device=device)

            # ---- Train Discriminator ----
            noise = torch.randn(b, z_dim, device=device)
            fake_imgs = gen(noise).detach()
            real_out = disc(imgs)
            fake_out = disc(fake_imgs)
            loss_d_real = criterion(real_out, real_labels)
            loss_d_fake = criterion(fake_out, fake_labels)
            loss_d = (loss_d_real + loss_d_fake) / 2

            opt_disc.zero_grad()
            loss_d.backward()
            opt_disc.step()

            # ---- Train Generator ----
            noise = torch.randn(b, z_dim, device=device)
            gen_imgs = gen(noise)
            output = disc(gen_imgs)
            loss_g = criterion(output, real_labels)

            opt_gen.zero_grad()
            loss_g.backward()
            opt_gen.step()

        print(f"Epoch [{epoch+1}/{epochs}] | D_loss: {loss_d:.4f} | G_loss: {loss_g:.4f}")

        # ✅ Save checkpoint inside /checkpoints/
        save_gan_checkpoint(
            generator=gen,
            critic=disc,
            opt_gen=opt_gen,
            opt_critic=opt_disc,
            epoch=epoch + 1,
            loss_gen=loss_g.item(),
            loss_critic=loss_d.item(),
            checkpoint_dir=checkpoint_dir
        )

    print(f"✅ Training complete! Checkpoints saved in: {checkpoint_dir}/")

# -------------------------------------------------
# 🌐 FastAPI Routes
# -------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <body style='text-align:center; font-family:sans-serif; background:#fafafa'>
        <h1>🎨 MNIST GAN Generator</h1>
        <p>Click below to generate new handwritten digits.</p>
        <button onclick="generate()">🧠 Generate</button>
        <div id="out"></div>
        <script>
        async function generate(){
            document.getElementById("out").innerHTML="Generating...";
            const res = await fetch('/generate?num_samples=16');
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            document.getElementById("out").innerHTML =
                `<img src='${url}' style='max-width:90%; border-radius:10px;'>`;
        }
        </script>
    </body>
    </html>
    """
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    blank = base64.b64decode(
        "AAABAAEAEBAAAAAAIABoBAAAFgAAACgAAAAQAAAAIAAAAAEAGAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
    )
    return Response(blank, media_type="image/x-icon")

@app.get("/generate")
def generate(num_samples: int = Query(16, ge=1, le=64)):
    gen.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, z_dim, device=device)
        fake = gen(z).cpu()
        grid = make_grid(fake, nrow=4, normalize=True)

    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
    buf = io.BytesIO()
    plt.savefig(buf, format="jpeg", bbox_inches="tight", pad_inches=0)
    plt.close()
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/jpeg")
