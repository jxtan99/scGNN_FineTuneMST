import torch
import torch.nn as nn

# ===== Simplified loss function =====
def loss_function_graph(recon_x, x):
    """Basic reconstruction loss (MSE)."""
    loss = nn.MSELoss()(recon_x, x)
    return loss


# ===== Simplified train() function =====
def train(epoch, model, train_loader, optimizer, device, EMFlag=False):
    """
    Training function for both Feature AE and Cluster AE.
    EMFlag: whether training inside EM loop (just prints differently).
    """
    model.train()
    train_loss = 0
    all_recon, all_data, all_z = [], [], []

    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()

        # Forward pass (AE only)
        recon_batch, z = model(data)

        # Compute loss
        loss = loss_function_graph(recon_batch, data)

        # Backward + optimize
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        # Collect outputs
        all_recon.append(recon_batch.detach())
        all_data.append(data.detach())
        all_z.append(z.detach())

        if batch_idx % 10 == 0:
            print(f"[{'EM' if EMFlag else 'Pretrain'}] Epoch {epoch} "
                  f"[{batch_idx * len(data)}/{len(train_loader.dataset)}] "
                  f"Loss: {loss.item():.6f}")

    recon_all = torch.cat(all_recon, dim=0)
    data_all = torch.cat(all_data, dim=0)
    z_all = torch.cat(all_z, dim=0)

    print(f"====> Epoch {epoch} Average loss: {train_loss / len(train_loader.dataset):.4f}")
    return recon_all, data_all, z_all
