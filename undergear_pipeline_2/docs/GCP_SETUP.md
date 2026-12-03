# GCP setup

Commands marked **[PC]** run where `gcloud` is logged in (your computer or Cloud Shell). **[VM]** runs on the instance.
Replace `ZONE`, and check current prices first: a GPU VM costs money for as long as it runs.

## 1. Quota and zone [PC]
You need GPU quota in the region (Console: IAM & Admin > Quotas, search for `GPUS`). List zones that offer the GPU:

```bash
gcloud compute accelerator-types list --filter="name=nvidia-l4"    # or nvidia-tesla-t4
```

## 2. Create the data disk and the VM [PC]
The data disk holds video, weights, caches and results. It survives deletion of the VM.

```bash
export ZONE=asia-south1-a      # any zone from step 1
gcloud compute disks create undergear-data --size=200GB --type=pd-balanced --zone=$ZONE

gcloud compute instances create undergear-gpu --zone=$ZONE \
  --machine-type=g2-standard-8 --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size=60GB \
  --disk=name=undergear-data,device-name=undergear-data,mode=rw,auto-delete=no
```

- `g2-standard-8` includes one L4. For a T4, use `--machine-type=n1-standard-8 --accelerator=type=nvidia-tesla-t4,count=1`.
- Cheaper but interruptible: add `--provisioning-model=SPOT --instance-termination-action=STOP`. The pipeline resumes.

## 3. NVIDIA driver [VM]
Connect with `gcloud compute ssh undergear-gpu --zone=$ZONE`, then use Google's installer:

```bash
curl -L https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz -o cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver
nvidia-smi
```

The installer may reboot the VM. Reconnect and run the same install command again until `nvidia-smi` shows the GPU.
If the installer has changed, follow Google's page "Install GPU drivers" for Compute Engine.

## 4. Mount the data disk [VM]
```bash
DISK=/dev/disk/by-id/google-undergear-data
sudo blkid $DISK || echo "disk is blank"
```

**Only if it says "disk is blank"** (formatting erases everything on the disk):

```bash
sudo mkfs.ext4 -m 0 $DISK
```

Then:

```bash
sudo mkdir -p /mnt/undergear
echo "$DISK /mnt/undergear ext4 discard,defaults,nofail 0 2" | sudo tee -a /etc/fstab
sudo mount /mnt/undergear && sudo chown $USER /mnt/undergear
df -h /mnt/undergear
```

## 5. Get the code [VM]
```bash
sudo apt-get update && sudo apt-get install -y git
cd /mnt/undergear
git clone https://github.com/AjayKhatik-s2/UNDER-GEAR.git
mkdir -p input weights
```

## 6. Upload the checkpoint and the video [PC]
They are deliberately not in Git. The config expects the checkpoint at `/mnt/undergear/weights/weights_wheel.pt`.

```bash
gcloud compute scp weights_wheel.pt undergear-gpu:/mnt/undergear/weights/weights_wheel.pt --zone=$ZONE
gcloud compute scp /path/to/train.mov undergear-gpu:/mnt/undergear/input/train.mov --zone=$ZONE
```

Check on the VM that the checkpoint arrived intact:

```bash
echo "2d4a36836a00e69d5dfcb4f6e0e99a96d78ea3bc6cf288bb66ba8bd765e4395a  /mnt/undergear/weights/weights_wheel.pt" | sha256sum -c
```

## 7. Install [VM]
```bash
cd /mnt/undergear/UNDER-GEAR/undergear_pipeline_2
bash scripts/setup_gcp.sh /mnt/undergear
source /mnt/undergear/env.sh
```

Continue with [GCP_CHECKLIST.md](GCP_CHECKLIST.md).

## 8. Get the results [PC]
```bash
gcloud compute scp --recurse undergear-gpu:/mnt/undergear/output/TRAIN_001 ./TRAIN_001 --zone=$ZONE
```

This includes `intermediate/`. To leave it out, copy to a bucket from the VM instead:
`bash scripts/sync_to_gcs.sh TRAIN_001 gs://YOUR_BUCKET/undergear` (the VM's service account needs write access).

## 9. Stop paying [PC]
```bash
gcloud compute instances stop undergear-gpu --zone=$ZONE      # disks still cost a little
gcloud compute instances delete undergear-gpu --zone=$ZONE    # the undergear-data disk is kept
```

## Problems
| Message | What to do |
|---|---|
| `CUDA is not available and CPU fallback is off` | Run `nvidia-smi`. If it works, reinstall with `scripts/setup_gcp.sh` to get the CUDA build of PyTorch |
| `the model does not hold exactly the checkpoint's weights` | The installed `rfdetr` version and the checkpoint disagree. Keep the full message; try the rfdetr version used for training. Do not disable the check |
| `GPU out of memory; batch size reduced` | Harmless; set that batch size in `config/gcp_gpu.yaml` |
| `h264_nvenc is not usable here` | Harmless; `libx264` is used instead |
| `package versions differ` | Run `scripts/setup_gcp.sh` again in the same environment |
| `BLOCKED: stage ... must be PASS first` | Finish or review the named stage; gates are intended |
| `holds results of another video` | Pass a new `--train-id` |
