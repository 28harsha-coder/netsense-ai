# GPU Server Usage

To get access to the GPU server, email the lab engineer with your name, project title and supervisor. You will receive an SSH account. Password login is disabled; send your public SSH key (id_ed25519.pub) with the request.

Connect with `ssh username@gpu-server.lab.local`. Off campus, connect to the lab VPN first. The server is not reachable directly from the internet.

Check which GPUs are free with `nvidia-smi` before starting a job. Always set `CUDA_VISIBLE_DEVICES` to the GPU you were assigned, for example `CUDA_VISIBLE_DEVICES=1 python train.py`, so you do not occupy every card.

Long training jobs must run inside `tmux` or `screen` so they survive a dropped SSH connection. Jobs that use a GPU for more than 48 hours need prior approval.

Store datasets in `/data/<username>`. Home directories have a 50 GB quota. Files in `/scratch` are deleted every Sunday.
