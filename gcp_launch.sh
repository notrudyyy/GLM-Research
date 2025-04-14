#!/bin/bash

gcloud compute instances create glm-explainability \
    --project=plasma-climber-447817-c7 \
    --zone=us-central1-c \
    --machine-type=g2-standard-24 \
    --network-interface=network-tier=PREMIUM,stack-type=IPV4_ONLY,subnet=default \
    --can-ip-forward \
    --maintenance-policy=TERMINATE \
    --provisioning-model=STANDARD \
    --service-account=717888174469-compute@developer.gserviceaccount.com \
    --scopes=https://www.googleapis.com/auth/devstorage.read_only,https://www.googleapis.com/auth/logging.write,https://www.googleapis.com/auth/monitoring.write,https://www.googleapis.com/auth/service.management.readonly,https://www.googleapis.com/auth/servicecontrol,https://www.googleapis.com/auth/trace.append \
    --accelerator=count=2,type=nvidia-l4 \
    --tags=http-server,https-server \
    --create-disk=auto-delete=yes,boot=yes,device-name=glm-explainability,image=projects/ml-images/global/images/c0-deeplearning-common-cu124-v20250327-debian-11-py310-conda,mode=rw,size=100,type=pd-balanced \
    --no-shielded-secure-boot \
    --shielded-vtpm \
    --shielded-integrity-monitoring \
    --labels=goog-ec-src=vm_add-gcloud \
    --reservation-affinity=any \
    --metadata-from-file=startup-script=./gcp_startup.sh