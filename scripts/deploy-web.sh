#!/bin/bash
# Deploy PopGen Web Frontend to CapRover
# Usage: ./scripts/deploy-web.sh

set -e

echo "Deploying PopGen Web to CapRover..."

caprover deploy \
  --appName popgen-web \
  --default \
  --branch main \
  --dockerfile web/Dockerfile

echo "Web deployment complete!"
