#!/bin/bash
# Deploy PopGen API to CapRover
# Usage: ./scripts/deploy-api.sh

set -e

echo "Deploying PopGen API to CapRover..."

caprover deploy \
  --appName popgen-api \
  --default \
  --branch main \
  --dockerfile Dockerfile.api

echo "API deployment complete!"
