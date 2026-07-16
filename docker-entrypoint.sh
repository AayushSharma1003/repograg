#!/bin/bash
set -e
if [ ! -f /app/indexes/repograg.db ]; then
    echo "Building repograg index..."
    python3 -m repograg.cli index . --db /app/indexes/repograg.db
fi
if [ ! -f /app/indexes/express.db ]; then
    echo "Building express index..."
    python3 -m repograg.cli index /app/showcase_repos/express \
        --db /app/indexes/express.db
fi
exec uvicorn repograg.server:app --host 0.0.0.0 --port 7860
