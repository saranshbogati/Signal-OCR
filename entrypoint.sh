#!/bin/bash

# If no arguments or first arg is an extractor flag, run the extractor
if [ $# -eq 0 ] || [[ "$1" == --* ]]; then
    echo "🔄 Extracting messages from screenshots using improved extractor..."
    python improved_signal_extractor.py "$@"
    echo "✅ Extraction complete! Check /app/output/extracted_data.json and /app/output/debug/ for debug images"
else
    # Otherwise, execute the command as-is (for debugging)
    exec "$@"
fi