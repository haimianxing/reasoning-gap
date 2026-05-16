#!/bin/bash
# Monitor Gemma-2 experiment and auto-update heatmap when complete

EXPERIMENT_PID=$(pgrep -f "run_gemma2_experiment.py" | head -1)
echo "Monitoring Gemma-2 experiment PID: $EXPERIMENT_PID"

# Wait for experiment to complete
while ps -p $EXPERIMENT_PID > /dev/null 2>&1; do
    echo "[$(date +%H:%M:%S)] Experiment running... (PID: $EXPERIMENT_PID)"
    sleep 30
done

echo "[$(date +%H:%M:%S)] Experiment completed!"

# Check if results file exists
if [ -f "gemma2_supplement_results.json" ]; then
    echo "Results found! Extracting WL-Gap values..."

    # Extract and display results
    python3 -c "
import json
with open('gemma2_supplement_results.json') as f:
    data = json.load(f)
    wl_gaps = data['wl_gaps']
    print('\\nGemma-2 WL-Gap Results (N=50 pilot):')
    print('-'*50)
    for lang, gap in sorted(wl_gaps.items()):
        print(f'{lang:<8} {gap:+7.1f}pp')
    "

    echo ""
    echo "✅ Ready to update gen_figure_heatmap.py with these values!"
    echo ""
    echo "To manually update, add these values to the Gemma-2 column:"
    python3 -c "
import json
with open('gemma2_supplement_results.json') as f:
    data = json.load(f)
    wl_gaps = data['wl_gaps']
    for lang, gap in sorted(wl_gaps.items()):
        print(f'    # {lang}: {gap:+.1f},')
    "
else
    echo "⚠️  Results file not found. Check for errors in experiment output."
fi
