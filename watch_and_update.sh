#!/bin/bash
# Monitor experiment and auto-update Table 11 when complete

EXPERIMENT_PID=$(pgrep -f "run_strategy_cd_experiment.py" | head -1)
echo "Monitoring experiment PID: $EXPERIMENT_PID"

# Wait for experiment to complete
while ps -p $EXPERIMENT_PID > /dev/null 2>&1; do
    echo "[$(date +%H:%M:%S)] Experiment running... (PID: $EXPERIMENT_PID)"
    sleep 60
done

echo "[$(date +%H:%M:%S)] Experiment completed!"

# Check if results file exists
if [ -f "strategy_cd_results.json" ]; then
    echo "Results found! Updating Table 11..."
    python3 update_table11.py
    echo "✅ Table 11 updated successfully!"

    # Show summary
    echo ""
    echo "=== RESULTS SUMMARY ==="
    python3 -c "
import json
with open('strategy_cd_results.json') as f:
    data = json.load(f)
for key in ['RU_C', 'RU_D', 'TH_C', 'TH_D', 'KO_C', 'KO_D']:
    if key in data:
        acc = data[key]['accuracy']
        lang, strat = key.split('_')
        print(f'{lang} Strategy {strat}: {acc:.1f}%')
"
else
    echo "⚠️  Results file not found. Check for errors in experiment output."
fi
