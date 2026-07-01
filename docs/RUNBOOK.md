# Runbook

## 1. Copy files

From this dossier into `hormuz_strategy_lab` root:

```text
run_logic_guided_v3.py
```

If you do not already have v2 files in the root, also copy:

```text
v2_dependencies/run_overnight_v2.py
v2_dependencies/build_sleeve_universe_data.py
v2_dependencies/starter_country_sleeves.csv
```

## 2. Build stock-level sleeve data

```bash
python build_sleeve_universe_data.py \
  --base-dir data_sourced \
  --universe starter_country_sleeves.csv \
  --out-dir data_sleeves \
  --start 2025-01-01 \
  --end 2026-05-09
```

Inspect:

```text
data_sleeves/coverage_report.csv
data_sleeves/country_sleeve_counts.csv
```

## 3. Shakedown

```bash
python run_logic_guided_v3.py \
  --input-dir data_sleeves \
  --out-dir outputs_logic_v3_shakedown \
  --test-start 2026-05-01 \
  --n-iter 100 \
  --quick
```

## 4. Overnight run

```bash
python run_logic_guided_v3.py \
  --input-dir data_sleeves \
  --out-dir outputs_logic_v3_overnight \
  --test-start 2026-05-01 \
  --n-iter 3000 \
  --checkpoint-every 1 \
  --memo-every 1 \
  --best-every 25
```

## 5. Watch progress

```bash
watch -n 5 cat outputs_logic_v3_overnight/logic_v3_heartbeat.txt
```

PowerShell:

```powershell
Get-Content outputs_logic_v3_overnight\logic_v3_heartbeat.txt -Wait
```

## 6. Resume or extend

```bash
python run_logic_guided_v3.py \
  --input-dir data_sleeves \
  --out-dir outputs_logic_v3_overnight \
  --test-start 2026-05-01 \
  --n-iter 6000 \
  --resume
```

`--n-iter` is the new total target.

## 7. Send back

Zip the output folder:

```bash
zip -r outputs_logic_v3_overnight.zip outputs_logic_v3_overnight
```

PowerShell:

```powershell
Compress-Archive -Path outputs_logic_v3_overnight -DestinationPath outputs_logic_v3_overnight.zip -Force
```
