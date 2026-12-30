# Wait for the UP-Fall priority set (falls + laying for all subjects), then retrain and run the clip-level eval.
# Does not touch models/action_best.pt: promote by hand after reading the results.
Set-Location $PSScriptRoot\..
$py = ".venv\Scripts\python.exe"
while ((Get-ChildItem data\keypoints\up_fall -Recurse -Filter *.npz).Count -lt 105) { Start-Sleep 60 }
& $py scripts\train_action.py --datasets GMDCSA24 up_fall --epochs 20 --workers 0 --out models/run_r4 *> logs\train_r4.log
& $py scripts\eval_clips.py data/urfd --out runs/eval_urfd_run_r4 --set "source.crop=[320,0,320,240]" "action_model.weights=models/run_r4/action_best.pt" *> logs\eval_r4.log
"done" | Out-File logs\round4.done
