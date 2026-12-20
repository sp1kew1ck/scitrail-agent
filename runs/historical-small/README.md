# 历史全小模型轨迹

原 Scitrail-MAS 修复批次的 15 个全小模型运行。该归档用于验证迁移和分析旧版本，个人作业的正式条件见 `runs/topic6`。

```powershell
uv run --locked scitrail experiment history --out runs/historical-small
```

基于归档复算得到 5/15 原交付通过、3/15 四产物严格通过。归档保留旧的完整模型路由配置字段，实际请求以逐条轨迹的 `served_model` 和用量为准。
