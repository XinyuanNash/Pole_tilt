# 回归脚本(`regression/`)

把「凭什么说这次改对了」变成**能重跑的脚本**,而不是聊天记录里的数字。

```bash
bash regression/run_all.sh          # 全跑(207 帧那条线约 10 分钟)
bash regression/run_all.sh quick    # 只跑 26 帧那几项(约 3 分钟)
```

产物默认落在 `/tmp/gsclean_reg/`(`OUT=` 可改)。

| 脚本 | 检查什么 | 断言 |
|---|---|---|
| `v01_mask_line.py` | `mask_line` 的**代数正确性**(纯合成,不依赖数据) | V1 两视角反投影 → 三维直线(误差到浮点精度;转置写反必须被测出来);V2 三维直线 → 解析像直线;V3 多线 RANSAC(共线的两截要合并、并行线要分开);V4 观测段不得外推 |
| `v20_auto_params.py` | 自动参数(`--estimate_dirs auto` / `--t_max auto` / `--depth_tol auto`)有没有改变结果 | 比的是**几何上的线集合**(垂距 <0.15 m),不是下标 —— 同一根物理线被检出两次时下标本来就会变。26 帧上三者全等;207 帧上 `depth_tol`/`estimate_dirs` 仍然逐位一致,但 `t_max` 会让 5 根导线的横向位置差 0.2~1.3 m(共面退化),此时脚本退出码为 1 —— 这是**已知现象**,不是回归失败 |
| `v18_routes.py` | 路线 A(方向族扫描)与路线 B(视觉外壳)给出的净空/status | 逐根列出两条路线的值、status、外壳半径、形状;V18 = 差 <0.15 m 或 status 相同;V19 = 穿树的线两条路线都判 0 |
| `v23_kernel_full.py` | 重写后的解析扫描内核 ≡ 旧内核 | 207 帧、12 根导线:p0/direction/t 逐位一致,残差相对差 <1e-6,并打印加速比 |
| `v24_hull_vs_wires.py` | 外壳分量到底对应哪根导线 | 每个外壳分量的轴线离最近的导线多远;每根导线离外壳点云多远(⇒ 外壳**包含**导线,但粗 60 倍) |
| `v26_summary_min.py` | 汇总的最小净空口径 | `summary.min_clearance_m` 必须把「穿过树」的 0 算进去(否则会报出「还有间隙」的误导数);`min_free_clearance_m` 只算 free 线 |

`v23` 需要旧内核的对照产物 `wires_all_raw.json`(旧实现跑过一次留下的)。
旧内核已经被重写掉了,**仓库里没有旧实现**,所以这一步只能拿当初留下的 JSON 来比;
没有这个文件时 `run_all.sh` 会跳过并说明原因。

其余产物都能由 `run_all.sh` 从 `data/cabletest` + `out_cable/` 重新生成
(2D 笔画缓存没有就在第一次运行时现算)。

## 手工核对用的产物

| 文件 | 内容 |
|---|---|
| `$OUT/wires_v6.json` | 26 帧基线(手调:`NS=0,1,0`, `t_max=400`, `depth_tol=0.25`) |
| `$OUT/wires_v6_auto.json` | 26 帧全自动 |
| `$OUT/wires_all_new.json` | 207 帧全量(新内核) |
| `$OUT/clearance_all.json` | 线路线的净空 |
| `$OUT/cable_hull.npz` / `.json` | 视觉外壳的点、标签、支持度、每个分量的统计与退化判定 |
| `$OUT/clearance_hull.json` | 点云路线的净空 |
