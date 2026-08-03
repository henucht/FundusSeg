# FundusSeg 数据集目录 (E:\FundusSeg)

把眼底数据集按下面结构放进来。图片与掩膜用**相同文件名**配对（仅扩展名可不同），例如 `images/001.png` ↔ `vessel_masks/001.png`。

## 已有数据（直接丢）

### DRIVE（血管分割 + 动静脉分类）
| 子文件夹 | 放什么 | 格式 |
|----------|--------|------|
| `DRIVE/images/` | 原始眼底彩图 | .tif/.png/.jpg |
| `DRIVE/vessel_masks/` | 血管二值掩膜 | 单通道 PNG，白=血管 |
| `DRIVE/av_masks/` | 动静脉标注 | 单通道 PNG：0背景 1动脉 2静脉 |

## 未来补充（先空着）

### REFUGE（视盘 / 视杯 → 算 CDR）
`REFUGE/images/`、`REFUGE/disc_masks/`、`REFUGE/cup_masks/`

### IDRID（病变分割）
`IDRID/images/`、`IDRID/lesion_masks/`（5 类：微动脉瘤/出血/硬性渗出/棉絮斑/水肿）

## 自动生成目录（不用手动放）
- `_converted/`：格式转换脚本输出（单通道 PNG、统一尺寸）
- `_previews/`：推理/预览生成的叠加图

## 约定
1. 图片与掩膜靠文件名配对。
2. 掩膜统一单通道 PNG；多类用像素值 1/2/3 区分，0=背景。
3. 训练/预览前统一缩放到 512 或 1024，避免 CDR 等统计受分辨率影响。
