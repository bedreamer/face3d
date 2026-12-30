# face3d — 一张正脸照片 → 3D 人脸模型

简体中文 | [English](README.en.md)

**输入一张正脸照片，输出带贴图的三维人脸网格** —— 一次运行得到 `OBJ` / `GLB` / `BLEND` 三种格式，
`model.blend` 双击就能在 Blender 里打开。纯 CPU，几秒钟，可复算，带误差说明。

> **谁需要它**：手里只有一张正面照（没有深度相机、没有多视角），但想要一个**能进 Blender 的带贴图人脸网格**——
> 做 3D 头像、做表情基底、做渲染素材、或者只是想把照片变成模型看看。
> 不用装 PyTorch，不用下 3DMM 的授权模型，不用 GPU：`pip install` 四个常见包 + 两个官方小模型就够。

![四视角渲染](docs/images/preview_views.jpg)

> 上：同一张人脸按 5 个视角重渲染（正脸 / 3-4 视角 / 侧脸 / 俯视）。贴图来自原照片，几何来自重建结果。

---

## 目录

- [效果一览](#效果一览)
- [快速开始](#快速开始)
- [输出文件](#输出文件)
- [在 Blender 里打开](#在-blender-里打开)
- [它怎么算的](#它怎么算的)
- [精度与限制](#精度与限制)
- [参数](#参数)
- [测试](#测试)
- [目录结构](#目录结构)
- [工程记录](#工程记录)
- [License](#license)

---

## 效果一览

| | |
|---|---|
| ![输入照片](docs/images/sample_face.jpg) **① 输入**：一张 1024×1024 正脸照 | ![纯几何](docs/images/preview_geometry.jpg) **② 几何**（不带贴图）：额头→下颌的面部面片 |
| ![三视图](docs/images/drawing_three_view.jpg) **③ 三视图工程图**（mm，带尺寸标注） | ![Blender 渲染](docs/images/blender_render.jpg) **④ Blender 里打开 `.blend` 渲染** |
| ![测量](docs/images/measure_annotated.jpg) **⑤ 尺寸标注**（478 关键点 + 数值表） | ![深度](docs/images/measure_depth.jpg) **⑥ 深度图 / 中轴剖面 / 横截面** |
| ![重投影](docs/images/verify_reproject.jpg) **⑦ 重投影验证**：原图 / 渲染 / 差值 | ![交叉验证](docs/images/verify_crosscheck.jpg) **⑧ 独立深度交叉验证**（Pearson 0.887） |

---

## 快速开始

要求：Python ≥ 3.9、Windows / Linux / macOS；**不需要 GPU**。

```bash
git clone https://github.com/bedreamer/face3d.git
cd face3d

# 1) 部署：装依赖 + 取模型资产（仓库里自带 face3d_assets.zip，解包即可，不用联网）
./deploy.sh          # Linux / macOS
.\deploy.ps1         # Windows PowerShell

# 2) 一键演示（用自带测试图跑一遍）
./demo.sh            # 或 .\demo.ps1
#    -> samples/sample_3d/{model.obj, model.mtl, model_texture.png,
#                          model.glb, model.blend, model_report.json, preview.png}

# 3) 换成你自己的照片
.\run.ps1 -Image C:\pics\face.jpg -Out D:\models\alice -Preview
#   或   python face3d.py face.jpg --out out/alice --preview
```

自带的测试图 `samples/sample_face.png` 预期输出（数字对得上就说明装好了）：

```
fit     : scale 30.658 px/cm   rotation -0.26 deg   residual 9.55 px (3.1 mm)
depth   : z = -32.920 * Z + 136.91   R2 0.9888   residual 1.92 mm
mesh    : 7257 vertices / 14368 triangles (subdiv=2)
texture : 1024x1024 atlas, 18.4% filled
sizes   : face width 148.1 mm | face height 167.3 mm | IPD 66.7 mm | nose protrusion 41.8 mm
```

### 模型资产怎么来

| 顺序 | 来源 | 行为 |
|---|---|---|
| ① | `./models` 里已有且 **SHA-256 校验通过** | 直接用，不联网 |
| ② | 离线资源包 `face3d_assets.zip`（**已在仓库根目录**；也可 `-Pack <路径>` 指定） | 解包 + 校验 |
| ③ | 网络下载（Google GCS / GitHub raw） | 前两级都没有时才走 |

两个资产文件都是官方公开文件，**已打进仓库根目录的 `face3d_assets.zip`**（3.35 MB，`deploy` 自动识别并解包，不用联网）：

| 文件 | 大小 | 来源 |
|---|---|---|
| `face_landmarker.task` | 3.76 MB | MediaPipe 官方（Google Cloud Storage） |
| `canonical_face_model.obj` | 46 KB | MediaPipe 官方模板（468 顶点 / 898 三角面，带 UV） |

---

## 输出文件

| 文件 | 内容 |
|---|---|
| `model.obj` | 网格：顶点 + 每面角 UV + 法线，单位 **cm**，+X 右 / +Y 上 / +Z 朝相机，原点在脸中心（两眼之间） |
| `model.mtl` | 材质，`map_Kd model_texture.png` |
| `model_texture.png` | 1024×1024 UV 贴图（从照片烘焙） |
| **`model.glb`** | **glTF 2.0 二进制**，单位**米**，PNG 内嵌 —— Blender 直接拖进去 |
| **`model.blend`** | **Blender 原生工程**（自动生成，需本机有 Blender；贴图已打包） |
| `model_report.json` | 输入信息、配准参数、残差、网格统计、23 项人体测量（mm） |
| `preview.png` | 可选（`-Preview`），四视角渲染 |

运行时开头打印模型资产路径，结尾逐个列出输出文件的**完整路径**，不用自己猜。

---

## 在 Blender 里打开

| 方式 | 操作 |
|---|---|
| `.blend`（最直接） | 双击 `model.blend`，或 Blender 里 File ▸ Open |
| `.glb` | 直接拖进 Blender 窗口，或 File ▸ Import ▸ glTF 2.0 |
| `.obj` | File ▸ Import ▸ Wavefront (.obj)（OBJ 单位是 cm，导入时 Scale 填 0.01 才是米） |

`.blend` 是用本机 Blender 的无头模式把 `model.glb` 导入后另存的，两者内容一致：

- 7257 顶点 / 14368 三角面，尺寸 **15.07 × 10.31 × 16.72 cm**（Blender 里 X 宽 / Y 深 / Z 高）
- 材质 `face` + 打包贴图 `Image_0`，UV 层 `UVMap`，平滑着色已开

没有 Blender 时会自动跳过 `.blend`（不报错）；要指定路径用 `-BlenderExe` 或环境变量 `BLENDER_EXE`。

---

## 它怎么算的

```
照片 ──► 478 个 3D 关键点 ──► 与官方 canonical 人脸模板配准 ──► 深度残差 ──► 网格 + 贴图 ──► OBJ/GLB/BLEND
        (MediaPipe)            (相似变换：尺度/旋转/平移)        (dZ)         (Loop 细分 ×2)   (UV 烘焙)
```

1. **关键点**：MediaPipe FaceLandmarker → 478 个 3D 关键点（468 面部 + 10 虹膜；z 为相对深度）。
2. **配准**：把 canonical 人脸模板（468 顶点 / 898 三角面，cm）用最小二乘相似变换配到关键点上
   → 得到 `scale (px/cm)`、平面内旋转、平移。
3. **深度标定**：`z_关键点 = a · Z_模板 + b` 回归（本例 R² = 0.989）。
4. **身份残差**：`dZ = Z_检测 − Z_模板`（本例 std 1.9 mm），按 `alpha` 混入。
5. **建网格**：模板拓扑 + 顶点放在实测度量位置（原始 468 点**钉住不动**，Loop 细分只加内部点）。
6. **贴图**：正交光栅化正视图 → 按面角 UV 把照片颜色烘进图集 → 导出 OBJ / GLB / BLEND。

坐标系（度量帧，单位 cm）：

```
X = Re((p − t) / w)      Y = −Im((p − t) / w)      Z = (z − b) / a
p = x_px + i·y_px,  w = scale · e^{i·rotation},  t = 平移
```

![流程与坐标系](docs/images/sketch_pipeline.jpg)

---

## 精度与限制

| 项 | 数值 | 状态 |
|---|---|---|
| 平面内 XY | ±3 mm（关键点对模板残差 3.1 mm = 脸宽 2.07%） | 实测 |
| 深度 Z | ±5 mm | **先验推断，非实测** |
| 绝对尺度 | ±5%（来自与平均脸模板配准，单图无参照物） | 假设 |
| 重投影（模型按原相机参数渲回 2D） | 亮度相关 **0.957**，网格内平均绝对差 0.193 | 实测 |
| 独立深度交叉验证（DepthAnythingV2） | Pearson **0.887**、R² 0.786、Spearman 0.863 | 实测 |
| 光照一致性（shape-from-shading） | 明暗相关 0.670；深度尺度 β 最优 0.85–1.0 | 实测（弱证据） |
| 旋转 15° / 缩放 60% 鲁棒性 | 6 项测量最大偏差 **1.6 mm** | 实测 |
| 网格合法性 | 21480 内部边 + 144 边界边，无退化面，索引自洽 | 实测 |

**已知限制（用之前务必看）**

- **只覆盖面部面片**：发际线 → 下颌、太阳穴 → 太阳穴。**没有**头皮 / 耳朵 / 脖子 / 头发 / 肩膀；
  **没有**眼镜几何（镜框只在贴图里）。
- **深度是学习先验，不是测量**：单目深度本质病态，已用两个独立通道交叉印证，但都给不出真值。
- **绝对尺度是假设**：单图无参照物，尺度来自"与官方平均脸模板配准"，±5%。
- **开面片**：144 条边界边，非水密，**不能直接 3D 打印**。
- **姿态**：假设基本正脸（正交投影）。大角度侧脸时残差会变大——程序会打印残差，据此判断。
- **光照**：贴图是照片原样烘焙，阴影已烤进颜色，换光源渲染会偏暗。

---

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `-Image` / 位置参数 | 必填 | 输入图片（jpg / png / webp，灰度或带 alpha 都行） |
| `-Out` / `--out` | `<图片目录>/<图片名>_3d/` | 输出目录 |
| `-Subdiv` / `--subdiv` | `2` | Loop 细分级数 0–3（0→898 面，1→3592，2→14368，3→57472） |
| `-Alpha` / `--alpha` | `1.0` | 身份深度残差保留比例 0–1（0 = 只用平均脸深度） |
| `-TextureSize` / `--texture-size` | `1024` | UV 贴图边长 |
| `-NoTexture` / `--no-texture` | 关 | 不烘贴图，只出几何 |
| `-NoBlend` / `--no-blend` | 关 | 不生成 `model.blend`（默认：找到 Blender 就生成） |
| `-BlenderExe` / `--blender` | 自动探测 | 指定 blender.exe 路径（也可用 `BLENDER_EXE`） |
| `--no-glb` | 关 | 不生成 `model.glb` |
| `-Preview` / `--preview` | 关 | 额外输出 `preview.png`（四视角渲染） |
| `--quiet` | 关 | 少打印 |
| `--selftest` | — | 只跑自检（不需要图片） |

**退出码**：`0` 成功 ｜ `2` 没检测到人脸 ｜ `3` 模型资产缺失（先跑 deploy）｜ `4` 图片打不开 / 参数不对

---

## 测试

```bash
python tests/test_face3d.py                  # 默认用 samples/sample_face.png
python tests/test_face3d.py path/to/face.png # 也可以指定别的图
python face3d.py --selftest                  # 只跑数学自检（不需要图片）
```

`test_face3d.py` 对同一张脸做 4 种输入，验证结果一致性（结果留在 `tests/_out/<case>/`）：

| 用例 | 期望 | 实测 |
|---|---|---|
| 原图 | exit 0 | ✓ |
| 旋转 15° | exit 0，测量值与原图差 < 2 mm | 1.6 mm |
| 缩放到 60% | exit 0，尺度自动换算（30.66 → 18.41 px/cm） | 0.5 mm |
| 空白图 | exit 2，干净报错不崩 | ✓ |

---

## 目录结构

```
face3d/
├── face3d.py              主程序（约 900 行，单文件：检测→配准→建网格→贴图→导出）
├── deploy.py              部署：装依赖 + 解包/下载模型资产 + 自检
├── deploy.ps1 / deploy.sh 部署入口（Windows / Linux·macOS）
├── run.ps1 / run.sh       执行入口（输入图片 → 输出模型）
├── demo.ps1 / demo.sh     一键演示（用自带测试图）
├── make_pack.py           重建离线资源包 face3d_assets.zip
├── face3d_assets.zip      ★ 离线资源包（3.35 MB）：两个模型资产 + manifest.json（sha256）
├── requirements.txt       numpy / opencv-python / scipy / mediapipe
├── tests/test_face3d.py   鲁棒性测试
├── samples/sample_face.png  测试图（1024×1024 正脸）
├── docs/
│   ├── ENGINEERING.md     工程记录：假设 H1–H6、约束、路线比较、失败记录、灵敏度
│   └── images/            README 用图
├── LICENSE (MIT)
└── CHANGELOG.md
```

---

## 工程记录

做法、假设、约束、路线比较、踩过的坑、灵敏度和局限，全部写在 **[docs/ENGINEERING.md](docs/ENGINEERING.md)**：

- 6 条假设（H1–H6），每条都写了「依据 + 怎么证伪 + 结论」
- 三类约束（几何 / 解剖 / 制造使用）逐条过
- 3 条技术路线比较（3DMM 回归 / 深度图直建 / 关键点+模板），为什么选这条
- 7 条失败记录（UV 索引不是顶点索引、镜像导致 2D 配准 −178°、PS 转义、…）
- 灵敏度表（哪个输入最影响结果）与未验证项清单

---

## License

[MIT](LICENSE)

模型资产（`face_landmarker.task` / `canonical_face_model.obj`）来自 Google MediaPipe，遵循其各自的许可。
