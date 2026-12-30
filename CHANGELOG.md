# Changelog

## 1.0.0 — 2026-12-30

首个公开版本：**单张正脸照片 → 带贴图 3D 人脸网格**。

**核心**
- `face3d.py`：MediaPipe 478 个 3D 关键点 + canonical 人脸模板（468v/898f）最小二乘相似配准
  → 深度标定 → 身份深度残差 → Loop 细分 ×2（7257v / 14368f）→ UV 贴图烘焙。
- 三种输出：`model.obj`（cm）、`model.glb`（glTF 2.0，米，贴图内嵌）、`model.blend`（原生工程，需本机 Blender）。
- `model_report.json`：配准参数、残差、网格统计、23 项人体测量（mm）。

**部署 / 资产**
- `deploy.py` + `deploy.ps1/sh`：装依赖 → 模型资产三级回落（本地校验过 → 离线资源包 → 网络下载），
  每个文件都做 SHA-256 校验；最后跑内置自检（合成数据反解尺度/旋转、细分计数、光栅化覆盖率）。
- `make_pack.py`：把 `./models` 打包成 `face3d_assets.zip`（离线资源包，3.35 MB，**随仓库提交**，clone 后 deploy 直接解包，不用联网）。
- 资产损坏（大小/哈希不符）会自动从资源包重解。

**执行 / 体验**
- `run.ps1/sh`、`demo.ps1/sh`（一键演示）、`face3d.py` 均可直接用。
- 运行时打印模型资产路径与每个输出文件的完整路径。
- 自动探测本机 Blender（`BLENDER_EXE` / `-BlenderExe` 可覆盖），找不到就跳过 `.blend` 而不报错。
- 自动清理 Blender 覆盖保存产生的 `.blend1`。

**测试**
- `tests/test_face3d.py`：原图 / 旋转 15° / 缩放 60% / 空白图（无人脸）四用例，默认用自带测试图。
- 实测：旋转 15° 最大偏差 1.6 mm，缩放 60% 0.5 mm；空白图 exit 2。
- `face3d.py --selftest`：模板解析、相似变换反解、细分计数、光栅化覆盖率。

**文档**
- `README.md`（中文）/ `README.en.md`（English）、`docs/ENGINEERING.md`（假设 H1–H6、约束、
  路线比较、7 条失败记录、灵敏度、未验证项）、`docs/images/` 全部验证图。
