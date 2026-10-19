# MixGS：本次对话的工作总览

这份文档汇总了我们在本次对话中完成的全部工作。项目位于 `/home/ctq/work/MixGS`，源码来自 [MixGS 官方仓库](https://github.com/azhuantou/MixGS)，分析所依据的原始提交是 `19067b78cc2ce306486cb27c178d206778340422`。仓库自带的英文 `README.md` 保持原样。

## 1. 已经做了什么

| 工作 | 产物 | 打开后能看到什么 |
|---|---|---|
| 下载并梳理 MixGS 源码 | 本目录下的项目代码 | 训练、推理、相机、GaussianModel、hash 编码、解码器、CUDA 光栅化器的真实实现 |
| 用 understand-anything 建立知识图谱 | [`.ua/knowledge-graph.json`](.ua/knowledge-graph.json)、[覆盖说明](.ua/coverage.md) | 658 个纳入分析的文件、2348 个节点、2019 条关系、5 个架构层和 9 个导览节点；覆盖范围与排除规则有单独说明 |
| 编写中文源码导读 | [`.ua/learning/`](.ua/learning/) | 从 3DGS 基础到 MixGS 张量形状、梯度、数据、CUDA、训练、论文对应关系和复现边界 |
| 用一个粗 GS 做逐项数值推演 | [计算脚本](.ua/examples/one_gs_inference.py)、[完整计算记录](.ua/examples/one_gs_trace.json) | 带入明确数值，算出 hash-grid 八角点权重、64→32 与 10→32 网络、门控、四个属性头及细 GS 属性 |
| 做了轻量 3D 演示 | [`demo/one-gs/`](demo/one-gs/) | 无需安装依赖，在普通浏览器里按 6 步观察粗 GS 到细 GS 的主要过程 |
| 做了详细 3D 演示 | [`visual-demo/`](visual-demo/) | 12 步交互讲解；可旋转 GS、点击 hash 角点、查看公式与每一步的代入结果 |

**建议先打开 [中文学习入口](.ua/learning/01-start-here.md)，再打开 3D 演示。** 如果只想看单个 GS 的计算，直接看第 3 节和第 4 节即可。

## 2. 中文材料按什么顺序读

1. [01：学习入口](.ua/learning/01-start-here.md)——整条训练/推理主线、推荐阅读顺序、需要纠正的直觉。
2. [02：3DGS 数学、张量与梯度](.ua/learning/02-core-math-and-gradients.md)——从椭球投影和 alpha 合成，读到 MixGS 的网络形状、梯度路由与训练阶段。
3. [03：数据、相机、CUDA 与复现](.ua/learning/03-data-cuda-and-reproduction.md)——图片和相机如何进入训练、Python/CUDA 边界、保存与运行前置条件。
4. [04：论文到源码](.ua/learning/04-paper-to-code.md)——将论文中的机制逐项定位到仓库实现，并指出论文设置和当前配置的差别。
5. [05：架构与文件地图](.ua/learning/05-architecture-and-file-map.md)——知道要解决一个问题时该去哪个目录、哪个入口找代码。

另有一个不用 PyTorch 的[单像素 alpha 合成与梯度小实验](.ua/learning/toy_alpha_and_gradients.py)，可以直接运行：

```bash
python3 /home/ctq/work/MixGS/.ua/learning/toy_alpha_and_gradients.py
```

## 3. 一个粗 GS 到细 GS：怎样看数值计算

[这个 Python 脚本](.ua/examples/one_gs_inference.py)使用粗 GS 中心 `(10, 2, 5)`、offset `(0.03, -0.01, 0.02)` 等明确输入。它实际计算 32 层 hash-grid（重点展开第 0、31 层）、网络各层中间量和最终属性。运行方法：

```bash
cd /home/ctq/work/MixGS
python3 .ua/examples/one_gs_inference.py > .ua/examples/one_gs_trace.json
```

也可以直接打开已生成的[完整数值记录](.ua/examples/one_gs_trace.json)。本例最终细 GS 的中心为 `(10.03, 1.99, 5.02)`，RGB 约为 `(0.5610, 0.4394, 0.5868)`，不透明度约为 `0.6444`。模型不会删除原粗 GS；细 GS 和原粗 GS 一起送去渲染。

**数值脚本里的 embedding 与线性层权重是教学示例值，不是训练好的 MixGS 参数。** 当前仓库没有提供可直接用于这组数值演算的训练权重文件。因此这个例子复刻了源码的计算路径，不能当作某个真实 checkpoint 的推理输出。脚本使用 Python 双精度，CUDA `float32` 运行时最后几位可能略有不同。

## 4. 3D 演示怎么打开

### 最简单：6 步轻量版

打开 [`demo/one-gs/index.html`](demo/one-gs/index.html) 即可使用，不需要安装 npm 包。如果浏览器直接打开本地文件没有正确显示，可以在终端运行：

```bash
cd /home/ctq/work/MixGS/demo/one-gs
python3 -m http.server 8765
```

然后访问 `http://127.0.0.1:8765/`。

### 最详细：12 步交互版

在终端依次运行：

```bash
cd /home/ctq/work/MixGS/visual-demo
npm install
npm run dev
```

保持终端开着，在浏览器输入 **http://127.0.0.1:5173/**。点击“下一步”逐步看公式，拖动鼠标旋转 3D 画面；第 4、5 步可以点击网格角点。较窄的窗口要向下滚动才能看到计算面板。详细操作见[演示自己的中文 README](visual-demo/README.md)。终端关闭后，本地网址会失效；下次通常只需在该目录重新运行 `npm run dev`。

详细版的数值由 [`visual-demo/scripts/generate_trace.py`](visual-demo/scripts/generate_trace.py) 生成，已用 `npm test` 核对 hash 插值和最终属性，并在浏览器检查过步骤切换与角点交互。

## 5. 知识图谱怎么用

图谱数据在 [`.ua/knowledge-graph.json`](.ua/knowledge-graph.json)，[`.ua/coverage.md`](.ua/coverage.md) 解释了为什么没有把三份内嵌 GLM 第三方库的数千个文件混进主图。它适合回答“某个文件调用了谁”“某个模块在架构中的位置”等问题。分析是**静态源码分析**，不代表已经训练或跑通 CUDA 渲染。

若想打开 understand-anything 的交互仪表盘，可在终端运行安装版本对应的查看器：

```bash
cd /home/ctq/work/MixGS
npx --yes https://github.com/Egonex-AI/Understand-Anything/releases/download/v2.9.7/understand-anything-viewer.tgz /home/ctq/work/MixGS
```

首次运行需要联网。启动后请使用终端打印的 **完整 Dashboard URL**（其中包含 `?token=...`）；只输入端口号会遇到访问令牌页面。若查看器下载失败，可按本机的 [`understand-dashboard` 技能说明](/home/ctq/.agents/skills/understand-dashboard/SKILL.md) 使用本地仪表盘源码启动。

## 6. 已确认的边界

- 已完成的是下载、静态源码核验、知识图谱、中文导读、可复算示例和两个 3D 教学演示；**没有下载训练数据或 checkpoint，也没有运行完整 GPU 训练**。
- 当前 checkout 的 `render_mix` 与仓库附带的主光栅器存在接口不一致：调用方传入 `antialiasing=False` 并期待三个返回值，而附带绑定没有对应字段且只返回两个值。详见[数据/CUDA 导读](.ua/learning/03-data-cuda-and-reproduction.md)；因此不能把目前的静态推演表述为原仓库已端到端跑通。
- 两个 3D 页面用于理解属性计算和空间关系，没有实现逐像素 Gaussian rasterization；画面中椭球尺寸或透明度的视觉处理仅服务教学，最终数值以计算面板和记录为准。
