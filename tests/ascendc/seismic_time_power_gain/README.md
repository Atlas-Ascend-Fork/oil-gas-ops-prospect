# seismic_time_power_gain 测试

已在 Ascend 910B3 / 910C (`Ascend910_9382`) 上使用 CANN 9.0.0、Python 3.11、PyTorch 2.7.1+cpu 和 torch_npu 2.7.1.post4 验证。两种设备还在 CANN 9.0.0 和 9.1.0 下使用 PyTorch 2.10.0+cpu 和 torch_npu 2.10.0 完成了独立验证。先激活 Python 环境，加载 CANN 的 `set_env.sh`，用 `npu-smi info` 确认空闲设备。以下命令从仓库根目录执行。

## 独立构建与测试

```bash
bash tests/ascendc/seismic_time_power_gain/run.sh
```

脚本通过仓库的 `ascendc/scripts/soc_ops.py` 识别系列。910B3 属于 Atlas A2（`910b`），910C（`Ascend910_9382`）属于 Atlas A3（`910c`）。脚本按系列、CANN 和 torch_npu 版本定位构建产物。只构建本算子，OPP 和 wheel 安装到 `output/seismic_time_power_gain-XXXXXXXX/`。目录路径中请避开 `.o` 字串，CANN 9.0 可能据此提前截断内核 JSON 路径。

默认使用逻辑设备 0。可在启动前用 `ASCEND_RT_VISIBLE_DEVICES` 选择空闲设备，或用 `NPU_DEVICE_ID` 指定可见列表中的逻辑编号。切换系列、CANN 或 torch_npu 版本后，请重新执行 `run.sh build`。分开执行时使用下列命令。

```bash
bash tests/ascendc/seismic_time_power_gain/run.sh build
bash tests/ascendc/seismic_time_power_gain/run.sh test precision
bash tests/ascendc/seismic_time_power_gain/run.sh test perf
bash build.sh -u --ophost --st --examples --ops=seismic_time_power_gain -j16
```

## 仓库默认安装与验收

在独立环境中执行 `bash build.sh --install`，仓库会按本机系列安装对应的算子。也可显式指定 `--soc=910b` 或 `--soc=910c`。[PR !200 的检视记录](https://gitcode.com/cann/oil-gas-ops-prospect/merge_requests/200)还提供了 910B2 上的官方入口复测结果。已安装扩展时，统一测试程序传入 `--build-ext` 也会复用现有安装。

```bash
bash build.sh --install -j16
python3 tests/ascendc/seismic_time_power_gain/test_seismic_time_power_gain.py --mode precision
python3 tests/ascendc/seismic_time_power_gain/test_seismic_time_power_gain.py --mode perf
```

- [测试入口](test_seismic_time_power_gain.py) 使用 [CPU 参考实现](golden.py) 校验 20 例，覆盖固定时间、零指数、负指数、正负混合输入、平方增益及短道。逐元素比较采用 `rtol=2e-5`、`atol=2e-5`。
- `precision` 和 `all` 在 20 例统计完成后另测空输入、非连续输入、非预期类型及两种实现中接近 1 的采样时刻、正负大指数和微小非零采样间隔的前向与反向。该接口只有一个张量输入，类型检查覆盖不支持的 dtype。前 8 例使用固定种子的随机上游梯度与 CPU 梯度对照（`rtol=1e-3`，`atol=1e-4`）。附加检查失败会返回非零状态，不参与计时或峰值显存统计。
- [计时脚本](benchmark_seismic_time_power_gain.py) 强制使用 Ascend C。每例预热 10 次，在同一 NPU 流上使用 Event 计时完整 Python 接口 30 次，每次同步后取值。P90 为升序第 27 个样本。
- [H100 基线](H100_BASELINE.csv) 的 `event_median_us` 除以 NPU 中位数得到性能倍数。`precision` 遇到精度失败、`perf` 遇到任一倍数低于 0.3、`all` 遇到任一项失败均以非零状态退出。
- 查看启动时打印的结果目录。`result.json` 记录逐例数据，性能模式包含全部原始样本。`metrics.json` 记录芯片、框架版本和峰值显存。独立脚本另存 `validation.log`。见[精度与性能报告](../../../tests/reports/seismic_time_power_gain_precision_perf.md)。

## 在新的 Python 进程中使用本地安装

保持同一 CANN 和设备环境。在仓库根目录执行下列命令，再从该终端运行[算子示例](../../../ascendc/operators/seismic_time_power_gain/README.md)。测试脚本内的环境变量仅对子进程生效。

```bash
read -r active < output/active-seismic_time_power_gain
export ASCEND_CUSTOM_OPP_PATH="$PWD/output/$active/opp/vendors/customize"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/output/$active/site${PYTHONPATH:+:$PYTHONPATH}"
```
