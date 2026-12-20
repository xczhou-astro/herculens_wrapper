# Herculens Wrapper API

所有公开对象均从 `herculens_wrapper.api` 导入。建模脚本和 notebook 通过
`SingleBandModel.run()` 或 `MultiBandModel.run()` 执行拟合。
建模、采样和诊断绘图的底层实现位于 `herculens_wrapper.api._backend`。

在仓库根目录安装：

```bash
python -m pip install -e .
```

## 1. 基本流程

```python
from herculens_wrapper.api import (
    LensProfileCollection,
    LightProfile,
    MassProfile,
    SamplerConfig,
    SingleBandData,
    SingleBandModel,
)

# 1. 读取数据
data = SingleBandData.from_fits(
    "data.fits",
    "noise.fits",
    "psf.fits",
    pixel_scale=0.05,
)

# 2. 定义 profiles
lens_mass = MassProfile(
    "EPL",
    prior={
        "theta_E": [1.0, 0.2, 0.2, 2.5],
        "gamma": [2.0, 0.1, 1.5, 2.5],
        "q": [0.6, 0.9],
        "phi": [80.0, 100.0],
        "center_x": [0.0, 0.1, -0.5, 0.5],
        "center_y": [0.0, 0.1, -0.5, 0.5],
    },
)

source = LightProfile(
    "SERSIC_ELLIPSE",
    prior={
        "amp": [1.0, 0.5, 0.0, 10.0],
        "R_sersic": [0.2, 0.1, 0.01, 2.0],
        "n_sersic": [2.0, 0.5, 0.5, 8.0],
        "e1": [0.0, 0.1, -0.5, 0.5],
        "e2": [0.0, 0.1, -0.5, 0.5],
        "center_x": [0.0, 0.1, -0.5, 0.5],
        "center_y": [0.0, 0.1, -0.5, 0.5],
    },
)

profiles = LensProfileCollection(
    lens_mass=lens_mass,
    source_light=source,
)

# 3. 创建 model
model = SingleBandModel(
    observation=data,
    profiles=profiles,
    numerics={"supersampling_factor": 1},
)

# 4. 初始化并选择 sampler
initial = model.initialize(seed=42)
sampler = SamplerConfig.svi(
    max_iterations=5000,
    learning_rate=1e-2,
    random_seed=42,
)

# 5. 采样并输出结果
result = model.run(
    sampler,
    init_params=initial,
    save_path="results/run_0",
)
result.output()
```

参数使用四元列表 `[mean, sigma, lower, upper]` 表示采样 prior；标量表示固定参数。

### Lens-light MGE

`LightProfile.mge()` 的 `ellipticity_prior` 支持 `(lower, upper)` Uniform
和 `(mean, std, lower, upper)` TruncatedNormal 两种形式，分别独立应用于
每个 Gaussian 的 `e1`、`e2`，例如：

```python
lens_light = LightProfile.mge(
    n_gauss=10,
    sigma_lims=(args.pixel_scale * 0.5, 0.5 * args.pixel_scale * args.crop_size),
    amp_prior=(2.0, 0.1),
    ellipticity_prior=(-0.5, 0.5),
    center_prior=(0.0, 0.1, -0.2, 0.2),
)
```

它等价于逐个声明 10 个独立的 `GAUSSIAN_ELLIPSE`：宽度范围按对数等分，
每个 `sigma` 在自己的区间内按 LogUniform 采样；`amp` 使用 LogNormal，
中心使用指定的 TruncatedNormal。该便捷方法不会自动共享中心或椭率。

### 独立的批量质量 MGE

`MassProfile.mge()` 返回一个 `MASS_MGE` profile，用数组批量计算 Gaussian
偏折，与 lens light 没有参数链接。Gaussian 数目在构建模型时指定；改变数目
需要重建模型和重新编译。

```python
mass_mge = MassProfile.mge(
    n_gauss=10,
    sigma_lims=(0.5 * args.pixel_scale,
                0.5 * args.pixel_scale * args.crop_size),
    amp_prior=(-3.0, 1.0),
    shared_center=True,
    shared_ellipticity=True,
    center_prior=(0.0, 0.1, -0.2, 0.2),
    ellipticity_prior=(0.0, 0.1, -0.5, 0.5),
)
profiles = LensProfileCollection(
    lens_mass=[mass_mge, shear], lens_light=lens_light, source_light=source_light,
)
```

`amp_prior=(log_loc, log_scale)` 与 `LightProfile.mge` 使用同样的 LogNormal
约定：每个 Gaussian 独立满足 `ln(amp_i) ~ Normal(log_loc, log_scale)`，
使用自然对数。例如 `(-3, 1)` 的中位数约为 `0.05`。
质量 Gaussian 的振幅是积分 convergence，坐标为 arcsec 时单位为 arcsec²；
因此数值需按质量尺度设置，不能直接照搬 lens-light 的 flux 振幅。
`sigma_lims` 被分为 N 个非重叠对数区间，各宽度在自己的区间内按 LogUniform 采样。
中心和椭率支持 `[mean, std, lower, upper]` TruncatedNormal 先验，分别应用于
`center_x/center_y` 和 `e1/e2`。`ellipticity_prior` 也支持 `(lower, upper)`
Uniform 写法，例如 `ellipticity_prior=(-0.5, 0.5)` 表示 `e1`、`e2` 各自独立服从
`Uniform(-0.5, 0.5)`，适用于共享和不共享椭率两种情况。

两个共享开关独立：共享时每个坐标/椭率分量只采样一个标量；不共享时采样 N
个独立值，并且必须显式提供相应的 `center_prior` 或 `ellipticity_prior`。
共享且未提供先验时，默认分别为 `(0, 0.1, -0.2, 0.2)` 和 `(0, 0.1, -0.5, 0.5)`。
两者均共享时有 `2*N+4` 个质量参数，均不共享时有 `6*N` 个；剪切另计。
底层椭圆 Gaussian 没有精确圆形分支，不应将 `e1=e2=0` 同时固定。
向量化缩小了计算图，具体 GPU 编译和执行速度仍需在目标环境计时。

### 联合采样 lens light 与 stellar mass MGE

`StellarMassMGE` 默认读取固定的 lens-light MGE，适合将先前结果用于
后续阶段。若希望在 parametric 或 pixelated SVI/HMC 中让 stellar mass 随
同一组 sampled lens-light Gaussian 参数更新，使用 `follow_lens_light=True`：

```python
from herculens_wrapper.api import LightProfile, StellarMassMGE

lens_light = LightProfile.mge(15, (0.001, 3.0))
stellar = StellarMassMGE(
    lens_light,
    follow_lens_light=True,
    prior={
        "upsilon_kappa": [0.1, 0.05, 0.001, 1.0],
        "ml_gradient": [0.0, 0.2, -1.0, 1.0],
    },
)
profiles = LensProfileCollection(lens_mass=[stellar], lens_light=lens_light)
```

每次 likelihood evaluation 都会从当前 lens-light MGE 重建 stellar Gaussian
amplitudes；`upsilon_kappa` 则设定全局 stellar-mass normalization。若在后续
阶段希望固定 light 但保留这条 dependency，在写入或载入 lens-light 参数值后使用
`profiles.with_fixed(lens_light=True)`。

质量 Gaussian 的积分振幅为
`A_i = upsilon_kappa * (F_i / sum(F)) * (sigma_i / sigma_ref)**(-ml_gradient)`，
其中 `F_i=amp_i` 是光的积分通量，`sigma_ref` 是所有 sigma 的几何平均。
最简单的常数 M/L 情形应固定 `ml_gradient=0.0`；此时
`kappa_star = upsilon_kappa * I_light / sum(F)`。
`upsilon_kappa` 的量纲是坐标单位的平方（通常 arcsec²），不是物理 M/L，
只有梯度为零时才等于总 stellar convergence integral。非零梯度的权重没有
再次归一化。底层 stellar Gaussian 也没有精确圆形分支，不能同时固定
某个 Gaussian 的 `e1=e2=0`。

独立验证入口是 `utils/validate_stellar_mge_nfw.py`，在 Herculens 环境运行：

```bash
python utils/validate_stellar_mge_nfw.py --results-dir /path/to/pixelated_svi
```

它使用独立的 projected-density 积分验证偏折、收敛度和 Hessian，核对
sampled lens-light dependency，并生成独立模拟及六参数回收结果。
NFW 是有限个 Gaussian 的近似，其误差随 `r/R_s` 变化；验证输出保留失败的
精度门槛、严格圆形边界和径向误差图。不能用拟合优劣或一次回收替代这些检验。

### 标准椭圆 NFW halo

`NFWEllipseHalo` 对应 `NFW_ELLIPSE_KAPPA`。其 3-D density 是标准 NFW
`rho ∝ 1 / (x * (1 + x)**2)`；椭圆化的 projected convergence 由
JAX-Lensing-Profiles 的 3-D MGE 计算。`R_s`（注意大写）是角尺度半径，
而 `kappa_s` 是无量纲 normalization：

```python
from herculens_wrapper.api import NFWEllipseHalo

halo = NFWEllipseHalo(prior={
    "kappa_s": [0.03, 0.02, 1e-4, 0.5],
    "R_s": [3.0, 2.0, 0.3, 30.0],
    "e1": [0.06, 0.06, -0.3, 0.3],
    "e2": [0.02, 0.06, -0.3, 0.3],
    "center_x": [0.0, 0.03, -0.1, 0.1],
    "center_y": [0.0, 0.03, -0.1, 0.1],
})
```

也可使用 `q/phi` 声明形状，例如配合显式的对数均匀先验：

```python
halo = NFWEllipseHalo(prior={
    "kappa_s": {"distribution": "log_uniform", "low": 0.01, "high": 5.0},
    "R_s": {"distribution": "log_uniform", "low": 0.1, "high": 30.0},
    "q": [0.3, 0.999],
    "phi": [-90.0, 90.0],
    "center_x": [0.0, 0.03, -0.1, 0.1],
    "center_y": [0.0, 0.03, -0.1, 0.1],
})
```

`q=b/a`；PA 的 API 参数名为 `phi`，单位为度，从模型 +x 轴逆时针计量，
模 180 度等价。`q/phi` 和 `e1/e2` 两组写法二选一，不能混用。
采样使用声明的参数，后端和保存的 `kwargs_lens` 使用 `e1/e2`；加载保存结果
时会恢复声明的 `q/phi`，并选择其先验对应的角度分支。

这里不要把 `e1=e2=0` 固定：MGE 椭圆 Gaussian backend 在严格圆极限没有
数值 branch，也不要固定 `q=1`。若 halo 必须严格球对称，改用解析的 `MassProfile("NFW")`。
`GNFWHaloMGE` 是另一个、具有不同 outer-transition 定义的 profile，不能通过
固定其参数来替代这个标准 NFW。

若 lens light 是一组 `GAUSSIAN_ELLIPSE`，可以让 halo 中心等于整组 MGE 的
光通量加权中心（`amp` 是各 Gaussian 的积分通量）：

```python
halo.center_x.prior = ["correlated", "lens_light", "flux_centroid", "center_x"]
halo.center_y.prior = ["correlated", "lens_light", "flux_centroid", "center_y"]
```

计算使用当前采样值：`center_x = sum(amp_i * center_x_i) / sum(amp_i)`，
`center_y` 同理。这个链接不额外采样 halo 中心；如果 lens light 在后续阶段
固定，halo 中心也会随之固定。此链接要求 `lens_light` 全部由
`GAUSSIAN_ELLIPSE` 组成。

### EPL-referenced multipole phase

`MPPL_OFFSET` samples a relative multipole phase while keeping it close to an
EPL orientation.  All public-facing angles are in degrees.  `phi_ref` is an
exact link and therefore does not create a second sampled PA:

```python
epl = MassProfile(
    "EPL",
    prior={
        "theta_E": [0.5, 2.0], "gamma": [1.6, 2.4],
        "q": [0.3, 0.9], "phi": [-90.0, 90.0],
        "center_x": [-0.2, 0.2], "center_y": [-0.2, 0.2],
    },
)
mppl4 = MassProfile(
    "MPPL_OFFSET",
    prior={
        "m": 4,
        "a_m": [0.0, 0.03],
        "delta_phi_m": [0.0, 10.0, -20.0, 20.0],
    },
)
mppl4.phi_ref = epl.phi
mppl4.gamma = epl.gamma
mppl4.center_x = epl.center_x
mppl4.center_y = epl.center_y
mppl4.b = epl.theta_E

profiles = LensProfileCollection(lens_mass=[epl, mppl4])
```

At every likelihood evaluation, the profile uses
`phi_m = phi_ref + delta_phi_m`.  For `m=4`, use a narrow offset prior around
zero to avoid the 90-degree phase periodicity.  The same
`mppl4.phi_ref = epl.phi` link also works when the EPL is declared with
native `e1`/`e2`: in that case `phi` is derived internally as
`0.5 * atan2(e2, e1)` and is used only for the link.

## 2. 数据 API

### 从独立 FITS 文件读取

```python
data = SingleBandData.from_fits(
    image_path="data.fits",
    noise_path="noise.fits",
    psf_path="psf.fits",
    pixel_scale=0.05,
    psf_supersampling_factor=1,
    crop_size=120,
    background_subtract={"num_pixels": 10, "corner": "upper left"},
    source_arc_mask_path="mask_1.fits",
    contaminate_mask_path="mask_out.fits",
)
```

### 从一个多 HDU FITS 文件读取

```python
data = SingleBandData.from_fits_hdus(
    "observation.fits",
    pixel_scale=0.05,
    image_hdu=0,
    noise_hdu="NOISE",
    psf_hdu="PSF",
)
```

### 直接使用数组

```python
data = SingleBandData(
    image=image_array,
    noise=noise_array,
    psf=psf_array,
    pixel_scale=0.05,
)
```

### 常用数据方法

```python
data.show(scale="linear", save_path="input.png")
data.save("results/data")

mask = data.set_source_arc_mask_from_snr(
    threshold=2.0,
    smoothing_sigma_pixels=10.0,
    dilate_pixels=2,
    save_path="source_mask.fits",
)

image = data.likelihood_image
noise = data.likelihood_noise
mask = data.likelihood_mask
```

### 均匀 exposure time 的 Poisson 修正

若图像和模型的单位都是电子计数率（例如 `e-/s`），可不用固定
`noise` map，而是给定背景 RMS（同为 `e-/s`）和统一曝光时间（秒）：

```python
data = SingleBandData.from_fits(
    "image.fits", None, "psf.fits",
    pixel_scale=0.03,
    background_rms=0.012,  # e-/s
    exposure_time=1200.0,  # s
)
```

似然采用模型依赖的 Gaussian--Poisson 方差
`background_rms**2 + maximum(model, 0) / exposure_time`。`noise` map 与
`background_rms`/`exposure_time` 两种输入互斥；原有的 `noise` map 接口完全保留。
当前只支持标量、空间均匀的 exposure time，暂不支持 variance boost map。

### 采样 background RMS

若背景 Gaussian RMS 本身不确定，可令它成为一个全图共享的 SVI/HMC
参数。此模式仍需要已知的曝光时间：

```python
data = SingleBandData.from_fits(
    "image.fits", None, "psf.fits",
    pixel_scale=0.03,
    exposure_time=1200.0,
    background_rms_prior={
        "kind": "log_uniform",
        "low": 5e-5,
        "high": 2e-4,
    },
)
```

简写 `background_rms_prior=[5e-5, 2e-4]` 等价于上述 LogUniform prior。

SVI/HMC 的 `kwargs_result.json` 会在 `likelihood_parameters.background_rms`
记录该参数的后验代表值；将该结果作为 `initialize(init_params_path=...)`
的输入时会自动恢复，供 HMC 初始状态及其回退路径使用。
结果参数中会包含 `background_rms`。它与固定 `noise` map、固定
`background_rms` 两种输入均互斥；目前仅支持 `SingleBandModel`。

## 3. Profile API

### Mass 和 light profiles

```python
mass = MassProfile("SIE", prior={...})
light = LightProfile("SERSIC_ELLIPSE", prior={...})

# 一次定义多个 profile
mass_components = MassProfile(
    ["EPL", "SHEAR"],
    prior=[epl_prior, shear_prior],
)
```

### 多个点源

```python
point_prior = {
    "ra": [0.0, 0.03, -0.1, 0.1],
    "dec": [0.0, 0.03, -0.1, 0.1],
    "amp": [2.0, 0.2],
}
point_sources = PointSourceProfile(
    ["SOURCE_POSITION"] * 2,
    prior=[point_prior] * 2,
)
profiles = LensProfileCollection(point_source=point_sources)
```

批量构造返回 `ProfileCollection`；两个源的参数分别采样，配置也分别复制。
如果已知两个源的位置不同，可用 `prior=[first_prior, second_prior]` 分别指定。
`amp` 的两项是对数正态分布的 `[log_loc, log_scale]`，所以上例的振幅中位数为 `exp(2)`。

### EPL/SIE 的轴比和方向

EPL 和 SIE 推荐直接使用 `q` 和 `phi`：

```python
mass = MassProfile(
    "EPL",
    prior={
        "theta_E": [0.2, 0.8],
        "gamma": [1.2, 2.8],
        "q": [0.6, 0.9],
        "phi": [80.0, 100.0],
        "center_x": [0.0, 0.1, -0.3, 0.3],
        "center_y": [0.0, 0.1, -0.3, 0.3],
    },
)
```

`q` 是短轴/长轴比，必须满足 `0 < q <= 1`。`phi` 的单位是度，
从模型坐标的 `+x` 轴逆时针测量；因此 `phi=90` 表示长轴沿 `+y` 方向。
模型内部自动转换为 Herculens 使用的 `e1/e2`。旧的 `e1/e2` 输入仍然兼容，
但同一个 profile 不能同时提供两套参数。

### 修改 prior 或当前值

```python
mass.set_prior(theta_E=[1.0, 0.2, 0.2, 2.5])
mass.set_value(theta_E=1.05)

mass.theta_E.prior = [1.0, 0.2, 0.2, 2.5]
mass.theta_E.value = 1.05

print(mass.priors)
print(mass.values)
```

### 参数链接

把一个参数赋值为另一个 `Parameter` 即可建立链接：

```python
source.center_x = mass.center_x
source.center_y = mass.center_y

# 等价写法
source.center_x.link_to(mass.center_x)
```

被链接参数不作为独立采样参数。

### 从已有结果固定初始化

在构建模型之前调用 `initialize_from()`。`components` 选择当前组内唯一的
profile 名称；有重复名称时用从 0 开始的 `component_idx`。两个选择器不能同时使用，
省略两者会固定所有 profile。所选 profile 的参数名必须完全一致，缺失或多余都会报错；
未选中的 profile 保留原先的 prior，继续采样。

```python
mass = MassProfile(["EPL", "SHEAR"], prior=[epl_prior, shear_prior])
mass.initialize_from({"EPL": epl_values}, components=["EPL"])

# 重复的 EPL 必须使用索引；只有第一个 EPL 被固定。
mass = MassProfile(["EPL", "EPL", "SHEAR"], prior=[epl_prior, epl_prior, shear_prior])
mass.initialize_from(initial_parameters, component_idx=[0])

# initial_parameters 可为整个组的有序参数列表，也可仅包含所选项的参数列表。
# kwargs_result.json 的物理成分列表始终按原始 profile 索引读取。
mass.initialize_from("previous_run/kwargs_result.json", component_idx=[0])

# LightProfile 组使用相同接口。PixelatedSource 固定物理源图，保留当前网格配置；
# 像素和正则化参数都不再采样，pixels 的二维形状必须匹配模型源网格。
source = PixelatedSource(pixel_grid=source_grid)
source.initialize_from({"pixels": source_pixels}, component_idx=[0])
```

无需专用的 mass collection，也无需在 `LensProfileCollection` 上添加此方法。
下面的旧版声明方式继续兼容：

```python
mass.initialize_from(
    "previous_run/kwargs_result.json",
    component="lens_mass",
)

mass.clear_initialization()
```

### 从多个已有结果 warm-start，但继续采样

`warm_start_from()` 只提供数值初值；它**不会**修改当前 profile 的
prior，也不会固定参数。文件可为 `kwargs_result.json`，或包含它的 run
directory。实际读取在 `model.initialize()`（以及未传 `init_params` 的
`model.run()`）时发生。

这适合把独立的 lens-light 拟合与 ring/arc 拟合拼成最终联合模型：

```python
from herculens_wrapper.api import (
    LensProfileCollection, ProfileCollection,
    LightProfile, MassProfile, PixelatedLensLight, PixelatedSource,
)

# 两个 lens-light 成分共享一个保存结果；顺序必须与原拟合一致。
lens_light = ProfileCollection([
    LightProfile("SERSIC_ELLIPSE", prior=bulge_prior),
    PixelatedLensLight(scale_factor=lens_scale, matern_prior=disk_prior),
]).warm_start_from(
    "lens_light_pixelated_svi/run_0", component="lens_light",
)

# 可分别来自另一轮 ring/arc 的结果。
lens_mass = MassProfile("SIE", prior=mass_prior).warm_start_from(
    "ring_pixelated_hmc", component="lens_mass",
)
source_light = PixelatedSource(
    pixel_grid=source_grid, pixelated_prior=source_prior,
).warm_start_from("ring_pixelated_hmc", component="source_light")

profiles = LensProfileCollection(
    lens_mass=lens_mass,
    lens_light=lens_light,
    source_light=source_light,
)
```

`ProfileCollection(...).warm_start_from(...)` 是多成分（例如 parametric +
pixelated lens light）的推荐写法。单一成分可直接调用
`profile.warm_start_from(...)`。所有当前 profile 的顺序和 pixel grid 必须与
各自保存结果一致；否则 `initialize()` 会给出具体 latent-site shape 错误。
使用 `clear_warm_start()` 可撤销声明。

### 固定 profile 或部分参数

```python
fixed_all = profiles.freeze()

fixed_light = profiles.with_fixed(lens_light=True)

fixed_centers = profiles.with_fixed(
    lens_mass={0: ["center_x", "center_y"]},
)

fixed_values = profiles.with_fixed(
    lens_mass={0: {"center_x": 0.0, "center_y": 0.0}},
)
```

### 查看完整 profile 配置

```python
print(profiles.configuration)
print(profiles.priors)
print(profiles.values)
```

## 4. MPPL multipole

推荐直接输入 `a_m` 和 `phi_m`。模型使用
`cos[m(theta - phi_m)]`：API 中的 `phi_m` 从模型坐标 `+x` 轴逆时针测量，
单位为度，等价方向的周期为 `360°/m`。进入 MPPL 内部计算前会自动转换为弧度。
`m` 必须是固定正整数。两元素列表
`[low, high]` 表示该区间上的均匀 prior。

`MPPL(m=1)` 支持自由采样 `gamma`，包括穿过 `gamma=2`。
令 `p=3-gamma`，其势函数采用连续规范：
`psi_1 = b**(gamma-1) * a_1 * r*cos(theta-phi_1) * p/(p+1)`
`* log(r) * exprel((p-1)*log(r))`，其中 `exprel(z)=expm1(z)/z`，
零点用 Taylor 展开计算，保留正确的 `gamma` 梯度。
半径以 arcsec 表示，对数的参考尺度固定为 1 arcsec；
`gamma=2` 时连续回到 `a_1*b*r*log(r)*cos(theta-phi_1)/2`。
实现使用 Cartesian dipole 与已有的微小半径软化，以避免中心角度奇点。

这个规范从旧的非等温 `m=1` 解中减去线性势，去掉发散的常量偏折；
在远离软化中心处保留同一个密度／剪切扰动。`MPPL_OFFSET(m=1)` 同样采用该解。
旧的非等温 `m=1` 拟合结果若继续使用，需要同步平移源坐标；
建议新采样重新初始化，避免直接沿用旧规范下的源位置或源像素图。
`m=3,4` 的势函数保持原公式。可运行 `utils/validate_mppl.py` 验证密度与导数。

```python
epl = MassProfile("EPL", prior=epl_prior)

multipole = MassProfile(
    "MPPL",
    prior={
        "m": 4,
        "a_m": [0.02, 0.01, 0.0, 0.10],
        "phi_m": [0.0, 10.0, -45.0, 45.0],
    },
)

# MPPL 与主 EPL 共用几何/斜率参数
multipole.gamma = epl.gamma
multipole.center_x = epl.center_x
multipole.center_y = epl.center_y
multipole.b = epl.theta_E

profiles = LensProfileCollection(
    lens_mass=[epl, multipole],
    source_light=source,
)
```

例如，对 `m=1` 将方向限制在 80°–100°：

```python
"phi_m": [80.0, 100.0]
```

如果需要把方向固定为单一角度，应使用标量：

```python
"phi_m": 90.0
```

也支持等价的 `e_x`、`e_y` 输入，但不能与 `a_m`、`phi_m` 同时使用：

```python
multipole = MassProfile(
    "MPPL",
    prior={
        "m": 4,
        "e_x": [0.01, 0.01, -0.1, 0.1],
        "e_y": [0.01, 0.01, -0.1, 0.1],
    },
)
```

### EPL plus elliptical m=3,4 multipoles (`EPL_MULTIPOLE_M3M4_ELL`)

`EPL_MULTIPOLE_M3M4_ELL` is the wrapper's JAX-compatible adaptation of the
lenstronomy/JAXtronomy joint profile. It includes the EPL and both elliptical
perturbations in one mass component:

```python
from herculens_wrapper.api import MassProfile, LensProfileCollection

epl_m3m4 = MassProfile("EPL_MULTIPOLE_M3M4_ELL", prior={
    "theta_E": [0.5, 2.0], "gamma": [1.6, 2.4],
    "q": [0.3, 0.9], "phi": [-90.0, 90.0],
    "center_x": [-0.2, 0.2], "center_y": [-0.2, 0.2],
    "a3_a": [-0.02, 0.02], "delta_phi_m3": [-15.0, 15.0],
    "a4_a": [-0.02, 0.02], "delta_phi_m4": [-15.0, 15.0],
})
profiles = LensProfileCollection(lens_mass=[epl_m3m4])
```

`gamma` is sampled freely for the EPL. The perturbations remain isothermal,
with convergence proportional to `1/R`, and do not receive `gamma`. Both terms
share the EPL center, axis ratio, and reference direction. API angles are in
degrees; `delta_phi_m3` and `delta_phi_m4` are eccentric anomalies relative to
the EPL major axis. Amplitudes are dimensionless and become
`a_m = a*_a * theta_E` internally. Native `e1`, `e2` may replace `q`, `phi`.

The local circular fallback evaluates the perturbation in the reference
ellipse's frame, preserving its orientation and consistency between the
potential, deflection, and Hessian as `q` approaches one.

To reproduce the checks against a local lenstronomy source checkout, run
`python utils/validate_epl_m3m4_ell.py --reference-root ../lenstronomy` in the
Herculens environment. This checks potential, deflection, and Hessian values,
the circular limit, derivatives through `gamma=2`, and public API sampling.
The report is saved to `results/epl_m3m4_validation/validation.json`.

### JAXtronomy EPL plus elliptical multipoles (`EPL_MULTIPOLE_M1M3M4_ELL`)

`EPL_MULTIPOLE_M1M3M4_ELL` is the direct JAXtronomy-style combination of an
EPL and its elliptical `m=1`, `m=3`, and `m=4` perturbations.  It is one
mass component; do not add a separate EPL or link geometry to other terms:

```python
epl = MassProfile("EPL_MULTIPOLE_M1M3M4_ELL", prior={
    "theta_E": [0.5, 2.0], "gamma": [1.6, 2.4],
    "q": [0.3, 0.9], "phi": [-90.0, 90.0],
    "center_x": [-0.2, 0.2], "center_y": [-0.2, 0.2],
    "a1_a": [-0.02, 0.02], "delta_phi_m1": [-15.0, 15.0],
    "a3_a": [-0.02, 0.02], "delta_phi_m3": [-15.0, 15.0],
    "a4_a": [-0.02, 0.02], "delta_phi_m4": [-15.0, 15.0],
})
profiles = LensProfileCollection(lens_mass=[epl])
```

All delta angles in the API are degrees and are eccentric anomalies measured
from the EPL semi-major axis, not sky position angles.  Each dimensionless
amplitude becomes the physical elliptical-multipole amplitude
`a_m = a*_a * theta_E` internally.

`mass_profile_convergence.png` automatically expands this joint profile into
one total-model row and separate `EPL`, `m=1`, `m=3`, and `m=4` rows.  Each
row contains a convergence map, a magnification map, and a radial convergence
profile.  The convergence maps add exactly to the joint profile.  The
multipole magnification panels are their *isolated* lensing responses; only
the total-model row has physical critical lines and the full-model
magnification.

The same diagnostic also expands independently declared mass components such
as `EPL + MPPL(m=1) + MPPL(m=3)`.  A `SHEAR` component remains only in the
total-model row: its convergence is identically zero, while its physically
meaningful effect is already present in the total critical lines and
magnification.

The total-model row marks the effective Einstein radius
`R_E_eff = sqrt(tangential critical curve area / pi)` in arcsec. This includes
all mass components and external shear and can differ from the EPL/SIE
`theta_E` parameter. Open, radial, or edge-truncated critical curves are
excluded; an unavailable radius has a status and reason in
`lens_mass_parameters.json`, alongside the mass parameter conversions.
These derived quantities use angular scales and dimensionless lensing
parameters; no redshift, cosmology, physical-mass, or kpc conversion is made.
There is no separate convergence JSON output. The plotted percentile band
describes angular variation within each radial bin, not posterior uncertainty.
The figure omits the parameter conversion footer, and `mass_light_overlay.png`
labels its convergence contours with their numerical κ values.

### SIE elliptical multipole with an offset phase (`ELL_MPPL_OFFSET`)

`ELL_MPPL_OFFSET` is a standalone elliptical multipole for an **SIE**
reference lens.  It deliberately has no `gamma`: link its reference geometry
to a companion `SIE`, whose slope is fixed to 2.  `delta_varphi_m` and
`phi_ref` are degrees in the API; the former is an eccentric anomaly from the
reference ellipse semi-major axis, not a sky PA.

```python
sie = MassProfile("SIE", prior={
    "theta_E": [0.5, 2.0],
    "q": [0.3, 0.9], "phi": [-90.0, 90.0],
    "center_x": [-0.2, 0.2], "center_y": [-0.2, 0.2],
})
ell_m4 = MassProfile("ELL_MPPL_OFFSET", prior={
    "m": 4,
    "a_m_frac": [-0.05, 0.05],
    "delta_varphi_m": [0.0, 10.0, -20.0, 20.0],
})
ell_m4.q = sie.q
ell_m4.phi_ref = sie.phi
ell_m4.center_x = sie.center_x
ell_m4.center_y = sie.center_y
ell_m4.r_E = sie.theta_E

profiles = LensProfileCollection(lens_mass=[sie, ell_m4])
```

Only `m=1`, `m=3`, and `m=4` are supported.  Supply exactly one of `a_m`
(arcsec) or `a_m_frac` (dimensionless).  Do not add `gamma`; the profile is
not a generalized-EPL elliptical multipole.

### Legacy note

`ELL_MPPL_OFFSET` supersedes the earlier `ELL_MPPL` public name.  The older
`ELL_MPPL` and `EPL_M1M3M4` public profile names are not registered.

## 5. Pixelated source

```python
from herculens_wrapper.api import PixelatedSource

source = PixelatedSource(
    pixel_grid={
        "grid_kind": "uniform",  # 或 ray_transformed_uniform
        "pixel_grid_shape": 80,
        "pixel_interpol": "fast_bilinear",
        "pixel_scale_factor": 0.5,
        "grid_center": (0.0, 0.0),
        "grid_shape": (2.0, 2.0),
        "rtu_polynomial_order": 11,
    },
    pixelated_prior={
        "prior_type": "matern",
        "regul_strengths": (3.0, 3.0),
        "positive": True,
    },
)
```

`prior_type` 支持 `matern`、`wavelet_sparsity` 和 `wavelet_penalty`。

### Parametric + pixelated light

Lens light 和 source light 都可以同时包含 parametric profile 与一个
pixelated profile；各分量的亮度会相加：

```python
from herculens_wrapper.api import PixelatedLensLight, PixelatedSource

profiles = LensProfileCollection(
    lens_mass=lens_mass,
    lens_light=[
        lens_bulge,  # 例如 LightProfile("SERSIC_ELLIPSE", ...)
        PixelatedLensLight(
            scale_factor=1.0,
            matern_prior={"positive": True},
        ),
    ],
    source_light=[
        source_core,  # 例如 LightProfile("SERSIC_ELLIPSE", ...)
        PixelatedSource(
            pixel_grid={"pixel_grid_shape": 80},
            pixelated_prior={"prior_type": "matern", "positive": True},
        ),
    ],
)
```

每个 light block 目前最多包含一个 `PIXELATED` profile，但可以同时包含任意数量的
parametric profiles，且 `PIXELATED` 可以位于列表中的任意位置。RTU source grid 目前仍要求
source light 中只有 `PixelatedSource`；uniform/adaptive pixel grid 支持上述混合模型。

## 6. SingleBandModel

### 创建和查看模型

```python
model = SingleBandModel(
    profiles=profiles,
    observation=data,
    numerics={
        "supersampling_factor": 1,
        "supersampling_convolution": False,
    },
    source_grid_scale=1.0,
    likelihood_scale=1.0,
)

print(model.configuration())
print(model.describe())
print(model.num_sampling_parameters)
```

### 初始化

```python
initial = model.initialize(seed=42)

# 按成分从旧模型的 kwargs_result.json warm start；也可传结果目录。
# 这里的 mass 参数仍然是自由参数。新模型多出的参数保留 init_to_median 初值，
# 旧文件多出的参数会被忽略。省略 components 时加载所有匹配的成分。
initial = model.initialize(
    seed=42,
    init_path="previous_svi/run_0/kwargs_result.json",
    components=["lens_mass"],
)
result = model.run(SamplerConfig.svi(max_iterations=5000), init_params=initial)

# 也可以直接交给 run；n_runs>1 时各次运行分别按自己的 seed 初始化。
result = model.run(
    SamplerConfig.svi(max_iterations=5000),
    save_path="new_svi",
    n_runs=3,
    init_path="previous_svi/run_0",
    components=["lens_mass", "lens_light"],
)

# 从以前的 SVI 结果初始化
initial = model.initialize(
    seed=42,
    init_params_path="previous_svi/run_0",
    pixelated_init_match="image",
    num_iterations_warmup=2000,
)

# 跨波段：仅以 F277W 的 mass 结果 warm-start F150W。
# mass 仍是 F150W SVI 的自由参数；不会继承 F277W source/light。
initial = model.initialize(
    seed=42,
    init_lens_mass_path="F277W/pixelated_svi/run_0",
    pixelated_init_match="image",
    num_iterations_warmup=2000,
)

# 同一件事也可直接交给 run（包括 n_runs>1 的独立 SVI restarts）。
result = model.run(
    SamplerConfig.svi(max_iterations=5000),
    save_path="F150W/pixelated_svi",
    init_lens_mass_path="F277W/pixelated_svi/run_0",
    pixelated_init_match="image",
    num_iterations_warmup=2000,
)
```

### 初始模型图

```python
model.plot_initial_model(
    scale="linear",
    save_path="initial_model.png",
)

model.plot_initial_source(
    scale="linear",
    save_path="initial_source.png",
)
```

### 载入已有结果

```python
model.load("previous_svi/run_0", seed=42)
result = model.get_results(random_seed=42)
```

如果给出包含多个 `run_i` 的目录，`load()` 会选择最高 likelihood 的 run。

### 单波段尘埃屏与像素化源

`SingleBandModel` 可以与 `PixelatedSource` 一起使用 `ExtinctionScreen`。
尘埃屏位于像平面，乘在已透镜化的背景源上，然后计算 PSF 卷积和前景透镜光。
尘埃屏的形状和位置由输入指定。`peak_av` 传标量时固定峰值，传上下限时由 SVI 联合推断峰值和源光。
使用单节点 `(1.0, 1.0)` 时，峰值以观测波段的星等表示。

```python
from herculens_wrapper.api import ExtinctionScreen, SamplerConfig, SingleBandModel

screen = ExtinctionScreen(
    bandpass={"VIS": [(1.0, 1.0)]},
    peak_av=(0.0, 3.0),
    center_x=0.0425,
    center_y=-0.0626,
    angle_deg=119.56,
    fwhm=0.224,
    scale_length=1.2,
    along_profile="gaussian",
)
model = SingleBandModel(
    profiles=profiles,  # LensProfileCollection with PixelatedSource
    observation=data,
    extinction=screen,
    numerics={"supersampling_factor": 4},
)
result = model.run(SamplerConfig.svi(max_iterations=2200, num_particles=2), save_path="vis_svi")
result.output(include_corner=False)
extinction_mag = result.get_extinction_map()["extinction_mag"]
```

当尘埃屏只定义一个波段时，模型自动选用该波段。定义多个波段时，通过 `extinction_band` 指定。
`angle_deg` 从像平面 `+x` 朝 `+y` 计，长度以角秒表示。
`extinction_map.fits` 包含原生像素中心处的卷积前消光和 `TRANSMISSION` 扩展。
未被弧覆盖的区域由输入尘埃模板和拟合峰值给出。

从本仓库目录运行 [VIS 模拟脚本](scripts/fit_vis_dust_svi.py)。

```bash
python scripts/fit_vis_dust_svi.py --out ../euclid_disc_refit/wrapper_svi_vis
python scripts/fit_vis_dust_svi.py --free-mass --cases 10 --out ../euclid_disc_refit/wrapper_svi_vis_free_mass
python scripts/fit_vis_dust_svi.py --free-mass --ignore-dust --cases 10 --out ../euclid_disc_refit/wrapper_svi_vis_free_mass_no_dust
```

默认使用工作区已有的模拟 FITS 和 COOLEST 模型，路径也可通过 `--mock` 和 `--coolest` 指定。
第一条命令固定输入质量模型，拟合三组图像。第二条命令允许质量尺度、椭率、中心和外剪切变化，密度斜率固定为 2。
第三条命令对同一张 1.0 mag 模拟图关闭尘埃屏，保留第二条命令的质量参数设置。
汇总 JSON 中的星等是注入实验参考视线 A 上的 `A_VIS`，它等于屏峰值乘以该位置的模板值。

相对消光可以用 `RelativeExtinctionScreen` 表示。给定像平面弧段的矩形边界和有效波段，拟合弧段内外的消光差。区域外定义零点，`peak_av` 允许正负值。例子中的长度单位为角秒，消光单位为 VIS mag。

```python
from herculens_wrapper.api import RelativeExtinctionScreen

relative = RelativeExtinctionScreen(
    bandpass={"VIS": [(1.0, 1.0)]},
    peak_av=(-1.5, 1.5),
    x_bounds=(-0.45, 0.45),
    y_bounds=(0.40, 1.10),
)
```

把 `relative` 传给 `SingleBandModel(extinction=relative, ...)`。区域边界在 PSF 卷积前应用，背景源仍然由所有像共享。

二维模型可以通过 `SingleBandModel(extinction=PixelatedExtinctionMap(...))` 使用。
`prior_type="cholesky"` 配合 `signed=True` 可以拟合有符号的相对消光；
`ring_mask` 选取原生 (x,y) 网格上的自由节点，其余节点固定为零。
若盘外节点已作为零点，设 `zero_anchor_sigma=None`。在亚像素网格上做线性插值并应用透射率，然后卷积 PSF。
若希望区内所有像素都有可变相对消光值，可以用 `mean_zero_reference=True`，并给出包含于 `ring_mask` 的 `anchor_mask`。参考节点的平均值固定为零，各个节点仍可变化。

### 像素化尘埃图（单波段与多波段推荐 API）

`PixelatedExtinctionMap` 提供 4 个便捷构造器和统一的 `posterior_av_maps(...)` 后验提取接口，同时支持在 `build_bandpass_map(..., law="ccm89", r_v=...)` 与 `extinction_curve(..., r_v=...)` 中自定义 CCM89 的 $R_V$：

```python
from herculens_wrapper.api import PixelatedExtinctionMap, build_bandpass_map

# 1. 基于真实滤光片曲线和透镜红移构建通带积分消光系数（支持任意 CCM89 R_V）
bandpass = build_bandpass_map(
    {"F090W": "F090W.dat", "F115W": "F115W.dat", "F150W": "F150W.dat", "F277W": "F277W.dat"},
    law="ccm89", r_v=1.8, z_lens=1.535,
)

# 2. 推荐默认：自适应超参数 FFT Matérn GP（自动学习相关长度 rho 与幅度 sigma）
screen = PixelatedExtinctionMap.from_matern_fft(
    bandpass=bandpass, grid_shape=(41, 41), pixel_scale=0.06, anchor_mask=ring_mask,
)

# 其他可选像素化尘埃先验：
# - 环内各向同性 / 各向异性 Cholesky Matérn-3/2 GP：
#   PixelatedExtinctionMap.from_cholesky(..., ring_mask=ring_mask, corr_length=0.28, corr_length_minor=0.11, anisotropy_pa_deg=-35.0)
# - 环内保边 Huber-TV 正则：
#   PixelatedExtinctionMap.from_huber_tv(..., ring_mask=ring_mask, tv_weight=4.0, tv_delta=0.08)
# - 自动盘面穿盘区非负 Cholesky GP（适用于清晰侧向/倾斜盘）：
#   PixelatedExtinctionMap.from_disc_geometry(ring_mask=ring_mask, disc_center=(x0, y0), disc_e1=e1, disc_e2=e2, disc_r_eff=re, ...)

# 3. 统一提取 SVI/HMC 后验的 2D A_V(y, x) 地图（中位数、68% 区间、逐样本 draws）
av_post = screen.posterior_av_maps(posterior_samples)
av_median, av_half68 = av_post["median"], av_post["half68"]
```

## 7. SVI

### 单次 SVI

```python
sampler = SamplerConfig.svi(
    max_iterations=5000,
    learning_rate=1e-2,
    init_scale=0.1,
    loss_kind="trace_elbo",
    num_particles=10,
    random_seed=42,
)

result = model.run(
    sampler,
    init_params=initial,
    save_path="svi/run_0",
)
result.output()
```

### 多次串行 SVI

```python
results = model.run(
    sampler,
    save_path="svi",
    n_runs=4,
    parallel=False,
)
results.output("svi")
```

### 多 GPU/MIG 并行 SVI

```python
results = model.run(
    sampler,
    save_path="svi",
    n_runs=4,
    parallel=True,
    gpus=["0", "1"],
    # MIG 也可写为 ["MIG-...", "MIG-..."]
)
results.output("svi")
```

每个 restart 保存到 `svi/run_i`。

## 8. HMC/NUTS

HMC 需要先从已有 SVI 结果初始化。

```python
initial = model.initialize(
    seed=42,
    init_params_path="svi/run_0",
    num_iterations_warmup=0,
)

hmc = SamplerConfig.hmc(
    num_warmup=1000,
    num_samples=1000,
    num_chains=4,
    checkpoint_interval=250,
    chain_method="parallel",
    progress_bar=True,
    disable_gibbs=False,
    hmc_batch_size=128,
    random_seed=42,
)

result = model.run(
    hmc,
    init_params=initial,
    save_path="hmc",
)
result.output()
```

`hmc_batch_size`（默认 32，正整数）控制 HMC 后处理每批在 GPU 上计算的
posterior draws 数，包括中间诊断图和最终逐像素中位数图像，单波段和多波段均适用。
可按显存容量调整，例如 32、64、128 或 256；较大的批量可能提高吞吐量，
也会增加显存需求。它不会改变 `num_samples`、`num_chains`、`checkpoint_interval`
或参与中位数计算的样本集合。

多 GPU/MIG HMC 使用 `chain_method="parallel"`，每条 chain 占用一个可见 JAX device。
以下用 `fit_lens.py` 代表调用 `model.run()` 的建模脚本。启动脚本前设置可见设备。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python fit_lens.py
```

两张 GPU 各运行两条链时，使用混合模式；`num_chains` 是总链数：

```python
hmc = SamplerConfig.hmc(
    num_warmup=1000,
    num_samples=3000,
    num_chains=4,
    chain_method="hybrid",
    chains_per_device=2,
    progress_log_interval=50,
)
```

启动时使用 `CUDA_VISIBLE_DEVICES=8,9 python fit_lens.py`。混合模式使用
`pmap(vmap(...))`，跨设备分配链，并在每张设备内向量化。NUTS 和
Gibbs-within-HMC 均接入该模式，posterior 和 checkpoint 仍保存在同一个运行目录，
对外保留四条独立链。总链数必须能被每设备链数整除，且可见 JAX device 数足够；
不足时明确报错。混合模式关闭进度条，默认使用文字报告 warmup 和 sampling 进度，
每个阶段每 50 次迭代更新一次，并在阶段结束时报告完成。文字进度取所有设备均已
完成的迭代数，sampling 显示本次目标内的累计 draws/chain，续跑时接上已完成数量。
编译、初始化或迭代较慢时，每 30 秒提示一次已用时间和最近进度；该等待提示不代表
已经完成了新的迭代。`progress_log_interval=0` 可关闭文字进度。
每批采样和 checkpoint 日志仍保留。
每张 GPU 的显存需要容纳两条链，实际速度与显存用量需在服务器上验证。
默认 `auto`、`parallel`、`vectorized` 的选择逻辑保持原样。

### 恢复中断的 HMC

```python
hmc = SamplerConfig.hmc(
    num_samples=2000,  # 恢复后希望达到的总样本数/chain
    num_chains=4,
    checkpoint_interval=250,
    chain_method="parallel",
)

result = model.resume_hmc(hmc, save_path="hmc")
result.output()
```

### 载入 HMC posterior

```python
model.load_hmc("hmc", hmc_batch_size=128)
result = model.get_results(random_seed=42)
result.output()

metrics = model.recompute_hmc_metrics("hmc", hmc_batch_size=128, write=True)
```

若 HMC 已完成但在整理输出时显存不足，可以在相同的模型声明下使用上述
`load_hmc()` / `get_results()` / `output()` 重新生成结果，已有 posterior 不会重新采样。
`load_hmc(..., hmc_batch_size=...)` 的设置会传递到 `get_results()` 和结果输出。
单波段结果也可以用 `result.output(hmc_batch_size=64)` 或
`result.metrics(hmc_batch_size=64)` 覆盖后续计算的批量；已有缓存直接复用。

## 9. Result API

HMC 的 `lens_mass_parameters.json` 会逐个联合后验样本计算质量参数、形状和
多极项转换，以及总切向临界曲线面积定义的 effective Einstein radius。
数值字段使用后验中位数，`uncertainties` 中保留约 68.27% 等尾区间的
`median`、`lower`、`upper`、`error_minus` 和 `error_plus`；数组参数逐元素处理，
固定参数的上下误差为零。角度按其物理周期展开后计算区间。
`reference_model` 保留原来在传入 kwargs（通常是逐参数后验中位数）处的计算。
如果部分样本没有图像范围内完整闭合的切向临界曲线，Einstein-radius 区间仅针对
有效样本，并在 `einstein_radius.posterior` 中明确记录有效数、失败数和条件筛选。
计算使用全部样本，设备批量由 `hmc_batch_size` 控制；SVI 保留原有点估计输出。

### 路径和标准输出

```python
print(result.run_directory)
print(result.log_path)

# 沿用 model.run(save_path=...) 的目录
products = result.output()

# 保留旧接口：显式指定其他输出目录
products = result.output("other_output")
```

`result.output()` 写出的 `modeling_result.fits` 包含 `MEDIAN_MODEL`、
`IMAGE_DATA`、`NOISE_MAP`、`PSF`、`LENS_LIGHT` 和 `SOURCE_PLANE` 扩展，
以及已有的掩膜。`PSF` 保留输入核，`PSFSSAMP` 记录其相对图像像素的超采样倍数。
`SOURCE_PLANE` 的物理坐标保存在 `SOURCE_X`/`SOURCE_Y`；RTU 网格则使用
`SOURCE_X_CORNERS`/`SOURCE_Y_CORNERS`。源平面数值以图像像素通量为单位。

`SUMMARY` 头关键字注明图像汇总方式：SVI 的 `GUIDEMED` 表示在 guide 的
中值参数处计算图像；HMC 的 `PIXMED` 表示对每次后验抽样生成的图像逐像素取
中值。HMC 的 `MEDIAN_MODEL`、`LENS_LIGHT` 和 `SOURCE_PLANE` 都采用后者，
它们不是最大 log likelihood 样本的图像。没有后验中值的单点优化结果仍使用
`BEST_FIT_MODEL`（`SUMMARY=PARAMSET`）。

### 数值结果

```python
parameters = result.parameters
samples = result.samples       # HMC posterior；SVI 通常为 None
loss = result.loss_history
metrics = result.metrics()
source = result.get_source_plane()
rays = result.get_source_plane_ray_tracing()
convergence = result.mass_component_convergence()
```

HMC 的 `chi2_median`、`log_likelihood_median`、`bic_physical_median` 和
`reduced_chi2_median` 统一使用逐像素后验中位数图像，与 `composite.png` 和
`MEDIAN_MODEL` 一致，不再使用逐参数中位数生成的图像。若噪声依赖模型，
在该中位数图像上计算噪声；噪声的自由参数使用后验参数中位数。
图像中位数通常不对应一个真实参数向量，因此其 `log_probability_median`
及 `log_prior_and_penalties_median` 为 `None`。

`max_log_likelihood` 遍历所有保留的 HMC 样本，计算含 Gaussian normalization
和 `likelihood_scale` 的观测 likelihood，再取最大值；`chi2_max_loglike` 和
`bic_physical_max_loglike` 使用同一个样本。它不按 posterior（含先验）选样本，
也不按中位数参数或最小 χ² 选样本。`max_loglike_sample_index` 为扁平样本的
零起始索引。χ² 本身不乘 `likelihood_scale`。

两类 BIC 均沿用 `k_physical * ln(N_data) - 2 * log_likelihood`。
图像中位数的 BIC 是该汇总图像的诊断指标；用于基于拟合参数的模型比较时，
应使用 `bic_physical_max_loglike`。输出的 `MEDIAN_METRIC_BASIS` 和
`LIKELIHOOD_SCALE` 记录计算方式。旧结果可用
`model.recompute_hmc_metrics(run_directory, write=True)` 更新。

### 保存和绘图

```python
result.save_parameters("parameters.json")
result.save_metrics("metrics.json")
result.save_history("loss.json")
result.save_svi_guide("guide.pkl")

result.plot_best_fit(save_path="best_fit.png")
result.plot_loss_curve(save_path="loss.png")
result.plot_image_plane(save_path="image_plane.png")
result.plot_composite(save_path="composite.png")
result.plot_source_plane(save_path="source_plane.png")
result.plot_source_plane_ray_tracing(save_path="source_plane_ray_tracing.png")
result.plot_corner(save_path="corner.png")
result.plot_mass_profile_convergence(save_path="convergence.png")
```

`result.output()` 自动生成 `source_plane_ray_tracing.png`：左侧显示图像平面
的 source arc mask，中间显示所有原生图像像素反投射到源平面的位置，右侧
放大源重建区域。橙色为 mask 选中的光线，灰色为未选中的光线，青色空心点
为 mask 边缘的光线，青色虚线为实际源网格边界。背景显示完整源光分布，保留
mask 的孔洞和不相连区域；它不会按反投射边界构造多边形来裁剪源图像。
HMC 使用后验中值源图像和代表性的中值质量参数，这些点不是光线位置的后验分布。

初始化快照在采样开始前保存。`model.run(..., save_path=...)` 和初始模型绘图
都会写出 `kwargs_init.json` 及初始 pixel FITS；恢复 HMC 时保留已有快照。
也可以在初始化完成时立即保存，并绘制初始光线诊断：

```python
initial = model.initialize(seed=42, save_path="results/run_0")
model.plot_initial_source_ray_tracing(save_path="results/run_0/initial_source_plane_ray_tracing.png")
# 已初始化的模型也可以单独保存
model.save_initialization("results/run_0")
```

## 10. 自动 logging

不需要在 run file 中导入或配置 logging：

```python
result = model.run(sampler, save_path="results/run_0")
result.output()

print(model.log_path)   # results/run_0/log.txt
print(result.log_path)  # results/run_0/log.txt
```

`model.run()` 自动写入：

- `log.txt`
- `model_configuration.json`

串行运行同时输出到终端和日志；并行 SVI 的每个 worker 独立写入 `run_i/log.txt`。

日志自动记录 Python 启动命令（含解释器选项、脚本或 `-m` 模块及其参数）和
当前工作目录，配置快照的 `execution` 字段保留结构化参数列表与解释器路径。
并行 SVI worker 继承主进程的启动信息；每次运行或输出均在日志中追加当前操作的信息。
命令根据进程参数重新组合，无法还原 shell alias、环境变量赋值或输出重定向。
在 Jupyter/IPython 中会标记交互上下文，`command` 为 `null`，不会将 kernel
启动命令当作建模命令。

## 11. 多波段 API

```python
from herculens_wrapper.api import (
    LensProfileCollection,
    MultiBandData,
    MultiBandModel,
    MultiBandProfileCollection,
)

observations = MultiBandData(
    F150W=data_f150w,
    F277W=data_f277w,
)

shared = LensProfileCollection(lens_mass=lens_mass)

band_profiles = {
    "F150W": LensProfileCollection(
        lens_light=lens_light_f150w,
        source_light=source_f150w,
    ),
    "F277W": LensProfileCollection(
        lens_light=lens_light_f277w,
        source_light=source_f277w,
    ),
}

profiles = MultiBandProfileCollection(
    shared=shared,
    bands=band_profiles,
)

model = MultiBandModel(
    observations=observations,
    profiles=profiles,
    numerics={"supersampling_factor": 1},
)

initial = model.initialize(seed=42)
result = model.run(
    SamplerConfig.svi(random_seed=42),
    init_params=initial,
    save_path="multiband/run_0",
)
result.output()

print(model.configuration())
print(model.describe())
print(result.kwargs_by_band())
print(result.metrics())
```

### 波段独立的 lens center

```python
lens_mass.set_independent("F150W", "center_x", [-0.05, 0.02, -0.2, 0.2])
lens_mass.set_independent("F150W", "center_y", [0.03, 0.02, -0.2, 0.2])
```

任何 mass 参数都可用同一方法设为某个波段独立；未声明的其它波段仍共享：

```python
lens_mass.set_independent("F150W", "gamma", [1.8, 2.4])
```

### 从已有质量模型开始 pixelated SVI

`init_lens_mass_path` 只读取已有结果的 `kwargs_lens`，并不固定它们，
因此新联合拟合仍会重新采样全部质量参数。它可接受 single-band 或
multi-band result directory：

```python
result = model.run(
    SamplerConfig.svi(max_iterations=10_000, random_seed=42),
    save_path="F150W_F277W/pixelated_svi",
    init_lens_mass_path="F277W/parametric_svi/run_0",
    pixelated_init_match="image",
    num_iterations_warmup=2_000,
)
```

若初始化目录是联合 parametric SVI，pixelated source 还可用每个 band 的
analytic source 进行 power-spectrum 初始化：

```python
initial = model.initialize(
    init_params_path="multiband/parametric_svi/run_0",
    pixelated_init_match="source",
    num_iterations_warmup=2_000,
)
```

多次独立的 joint SVI 可直接运行：

```python
results = model.run(
    SamplerConfig.svi(random_seed=42),
    save_path="multiband/svi_restarts",
    n_runs=4,
)
results.output("multiband/svi_restarts")
```

每个 band 也可以在 `SingleBandData` 中给出自己的
`background_rms_prior` 和 `exposure_time`；这会采样独立的
`F150W/background_rms`、`F277W/background_rms` likelihood nuisance 参数。

## 12. 多次结果比较

```python
from herculens_wrapper.api import (
    MultiBandResultsCombination,
    SingleBandResultsCombination,
)

SingleBandResultsCombination(single_band_results).output("svi")
MultiBandResultsCombination(multiband_results).output("multiband_svi")
```

## 13. HMC 质量与形状的后验误差

可以直接读取保存的 HMC 文件夹，不必重建 image/source model：

```python
from herculens_wrapper.api import LensGeometry, summarize_hmc_lens

summary = summarize_hmc_lens(
    "/path/to/pixelated_hmc",
    geometry=LensGeometry(z_lens=1.53, z_source=3.417, cosmology="Planck18"),
    max_samples=2000,  # 0 表示使用全部样本；固定 seed 随机选取联合 draws
)
print(summary["summaries"])
```

需要 `hmc_samples.h5`、`kwargs_result.json`，以及当前文件夹或父文件夹中的
`model_configuration.json` / `config.json`。Joint HMC 用 `band="F277W"`
选择该 band 的中心及质量定义；`component_index` 选择报告 q/PA 的质量分量。
结果给出 median、equal-tail 68.27% credible interval 和非对称上下误差，
由每个联合 posterior draw 计算，保留参数协方差。

有 `theta_E` 参数时默认报告该参数；否则求全模型的圆孔径平均收敛度
`mean(kappa)=1` 的半径。用 `einstein_definition="mean-kappa"` 可显式选择
后者。这两种定义对于非圆模型不一定相同，也不等于 critical curve 的面积等效半径。
质量是圆孔径内所有分量的投影质量 `M_2D`；MGE 的 q/PA 数组逐个 Gaussian 报告，
不假设 composite 模型存在唯一 q/PA。PA 从模型 +x 轴逆时针计量，模 180°。

后验结果中的质量仅保留 `summaries.mass_within_theta_E_msun`，单位为太阳质量。
每个样本的积分半径和中心随该样本变化；质量包括圆孔径内全部质量分量。
`enclosed_mass_from_kwargs` 也可直接对已恢复的 native mass kwargs 调用原孔径质量 API。
