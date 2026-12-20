from __future__ import annotations

import platform
import re
import subprocess

from vramfit.models import GpuSpec

GPU_CATALOG: tuple[GpuSpec, ...] = (
    # Consumer NVIDIA GPUs (RTX 20 / 30 / 40 / 50 series)
    GpuSpec(
        key="gtx1660",
        name="GTX 1660 (6 GB)",
        vram_gb=6.0,
        usable_vram_gb=6.0,
        bandwidth_gb_s=192.0,
        fp16_tflops=10.0,
        category="consumer",
        aliases=("1660", "1660super", "1660ti"),
    ),
    GpuSpec(
        key="rtx2060",
        name="RTX 2060 (6 GB)",
        vram_gb=6.0,
        usable_vram_gb=6.0,
        bandwidth_gb_s=336.0,
        fp16_tflops=52.0,
        category="consumer",
        aliases=("2060",),
    ),
    GpuSpec(
        key="rtx3050",
        name="RTX 3050 (8 GB)",
        vram_gb=8.0,
        usable_vram_gb=8.0,
        bandwidth_gb_s=224.0,
        fp16_tflops=36.0,
        category="consumer",
        aliases=("3050",),
    ),
    GpuSpec(
        key="rtx3060",
        name="RTX 3060 (12 GB)",
        vram_gb=12.0,
        usable_vram_gb=12.0,
        bandwidth_gb_s=360.0,
        fp16_tflops=51.0,
        category="consumer",
        aliases=("3060", "rtx3060-12g", "rtx306012gb"),
    ),
    GpuSpec(
        key="rtx3060ti",
        name="RTX 3060 Ti (8 GB)",
        vram_gb=8.0,
        usable_vram_gb=8.0,
        bandwidth_gb_s=448.0,
        fp16_tflops=65.0,
        category="consumer",
        aliases=("3060ti", "rtx3060ti8gb"),
    ),
    GpuSpec(
        key="rtx3070",
        name="RTX 3070 (8 GB)",
        vram_gb=8.0,
        usable_vram_gb=8.0,
        bandwidth_gb_s=448.0,
        fp16_tflops=81.0,
        category="consumer",
        aliases=("3070", "rtx3070ti"),
    ),
    GpuSpec(
        key="rtx3080",
        name="RTX 3080 (10 GB)",
        vram_gb=10.0,
        usable_vram_gb=10.0,
        bandwidth_gb_s=760.0,
        fp16_tflops=119.0,
        category="consumer",
        aliases=("3080", "rtx308010gb"),
    ),
    GpuSpec(
        key="rtx3080ti",
        name="RTX 3080 Ti (12 GB)",
        vram_gb=12.0,
        usable_vram_gb=12.0,
        bandwidth_gb_s=912.0,
        fp16_tflops=136.0,
        category="consumer",
        aliases=("3080ti", "rtx308012gb"),
    ),
    GpuSpec(
        key="rtx3090",
        name="RTX 3090 (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=24.0,
        bandwidth_gb_s=936.0,
        fp16_tflops=142.0,
        category="consumer",
        aliases=("3090", "rtx3090ti"),
    ),
    GpuSpec(
        key="rtx4060",
        name="RTX 4060 (8 GB)",
        vram_gb=8.0,
        usable_vram_gb=8.0,
        bandwidth_gb_s=272.0,
        fp16_tflops=60.0,
        category="consumer",
        aliases=("4060", "rtx40608gb"),
    ),
    GpuSpec(
        key="rtx4060ti8",
        name="RTX 4060 Ti (8 GB)",
        vram_gb=8.0,
        usable_vram_gb=8.0,
        bandwidth_gb_s=288.0,
        fp16_tflops=88.0,
        category="consumer",
        aliases=("4060ti8", "4060ti8gb", "rtx4060ti8gb"),
    ),
    GpuSpec(
        key="rtx4060ti16",
        name="RTX 4060 Ti (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=288.0,
        fp16_tflops=88.0,
        category="consumer",
        aliases=("4060ti16", "4060ti16gb", "rtx4060ti16gb"),
    ),
    GpuSpec(
        key="rtx4070",
        name="RTX 4070 (12 GB)",
        vram_gb=12.0,
        usable_vram_gb=12.0,
        bandwidth_gb_s=504.0,
        fp16_tflops=116.0,
        category="consumer",
        aliases=("4070", "4070super"),
    ),
    GpuSpec(
        key="rtx4070tisuper",
        name="RTX 4070 Ti Super (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=672.0,
        fp16_tflops=176.0,
        category="consumer",
        aliases=("4070tisuper", "4070ti16"),
    ),
    GpuSpec(
        key="rtx4080",
        name="RTX 4080 (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=717.0,
        fp16_tflops=195.0,
        category="consumer",
        aliases=("4080", "4080super"),
    ),
    GpuSpec(
        key="rtx4090",
        name="RTX 4090 (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=24.0,
        bandwidth_gb_s=1008.0,
        fp16_tflops=330.0,
        category="consumer",
        aliases=("4090",),
    ),
    GpuSpec(
        key="rtx5070",
        name="RTX 5070 (12 GB)",
        vram_gb=12.0,
        usable_vram_gb=12.0,
        bandwidth_gb_s=672.0,
        fp16_tflops=124.0,
        category="consumer",
        aliases=("5070",),
    ),
    GpuSpec(
        key="rtx5070ti",
        name="RTX 5070 Ti (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=896.0,
        fp16_tflops=176.0,
        category="consumer",
        aliases=("5070ti",),
    ),
    GpuSpec(
        key="rtx5080",
        name="RTX 5080 (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=960.0,
        fp16_tflops=225.0,
        category="consumer",
        aliases=("5080",),
    ),
    GpuSpec(
        key="rtx5090",
        name="RTX 5090 (32 GB)",
        vram_gb=32.0,
        usable_vram_gb=32.0,
        bandwidth_gb_s=1792.0,
        fp16_tflops=419.0,
        category="consumer",
        aliases=("5090",),
    ),
    # Consumer AMD Radeon GPUs
    GpuSpec(
        key="rx7800xt",
        name="AMD RX 7800 XT (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=624.0,
        fp16_tflops=74.0,
        category="consumer",
        aliases=("7800xt",),
    ),
    GpuSpec(
        key="rx7900xt",
        name="AMD RX 7900 XT (20 GB)",
        vram_gb=20.0,
        usable_vram_gb=20.0,
        bandwidth_gb_s=800.0,
        fp16_tflops=103.0,
        category="consumer",
        aliases=("7900xt",),
    ),
    GpuSpec(
        key="rx7900xtx",
        name="AMD RX 7900 XTX (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=24.0,
        bandwidth_gb_s=960.0,
        fp16_tflops=123.0,
        category="consumer",
        aliases=("7900xtx",),
    ),
    # Apple Silicon (unified memory; macOS allocates ~75% to GPU by default)
    GpuSpec(
        key="mac16",
        name="Mac M2/M3 (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=12.0,
        bandwidth_gb_s=100.0,
        fp16_tflops=7.0,
        category="apple",
        aliases=("m1_16", "m2_16", "m3_16", "m216", "m316", "mac16gb"),
    ),
    GpuSpec(
        key="mac24",
        name="Mac M3/M4 Pro (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=18.0,
        bandwidth_gb_s=273.0,
        fp16_tflops=18.0,
        category="apple",
        aliases=("m4pro24", "m3pro24", "mac24gb"),
    ),
    GpuSpec(
        key="m3_max_36",
        name="Mac M3 Max (36 GB)",
        vram_gb=36.0,
        usable_vram_gb=27.0,
        bandwidth_gb_s=300.0,
        fp16_tflops=27.0,
        category="apple",
        aliases=("mac36", "m3max36", "m3max", "mac32"),
    ),
    GpuSpec(
        key="m3_max_64",
        name="Mac M3/M4 Max (64 GB)",
        vram_gb=64.0,
        usable_vram_gb=48.0,
        bandwidth_gb_s=400.0,
        fp16_tflops=32.0,
        category="apple",
        aliases=("mac64", "m3max64", "m4max64"),
    ),
    GpuSpec(
        key="m4_max_128",
        name="Mac M4 Max (128 GB)",
        vram_gb=128.0,
        usable_vram_gb=96.0,
        bandwidth_gb_s=546.0,
        fp16_tflops=36.0,
        category="apple",
        aliases=("mac128", "m4max128", "m4max"),
    ),
    GpuSpec(
        key="m2_ultra_192",
        name="Mac M2 Ultra (192 GB)",
        vram_gb=192.0,
        usable_vram_gb=144.0,
        bandwidth_gb_s=800.0,
        fp16_tflops=54.0,
        category="apple",
        aliases=("mac192", "m2ultra", "m2ultra192"),
    ),
    # Datacenter NVIDIA GPUs
    GpuSpec(
        key="t4",
        name="Tesla T4 (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=16.0,
        bandwidth_gb_s=320.0,
        fp16_tflops=65.0,
        category="datacenter",
        aliases=("teslat4", "colab"),
    ),
    GpuSpec(
        key="l4",
        name="NVIDIA L4 (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=24.0,
        bandwidth_gb_s=300.0,
        fp16_tflops=121.0,
        category="datacenter",
        aliases=("nvidial4",),
    ),
    GpuSpec(
        key="a10g",
        name="NVIDIA A10G (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=24.0,
        bandwidth_gb_s=600.0,
        fp16_tflops=125.0,
        category="datacenter",
        aliases=("a10",),
    ),
    GpuSpec(
        key="a40",
        name="NVIDIA A40 (48 GB)",
        vram_gb=48.0,
        usable_vram_gb=48.0,
        bandwidth_gb_s=696.0,
        fp16_tflops=150.0,
        category="datacenter",
        aliases=("a6000", "rtxa6000"),
    ),
    GpuSpec(
        key="l40s",
        name="NVIDIA L40S (48 GB)",
        vram_gb=48.0,
        usable_vram_gb=48.0,
        bandwidth_gb_s=864.0,
        fp16_tflops=362.0,
        category="datacenter",
        aliases=("l40",),
    ),
    GpuSpec(
        key="a100_40",
        name="A100 (40 GB)",
        vram_gb=40.0,
        usable_vram_gb=40.0,
        bandwidth_gb_s=1555.0,
        fp16_tflops=312.0,
        category="datacenter",
        aliases=("a10040", "a100-40gb"),
    ),
    GpuSpec(
        key="a100_80",
        name="A100 (80 GB)",
        vram_gb=80.0,
        usable_vram_gb=80.0,
        bandwidth_gb_s=2039.0,
        fp16_tflops=312.0,
        category="datacenter",
        aliases=("a10080", "a100-80gb"),
    ),
    GpuSpec(
        key="h100",
        name="H100 (80 GB)",
        vram_gb=80.0,
        usable_vram_gb=80.0,
        bandwidth_gb_s=3350.0,
        fp16_tflops=989.0,
        category="datacenter",
        aliases=("h100_80", "h100sxm"),
    ),
    GpuSpec(
        key="h200",
        name="H200 (141 GB)",
        vram_gb=141.0,
        usable_vram_gb=141.0,
        bandwidth_gb_s=4800.0,
        fp16_tflops=989.0,
        category="datacenter",
        aliases=("h200_141", "h200sxm"),
    ),
    GpuSpec(
        key="b200",
        name="B200 (192 GB)",
        vram_gb=192.0,
        usable_vram_gb=192.0,
        bandwidth_gb_s=8000.0,
        fp16_tflops=2250.0,
        category="datacenter",
        aliases=("b200_192",),
    ),
)

DEFAULT_COMPARISON_KEYS: tuple[str, ...] = ("rtx3060", "rtx4090", "m3_max_36", "a100_80")


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.strip().lower())


def _tokenize(text: str) -> list[str]:
    """Split a GPU string into meaningful lowercase tokens (e.g. '4060ti 8gb' -> ['4060', 'ti', '8'])."""
    raw_tokens = re.findall(r"[a-z]+|\d+", text.lower())
    filler = {"nvidia", "geforce", "amd", "apple", "gpu", "gb", "g", "vram", "ram"}
    return [t for t in raw_tokens if t not in filler]


_GPU_LOOKUP: dict[str, GpuSpec] = {}
for _gpu in GPU_CATALOG:
    _GPU_LOOKUP[_normalize(_gpu.key)] = _gpu
    _GPU_LOOKUP[_normalize(_gpu.name)] = _gpu
    for _alias in _gpu.aliases:
        _GPU_LOOKUP[_normalize(_alias)] = _gpu


def find_matching_gpus(query: str) -> list[GpuSpec]:
    """Return all GPUs matching a natural query (1 for exact/unique match, >1 if ambiguous)."""
    norm = _normalize(query)
    if norm in _GPU_LOOKUP:
        return [_GPU_LOOKUP[norm]]

    stripped_norm = re.sub(r"^(nvidiageforce|nvidia|geforce|apple)", "", norm)
    if stripped_norm in _GPU_LOOKUP:
        return [_GPU_LOOKUP[stripped_norm]]

    # Support custom VRAM size such as "24gb" or "48 gb"
    match = re.fullmatch(r"(\d+(?:\.\d+)?)gb?", stripped_norm)
    if match:
        vram = float(match.group(1))
        if vram <= 0:
            raise ValueError("Custom GPU VRAM must be positive.")
        est_bw = min(3350.0, max(250.0, vram * 35.0))
        est_tflops = min(989.0, max(40.0, vram * 10.0))
        return [
            GpuSpec(
                key=f"custom_{int(vram)}gb",
                name=f"Custom GPU ({vram:g} GB)",
                vram_gb=vram,
                usable_vram_gb=vram,
                bandwidth_gb_s=est_bw,
                fp16_tflops=est_tflops,
                category="consumer",
            )
        ]

    # Keyword / token matching (handles '4060 ti', '4060 ti 8gb', 'a100', 'm3 max', etc.)
    query_tokens = _tokenize(query)
    if query_tokens:
        query_set = set(query_tokens)
        matches: list[tuple[tuple[int, int, int], GpuSpec]] = []

        for gpu in GPU_CATALOG:
            gpu_tokens = set(_tokenize(gpu.name)) | set(_tokenize(gpu.key))
            for alias in gpu.aliases:
                gpu_tokens |= set(_tokenize(alias))

            if query_set.issubset(gpu_tokens):
                vram_token = str(int(gpu.vram_gb))
                vram_match = 1 if vram_token in query_set else 0
                score = (len(query_set), vram_match, -len(_tokenize(gpu.name)))
                matches.append((score, gpu))

        if matches:
            # If any match explicitly matched the VRAM token, keep only those
            vram_matched = [g for s, g in matches if s[1] == 1]
            if vram_matched:
                return sorted(vram_matched, key=lambda g: g.vram_gb)
            return sorted([g for _, g in matches], key=lambda g: g.vram_gb)

    return []


def resolve_gpu(query: str) -> GpuSpec:
    """Resolve a natural GPU name (e.g. '4060ti 8gb', 'RTX 4090', 'mac 36') or custom VRAM ('24gb')."""
    matches = find_matching_gpus(query)
    if matches:
        # When called programmatically with an ambiguous query (e.g. 'a100'), pick highest VRAM variant
        return matches[-1] if len(matches) > 1 and matches[0].category == "datacenter" else matches[0]

    available = ", ".join(g.key for g in GPU_CATALOG)
    raise ValueError(
        f"Unknown GPU '{query}'. Run 'vramfit gpus' to see profiles, "
        f"or pass VRAM directly like '8gb' / '24gb'. Known keys: {available}"
    )


def get_comparison_gpus(target_gpu: GpuSpec | None = None) -> list[GpuSpec]:
    """Return the standard GPU comparison list, ensuring target_gpu is included."""
    gpus = [_GPU_LOOKUP[_normalize(k)] for k in DEFAULT_COMPARISON_KEYS]
    if target_gpu is not None and all(g.key != target_gpu.key for g in gpus):
        gpus.append(target_gpu)
        gpus.sort(key=lambda g: g.vram_gb)
    return gpus


def parse_nvidia_smi_output(output: str) -> GpuSpec | None:
    """Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` output."""
    for line in output.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        raw_name, raw_mib = [part.strip() for part in line.split(",", maxsplit=1)]
        try:
            vram_gb = round(float(raw_mib) / 1024.0)
        except ValueError:
            continue
        if vram_gb <= 0:
            continue

        # Try matching name + rounded VRAM against our curated GPU catalog first
        matches = find_matching_gpus(f"{raw_name} {vram_gb}gb")
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            # Pick closest VRAM match
            return min(matches, key=lambda g: abs(g.vram_gb - vram_gb))

        # Fallback: exact name without VRAM
        matches = find_matching_gpus(raw_name)
        if matches:
            return min(matches, key=lambda g: abs(g.vram_gb - vram_gb))

        # Unknown NVIDIA GPU: create an accurate custom profile with detected name & VRAM
        est_bw = min(3350.0, max(250.0, vram_gb * 35.0))
        est_tflops = min(989.0, max(40.0, vram_gb * 10.0))
        return GpuSpec(
            key=f"detected_{_normalize(raw_name)}_{vram_gb}gb",
            name=f"{raw_name} ({vram_gb} GB)",
            vram_gb=float(vram_gb),
            usable_vram_gb=float(vram_gb),
            bandwidth_gb_s=est_bw,
            fp16_tflops=est_tflops,
            category="consumer",
        )
    return None


def detect_local_gpu() -> GpuSpec | None:
    """Auto-detect the primary local GPU via nvidia-smi (Windows/Linux) or sysctl (macOS)."""
    # 1. Try NVIDIA GPU via nvidia-smi
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            detected = parse_nvidia_smi_output(proc.stdout)
            if detected is not None:
                return detected
    except (OSError, subprocess.SubprocessError):
        pass

    # 2. Try Apple Silicon unified memory on macOS
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                ram_gb = round(int(proc.stdout.strip()) / (1024**3))
                matches = find_matching_gpus(f"mac {ram_gb}")
                if matches:
                    return matches[0]
                usable = round(ram_gb * 0.75, 1)
                return GpuSpec(
                    key=f"apple_silicon_{ram_gb}gb",
                    name=f"Apple Silicon ({ram_gb} GB)",
                    vram_gb=float(ram_gb),
                    usable_vram_gb=usable,
                    bandwidth_gb_s=200.0 if ram_gb <= 24 else 400.0,
                    fp16_tflops=15.0 if ram_gb <= 24 else 30.0,
                    category="apple",
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return None
