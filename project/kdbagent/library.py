"""The 31 papers of the library, at the arXiv versions the project page requires."""

PAPERS = {  # arXiv id: (short name, version)
    "2112.03227": ("CALVIN", "v4"),
    "2212.06817": ("RT-1", "v2"),
    "2304.13705": ("ACT (ALOHA)", "v1"),
    "2308.12952": ("BridgeData V2", "v3"),
    "2303.04137": ("Diffusion Policy", "v5"),
    "2306.03310": ("LIBERO", "v2"),
    "2310.08864": ("Open X-Embodiment", "v9"),
    "2307.15818": ("RT-2", "v1"),
    "2411.19650": ("CogACT", "v1"),
    "2403.12945": ("DROID", "v2"),
    "2405.12213": ("Octo", "v2"),
    "2406.09246": ("OpenVLA", "v3"),
    "2410.07864": ("RDT-1B", "v2"),
    "2412.14058": ("RoboVLMs", "v4"),
    "2405.05941": ("SIMPLER", "v1"),
    "2409.12514": ("TinyVLA", "v5"),
    "2412.10345": ("TraceVLA", "v3"),
    "2410.24164": ("π0", "v4"),
    "2503.22020": ("CoT-VLA", "v1"),
    "2503.19757": ("Dita", "v2"),
    "2501.09747": ("FAST (π0-FAST)", "v1"),
    "2503.14734": ("GR00T N1", "v2"),
    "2504.19854": ("NORA", "v1"),
    "2502.19645": ("OpenVLA-OFT", "v2"),
    "2505.19789": ("RL4VLA", "v4"),
    "2509.09674": ("SimpleVLA-RL", "v1"),
    "2506.01844": ("SmolVLA", "v1"),
    "2501.15830": ("SpatialVLA", "v5"),
    "2505.06111": ("UniVLA", "v3"),
    "2504.16054": ("π0.5", "v1"),
    "2510.13626": ("LIBERO-Plus", "v3"),
}
HELD_OUT = "2510.13626"  # LIBERO-Plus: ingest last, for Submission 2

# The 30 papers in a sensible order: benchmarks and datasets first, so later papers link to their rows.
ORDER = [
    "2112.03227", "2306.03310", "2405.05941", "2308.12952", "2310.08864", "2403.12945",
    "2212.06817", "2307.15818", "2304.13705", "2303.04137", "2405.12213", "2406.09246",
    "2410.07864", "2410.24164", "2411.19650", "2409.12514", "2412.10345", "2412.14058",
    "2501.09747", "2501.15830", "2502.19645", "2503.14734", "2503.19757", "2503.22020",
    "2504.16054", "2504.19854", "2505.06111", "2505.19789", "2506.01844", "2509.09674",
]


def pdf_url(arxiv: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv}{PAPERS[arxiv][1]}"
