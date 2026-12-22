#!/usr/bin/env python3
"""REDLINE ELF/ISA gate for AMD Instinct CDNA3 (`gfx942`) and CDNA4 (`gfx950`, ROCm 10.2).

Unbundles every embedded AMDGPU code object (`gfx942` or `gfx950`) from each HIP shared library
using `clang-offload-bundler`, audits every kernel via `llvm-readobj --notes` and
`llvm-objdump -d --mcpu=<arch>`, and fails non-zero if:
- any binary extracts 0 kernels or fails to unbundle a target offload bundle;
- any kernel has VGPR spill > 0, SGPR spill > 0, or private_segment_fixed_size > 0;
- any decode library has max_vgpr > 128 (register Occ=4), max_agpr > 0,
  static max_lds_bytes (`.group_segment_fixed_size`) > 65536 (gfx942) or 163840 (gfx950),
  or any `ds_bpermute*` / `ds_permute*` instruction (`> 0`).

@package redline.tools.elf_audit
@llmdoc Portão ELF/ISA obrigatório para binários `gfx942`/`gfx950` compilados em ROCm 10.2: extrai sem mutar o `.so`
        (`llvm-objcopy ... /dev/null`), falha alto em bundles `CCOB` ou falha de `unbundle`, audita VGPR/AGPR/SGPR/
        spill/private_seg/LDS e instruções `ds_bpermute_b32`/`ds_permute_b32`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_RE_DS_BPERMUTE = re.compile(r"\bds_b?permute(?:_b32)?\b")


def _find_tool(name: str) -> str:
    """Localiza executável LLVM da toolchain ROCm 10.2 ou do `PATH`.

    @param name Nome do binário LLVM (ex.: `llvm-readobj`, `clang-offload-bundler`).
    @return Caminho absoluto do executável encontrado.
    @throws FileNotFoundError Quando nenhuma cópia válida da ferramenta existe.
    @llmdoc Mantém prioridade para `/opt/rocm/core-10.2/lib/llvm/bin` antes de caminhos genéricos.
    """
    for cand in (
        f"/opt/rocm/core-10.2/lib/llvm/bin/{name}",
        f"/opt/rocm/lib/llvm/bin/{name}",
        f"/opt/rocm/llvm/bin/{name}",
        shutil.which(name) or "",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError(f"ROCm LLVM tool not found: {name}")


_ARCHS_SUPORTADAS = ("gfx942", "gfx950")
_MAX_LDS_POR_ARCH = {"gfx942": 65536, "gfx950": 163840}


def _extract_code_objects(
    so_path: Path,
    objcopy: str,
    bundler: str,
    tmp_dir: Path,
    arch: str = "auto",
) -> tuple[str, list[Path]]:
    """Extrai todos os code objects da arquitetura alvo de `.hip_fatbin` em modo somente-leitura (fail-loud).

    @param so_path Caminho da biblioteca compartilhada `.so` a auditar.
    @param objcopy Caminho de `llvm-objcopy`.
    @param bundler Caminho de `clang-offload-bundler`.
    @param tmp_dir Diretório temporário para gravação dos artefatos intermediários.
    @param arch Arquitetura esperada (`'gfx942'`, `'gfx950'` ou `'auto'`).
    @return Tupla `(arch_resolvida, lista_caminhos_co)` não vazia.
    @throws RuntimeError Se `.hip_fatbin` estiver vazio, contiver bundle comprimido `CCOB` não suportado ou
            algum bundle do alvo falhar no `--unbundle`.
    @llmdoc Passa `/dev/null` como destino para `llvm-objcopy` para jamais reescrever o `.so` auditado; lista os
            targets de cada bundle com `--list` para descobrir o target-id exato (`gfx942`/`gfx950` com ou sem features).
    """
    fatbin = tmp_dir / f"{so_path.stem}.hip_fatbin"
    subprocess.check_call(
        [objcopy, "--dump-section", f".hip_fatbin={fatbin}", str(so_path), "/dev/null"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw = fatbin.read_bytes()
    if not raw:
        raise RuntimeError(f"{so_path.name}: empty .hip_fatbin section")

    if re.search(rb"CCOB[\x01-\x03]\x00", raw):
        raise RuntimeError(
            f"{so_path.name}: .hip_fatbin contains a compressed CCOB bundle not supported by the extractor"
        )
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    offs = [m.start() for m in re.finditer(re.escape(magic), raw)]
    if not offs:
        raise RuntimeError(f"{so_path.name}: no __CLANG_OFFLOAD_BUNDLE__ header found in .hip_fatbin")

    arch_resolvida = "" if arch == "auto" else arch
    objs: list[Path] = []
    for idx, off in enumerate(offs):
        end = offs[idx + 1] if idx + 1 < len(offs) else len(raw)
        bundle = tmp_dir / f"{so_path.stem}_{idx}.bundle"
        bundle.write_bytes(raw[off:end])

        # Lista todos os targets reais do bundle (inclui sufixos como `gfx942:sramecc+:xnack-` ou `gfx950`).
        list_proc = subprocess.run(
            [bundler, "--type=o", "--list", f"--input={bundle}"],
            capture_output=True,
            text=True,
        )
        if list_proc.returncode != 0:
            raise RuntimeError(
                f"{so_path.name}: failed to list targets of bundle #{idx} (rc={list_proc.returncode}): "
                f"{list_proc.stderr.strip()}"
            )
        linhas_hip = [ln.strip() for ln in list_proc.stdout.splitlines() if ln.strip().startswith("hip")]
        if not arch_resolvida:
            for cand_arch in _ARCHS_SUPORTADAS:
                if any(cand_arch in ln for ln in linhas_hip):
                    arch_resolvida = cand_arch
                    break
        arch_busca = arch_resolvida or "gfx942"
        targets = [ln for ln in linhas_hip if arch_busca in ln]
        if not targets:
            if arch_busca.encode("ascii") in raw[off:end]:
                raise RuntimeError(
                    f"{so_path.name}: bundle #{idx} references {arch_busca} but --list returned no compatible target"
                )
            continue

        for tidx, target in enumerate(targets):
            out_co = tmp_dir / f"{so_path.stem}_{idx}_{tidx}.co"
            proc = subprocess.run(
                [
                    bundler, "--type=o", "--unbundle",
                    f"--targets={target}",
                    f"--input={bundle}", f"--output={out_co}",
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not out_co.is_file() or out_co.stat().st_size == 0:
                raise RuntimeError(
                    f"{so_path.name}: failed to extract target {target} from bundle #{idx} "
                    f"(rc={proc.returncode}): {proc.stderr.strip()}"
                )
            objs.append(out_co)

    if not objs:
        raise RuntimeError(
            f"{so_path.name}: no {arch_resolvida or arch} code object extracted from {len(offs)} bundle(s)"
        )
    return arch_resolvida or "gfx942", objs


def _extract_gfx942_code_objects(so_path: Path, objcopy: str, bundler: str, tmp_dir: Path) -> list[Path]:
    """Compatibilidade direta com chamadores existentes: extrai code objects `gfx942` de `.hip_fatbin`.

    @param so_path Caminho da biblioteca compartilhada `.so`.
    @param objcopy Caminho de `llvm-objcopy`.
    @param bundler Caminho de `clang-offload-bundler`.
    @param tmp_dir Diretório temporário de extração.
    @return Lista de caminhos `.co` extraídos para `gfx942`.
    @llmdoc Delega para `_extract_code_objects(..., arch='gfx942')`.
    """
    _, objs = _extract_code_objects(so_path, objcopy, bundler, tmp_dir, arch="gfx942")
    return objs


def audit_binary(
    so_path: Path,
    readobj: str,
    objdump: str,
    objcopy: str,
    bundler: str,
    arch: str = "auto",
) -> dict:
    """Audita metadados AMDHSA ELF e disassembly CDNA3/CDNA4 de todos os kernels de um `.so`.

    @param so_path Caminho do `.so` a auditar.
    @param readobj Caminho de `llvm-readobj`.
    @param objdump Caminho de `llvm-objdump`.
    @param objcopy Caminho de `llvm-objcopy`.
    @param bundler Caminho de `clang-offload-bundler`.
    @param arch Arquitetura esperada (`'gfx942'`, `'gfx950'` ou `'auto'`).
    @return Dicionário com arquitetura, contagem de kernels, picos de VGPR/AGPR/SGPR/LDS, spills,
            `private_seg_max` e `ds_bpermute`.
    @llmdoc Contabiliza `ds_bpermute_b32`/`ds_permute_b32` com regex exata (`_RE_DS_BPERMUTE`), sem jamais
            mutar o `.so` nem ignorar silenciosamente falhas de unbundle.
    """
    with tempfile.TemporaryDirectory(prefix="redline-elf-") as td:
        arch_real, cos = _extract_code_objects(so_path, objcopy, bundler, Path(td), arch=arch)
        kernels = 0
        max_vgpr = 0
        max_agpr = 0
        max_sgpr = 0
        max_lds_bytes = 0
        vgpr_spill = 0
        sgpr_spill = 0
        private_seg_max = 0
        ds_bpermute = 0

        for co in cos:
            notes = subprocess.check_output([readobj, "--notes", str(co)], text=True, stderr=subprocess.DEVNULL)
            dis = subprocess.check_output(
                [objdump, "-d", f"--mcpu={arch_real}", str(co)], text=True, stderr=subprocess.DEVNULL
            )
            blocks = re.split(r"(?=^  - \.[a-z0-9_]+:)", notes, flags=re.M)[1:]
            for blk in blocks:
                if ".vgpr_count:" not in blk:
                    continue
                kernels += 1
                m_v = re.search(r"\.vgpr_count:\s*(\d+)", blk)
                m_a = re.search(r"\.agpr_count:\s*(\d+)", blk)
                m_s = re.search(r"\.sgpr_count:\s*(\d+)", blk)
                m_lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", blk)
                m_vs = re.search(r"\.vgpr_spill_count:\s*(\d+)", blk)
                m_ss = re.search(r"\.sgpr_spill_count:\s*(\d+)", blk)
                m_ps = re.search(r"\.private_segment_fixed_size:\s*(\d+)", blk)
                if m_v:
                    max_vgpr = max(max_vgpr, int(m_v.group(1)))
                if m_a:
                    max_agpr = max(max_agpr, int(m_a.group(1)))
                if m_s:
                    max_sgpr = max(max_sgpr, int(m_s.group(1)))
                if m_lds:
                    max_lds_bytes = max(max_lds_bytes, int(m_lds.group(1)))
                if m_vs:
                    vgpr_spill += int(m_vs.group(1))
                if m_ss:
                    sgpr_spill += int(m_ss.group(1))
                if m_ps:
                    private_seg_max = max(private_seg_max, int(m_ps.group(1)))
            ds_bpermute += len(_RE_DS_BPERMUTE.findall(dis))

    return {
        "binary": so_path.name,
        "arch": arch_real,
        "size_kb": round(so_path.stat().st_size / 1024.0, 1),
        "kernels": kernels,
        "max_vgpr": max_vgpr,
        "max_agpr": max_agpr,
        "max_sgpr": max_sgpr,
        "max_lds_bytes": max_lds_bytes,
        "vgpr_spill": vgpr_spill,
        "sgpr_spill": sgpr_spill,
        "private_seg_max": private_seg_max,
        "ds_bpermute": ds_bpermute,
    }


def main() -> int:
    """Ponto de entrada CLI do portão ELF/ISA CDNA3/CDNA4 para todos os binários nativos da REDLINE.

    @return `0` quando todos os binários passam no contrato; `1` em qualquer violação.
    @llmdoc Emite um objeto JSON por binário em stdout, grava `--json-out` se informado e valida estritamente
            spills e `private_seg` em todos os `.so` (`prefill.so`, `flash_decode.so`, `qwen4_decode.so`,
            `dflash2_draft.so`, `speculative_tree.so` e `mistral5.so` quando presente), `max_vgpr <= 128`
            (teto de registradores Occ=4), `max_agpr == 0`, `max_lds_bytes <= limite_arch` e `ds_bpermute == 0`
            nos binários de decode Mega-Graph (`flash_decode.so`, `qwen4_decode.so`, `dflash2_draft.so`, `mistral5.so`),
            além de `max_lds_bytes <= limite_arch` e `ds_bpermute == 0` em `speculative_tree.so` no alvo CDNA4 (`gfx950`)
            (os kernels GDN de árvore/T=8 em `speculative_tree.so` mantêm intencionalmente o estado `S` de `128x128`
            em `254–338` registradores com `0 spill`, ficando fora do teto `VGPR<=128/AGPR==0` dos Mega-Grafos).
    """
    parser = argparse.ArgumentParser(description="Audit compiled REDLINE gfx942/gfx950 ELF binaries.")
    parser.add_argument("build_dir", type=Path)
    parser.add_argument(
        "--arch",
        choices=("auto", "gfx942", "gfx950"),
        default="auto",
        help="Target AMDGPU architecture (default: auto-detect from .hip_fatbin).",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    readobj = _find_tool("llvm-readobj")
    objdump = _find_tool("llvm-objdump")
    objcopy = _find_tool("llvm-objcopy")
    bundler = _find_tool("clang-offload-bundler")

    decode_bins = {"flash_decode.so", "qwen4_decode.so", "dflash2_draft.so", "mistral5.so"}
    all_bins = ["prefill.so", "flash_decode.so", "qwen4_decode.so", "dflash2_draft.so", "speculative_tree.so"]
    if (args.build_dir / "mistral5.so").is_file():
        all_bins.append("mistral5.so")

    results = {}
    errors = []
    archs_vistas: set[str] = set()
    for name in all_bins:
        p = args.build_dir / name
        if not p.is_file():
            errors.append(f"Missing binary: {p}")
            continue
        try:
            st = audit_binary(p, readobj, objdump, objcopy, bundler, arch=args.arch)
        except Exception as exc:
            errors.append(f"{name}: audit error: {exc}")
            continue
        results[name] = st
        archs_vistas.add(st["arch"])
        max_lds_lim = _MAX_LDS_POR_ARCH.get(st["arch"], 65536)
        print(json.dumps(st))
        if st["kernels"] <= 0:
            errors.append(f"{name}: extracted 0 kernels from .hip_fatbin")
        if st["vgpr_spill"] != 0 or st["sgpr_spill"] != 0 or st["private_seg_max"] != 0:
            errors.append(f"{name}: spill/private_seg violation ({st})")
        if name in decode_bins:
            if st["max_vgpr"] > 128:
                errors.append(f"{name}: max_vgpr={st['max_vgpr']} > 128 (register Occ=4 broken)")
            if st["max_agpr"] != 0:
                errors.append(f"{name}: max_agpr={st['max_agpr']} != 0")
            if st["max_lds_bytes"] > max_lds_lim:
                errors.append(f"{name}: static max_lds_bytes={st['max_lds_bytes']} > {max_lds_lim}")
            if st["ds_bpermute"] != 0:
                errors.append(f"{name}: ds_bpermute={st['ds_bpermute']} != 0")
        elif name == "speculative_tree.so" and st["arch"] == "gfx950":
            if st["max_lds_bytes"] > max_lds_lim:
                errors.append(f"{name}: static max_lds_bytes={st['max_lds_bytes']} > {max_lds_lim}")
            if st["ds_bpermute"] != 0:
                errors.append(f"{name}: ds_bpermute={st['ds_bpermute']} != 0 (gfx950 decode tree requires 0 ds_bpermute)")

    if len(archs_vistas) > 1:
        errors.append(f"Mixed GPU architectures in {args.build_dir}: {sorted(archs_vistas)}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if errors:
        for e in errors:
            print(f"[ELF GATE FAIL] {e}", file=sys.stderr)
        return 1
    total_kernels = sum(st["kernels"] for st in results.values())
    arch_str = next(iter(archs_vistas), args.arch)
    max_lds_kib = _MAX_LDS_POR_ARCH.get(arch_str, 65536) // 1024
    print(
        f"[ELF GATE PASS] All {len(results)} {arch_str} binaries passed "
        f"({total_kernels} kernels, 0 spill, 0 private_seg, <=128 VGPR reg Occ=4, "
        f"0 AGPR, static LDS<={max_lds_kib} KiB & 0 ds_bpermute in decode)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
