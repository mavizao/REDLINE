#!/usr/bin/env python3
"""REDLINE ELF/ISA gate for AMD Instinct CDNA3 (gfx942, ROCm 10.2).

Unbundles every embedded gfx942 code object from each HIP shared library using
`clang-offload-bundler`, audits every kernel via `llvm-readobj --notes` and
`llvm-objdump -d --mcpu=gfx942`, and fails non-zero if:
- any binary extracts 0 kernels or fails to unbundle a gfx942 offload bundle;
- any kernel has VGPR spill > 0, SGPR spill > 0, or private_segment_fixed_size > 0;
- any decode library has max_vgpr > 128 (register Occ=4), max_agpr > 0,
  static max_lds_bytes (`.group_segment_fixed_size`) > 65536, or any
  `ds_bpermute*` / `ds_permute*` instruction (`> 0`).

@package redline.tools.elf_audit
@llmdoc Portão ELF/ISA obrigatório para binários `gfx942` compilados em ROCm 10.2: extrai sem mutar o `.so`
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


def _extract_gfx942_code_objects(so_path: Path, objcopy: str, bundler: str, tmp_dir: Path) -> list[Path]:
    """Extrai todos os code objects `gfx942` de `.hip_fatbin` em modo estritamente somente-leitura (fail-loud).

    @param so_path Caminho da biblioteca compartilhada `.so` a auditar.
    @param objcopy Caminho de `llvm-objcopy`.
    @param bundler Caminho de `clang-offload-bundler`.
    @param tmp_dir Diretório temporário para gravação dos artefatos intermediários.
    @return Lista não vazia de caminhos `.co` extraídos para `gfx942`.
    @throws RuntimeError Se `.hip_fatbin` estiver vazio, contiver bundle comprimido `CCOB` não suportado ou
            algum bundle `gfx942` falhar no `--unbundle`.
    @llmdoc Passa `/dev/null` como destino para `llvm-objcopy` para jamais reescrever o `.so` auditado; lista os
            targets de cada bundle com `--list` para descobrir o target-id exato (`gfx942` com ou sem features).
    """
    fatbin = tmp_dir / f"{so_path.stem}.hip_fatbin"
    subprocess.check_call(
        [objcopy, "--dump-section", f".hip_fatbin={fatbin}", str(so_path), "/dev/null"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw = fatbin.read_bytes()
    if not raw:
        raise RuntimeError(f"{so_path.name}: seção .hip_fatbin vazia")

    if re.search(rb"CCOB[\x01-\x03]\x00", raw):
        raise RuntimeError(
            f"{so_path.name}: .hip_fatbin contém bundle comprimido CCOB não suportado pelo extrator"
        )
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    offs = [m.start() for m in re.finditer(re.escape(magic), raw)]
    if not offs:
        raise RuntimeError(f"{so_path.name}: nenhum cabeçalho __CLANG_OFFLOAD_BUNDLE__ encontrado em .hip_fatbin")

    objs: list[Path] = []
    for idx, off in enumerate(offs):
        end = offs[idx + 1] if idx + 1 < len(offs) else len(raw)
        bundle = tmp_dir / f"{so_path.stem}_{idx}.bundle"
        bundle.write_bytes(raw[off:end])

        # Lista todos os targets reais do bundle (inclui sufixos como `gfx942:sramecc+:xnack-`).
        list_proc = subprocess.run(
            [bundler, "--type=o", "--list", f"--input={bundle}"],
            capture_output=True,
            text=True,
        )
        if list_proc.returncode != 0:
            raise RuntimeError(
                f"{so_path.name}: falha ao listar targets do bundle #{idx} (rc={list_proc.returncode}): "
                f"{list_proc.stderr.strip()}"
            )
        gfx942_targets = [
            ln.strip()
            for ln in list_proc.stdout.splitlines()
            if ln.strip().startswith("hip") and "gfx942" in ln
        ]
        if not gfx942_targets:
            if b"gfx942" in raw[off:end]:
                raise RuntimeError(
                    f"{so_path.name}: bundle #{idx} referencia gfx942 mas --list não retornou target compatível"
                )
            continue

        for tidx, target in enumerate(gfx942_targets):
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
                    f"{so_path.name}: falha ao extrair target {target} do bundle #{idx} "
                    f"(rc={proc.returncode}): {proc.stderr.strip()}"
                )
            objs.append(out_co)

    if not objs:
        raise RuntimeError(f"{so_path.name}: nenhum code object gfx942 extraído de {len(offs)} bundle(s)")
    return objs


def audit_binary(so_path: Path, readobj: str, objdump: str, objcopy: str, bundler: str) -> dict:
    """Audita metadados AMDHSA ELF e disassembly CDNA3 de todos os kernels de um `.so`.

    @param so_path Caminho do `.so` a auditar.
    @param readobj Caminho de `llvm-readobj`.
    @param objdump Caminho de `llvm-objdump`.
    @param objcopy Caminho de `llvm-objcopy`.
    @param bundler Caminho de `clang-offload-bundler`.
    @return Dicionário com contagem de kernels, picos de VGPR/AGPR/SGPR/LDS, spills, `private_seg_max` e `ds_bpermute`.
    @llmdoc Contabiliza `ds_bpermute_b32`/`ds_permute_b32` com regex exata (`_RE_DS_BPERMUTE`), sem jamais
            mutar o `.so` nem ignorar silenciosamente falhas de unbundle.
    """
    with tempfile.TemporaryDirectory(prefix="redline-elf-") as td:
        cos = _extract_gfx942_code_objects(so_path, objcopy, bundler, Path(td))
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
            dis = subprocess.check_output([objdump, "-d", "--mcpu=gfx942", str(co)], text=True, stderr=subprocess.DEVNULL)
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
    """Ponto de entrada CLI do portão ELF/ISA CDNA3 para todos os 5 binários nativos da REDLINE.

    @return `0` quando todos os binários passam no contrato; `1` em qualquer violação.
    @llmdoc Emite um objeto JSON por binário em stdout, grava `--json-out` se informado e valida estritamente
            spills e `private_seg` em todos os 5 `.so` (`prefill.so`, `flash_decode.so`, `qwen4_decode.so`,
            `dflash2_draft.so`, `speculative_tree.so`), além de `max_vgpr <= 128` (teto de registradores Occ=4),
            `max_agpr == 0`, `max_lds_bytes <= 65536` e `ds_bpermute == 0` nos 3 binários de decode Mega-Graph.
    """
    parser = argparse.ArgumentParser(description="Audit compiled REDLINE gfx942 ELF binaries.")
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    readobj = _find_tool("llvm-readobj")
    objdump = _find_tool("llvm-objdump")
    objcopy = _find_tool("llvm-objcopy")
    bundler = _find_tool("clang-offload-bundler")

    decode_bins = {"flash_decode.so", "qwen4_decode.so", "dflash2_draft.so"}
    all_bins = ["prefill.so", "flash_decode.so", "qwen4_decode.so", "dflash2_draft.so", "speculative_tree.so"]

    results = {}
    errors = []
    for name in all_bins:
        p = args.build_dir / name
        if not p.is_file():
            errors.append(f"Missing binary: {p}")
            continue
        try:
            st = audit_binary(p, readobj, objdump, objcopy, bundler)
        except Exception as exc:
            errors.append(f"{name}: audit error: {exc}")
            continue
        results[name] = st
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
            if st["max_lds_bytes"] > 65536:
                errors.append(f"{name}: static max_lds_bytes={st['max_lds_bytes']} > 65536")
            if st["ds_bpermute"] != 0:
                errors.append(f"{name}: ds_bpermute={st['ds_bpermute']} != 0")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if errors:
        for e in errors:
            print(f"[ELF GATE FAIL] {e}", file=sys.stderr)
        return 1
    total_kernels = sum(st["kernels"] for st in results.values())
    print(
        f"[ELF GATE PASS] All {len(results)} gfx942 binaries passed "
        f"({total_kernels} kernels, 0 spill, 0 private_seg, <=128 VGPR reg Occ=4, "
        f"0 AGPR, static LDS<=64 KiB & 0 ds_bpermute in decode)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
