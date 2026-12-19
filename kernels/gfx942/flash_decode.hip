// Kernels auxiliares dedicados HIP (gfx942 / CDNA3) `Occ=4` + HIP Graph para decode de baixíssima latência
// do `Qwen3.8-Flash-Next-FP8` (`H=2560, HC=10240, LOWRANK=320, 48 camadas: 36 GDN + 12 QSA, E=512/top-10/I=640`).
//
// Responsabilidades:
// 1. Operar diretamente sobre os MESMOS tensores de pesos HBM3 (`gate.weight [513,2560]`, `shared_expert.gate_up_proj
//    [1280,2560]`, `w13_weight/w2_weight` FP8 `shuffle16x16` + escalas 128×128, `in_proj_qkvzba [16480,2560]`,
//    `qkv_proj [13312,2560]`, `o_proj/out_proj [2560,6144]`), a MESMA tabela PLE Engram zero-copy na RAM do host
//    (`ptr_ple_device`, 160 cols × 16 cabeças) e os MESMOS pools de estado HBM3 (`k_cache/v_cache/raw/comp`,
//    `conv_state [S,10240,10]`, `replayssm.ckpt [S,48,128,128]`, `ple_conv_state [S,10240,16]`) do `MotorStandaloneMI300`
//    — compartilhamento 100% com `persistente.hsaco` sem duplicar 1 byte de peso;
// 2. Cobrir o passo completo batched `B in (1, 2, 4, 8)` (`L = B * 4 <= 32`), `T=8` (`B in (1, 2)`, `L <= 16`)
//    e draft MTP3 (`draft_sync` + `selecionar_raiz` + `draft_cadeia`) com 100% de invariância à posição `pos_por_req`
//    e a `mrope_delta_por_req` assinado (`int32_t`), permitindo captura integral em `torch.cuda.CUDAGraph`;
// 3. Maximizar saturação das 304 CUs e banda HBM3 (5,3 TB/s), manter 0 warnings + 0 VGPR/SGPR spill + 0 private_seg:
//    - HC K1 (`hc_norm_down_mfma`): `splitk5_l4` (`2 <= L <= 4`: `Split-K=5, K_TILE=512`, 400 CTAs `swizzle_xcd8_linear`,
//      `21,0 KiB` LDS `Occ=3`, 2 barreiras, `px[0..4]` em VGPR, `w_down` `carregar_u4_nt` após `x`/`w_norm`) + `splitk4`
//      (`5 <= L <= 32`: `Split-K=4, K_TILE=128`, 320 CTAs `swizzle_xcd8_linear`, `12.816 B` LDS `Occ=4`, `w_down` temporal
//      em L2/L3);
//    - HC K2 (`hc_up_mix_inject`): `L = 1` vetorizado (`Occ=4`) + MFMA `N_BLK=16` Split-K=2 `<M_TILES, N_SK>`
//      (`160 + 4*L <= 288` CTAs, `<1, 5>` para `2 <= L <= 4` e `<1|2, 4>` para `5 <= L <= 32`, `#pragma unroll 1`, 0 barreira no K-loop);
//    - GEMM skinny & duplo BF16: `L = 1` `<NT_W>` (`carregar_u4_nt` se `N > 3072`) + `sk16` + `sk8_k512<4/8/16>`
//      (`<4u>` `20 KiB` `Occ=3` = 912 slots sem tail wave QSA, depth-2 NT, branchless, `K=2560` desenrolado) +
//      `k256_n32` (NT em `W`, depth-2 intercalado `mk=0..1`/`2..3`, branchless, `K=2560` desenrolado) + fallback `K_TILE=128`;
//    - GDN fundido batched (`H_K=16, H_V=48, D=128`): Split-DV `SPLIT_DV=6/3/2` em `B=1/2/3` (`288` CTAs = 1 onda,
//      `PtrGlobal` `0 flat_*`, `s_snaps_opt` `armazenar_f4_nt`, 4 barreiras/token, epílogo in-place L2 `Occ=8`) +
//      single-launch `float4` (`Block=512, Occ>=2`, `carregar_f4_nt`/`armazenar_f4_nt` em `S` e `s_snaps_opt`,
//      `lds_red[16][132]`, `wave_s` SGPR, `swizzle_xcd8_linear`) em `B >= 4`, 100% DPP (`0 ds_bpermute`);
//    - Roteador MoE paralelo `E=512 / top-10`: chave compacta branchless `uint32_t` (`chave_ord_topk_bf16`, `v_max_u32`
//      100% NaN-aware, redução DPP `reduzir_max_u32_dpp` sem `ds_bpermute`), softmax 10× paralelo DPP em lanes `0..9`,
//      varredura inclusiva DPP (`row_shr:1/2/4/8`), `Block=256 Occ=4` com 2 barreiras e fast-path `c == 1` em `L <= 8`,
//      fusão heterogênea CTA 0 || CTAs `1..6*L`;
//    - MoE `gate_up` FP8 (`sn40_sk5` fundido FP32 `L<=4` em `Block=320 Occ=4` com 2,5 KiB LDS + `sk8`/`sk4`/`fp8`,
//      guarda `ra_ok ? load : 0` poupando loads L2 nas linhas inativas) + MoE `down` Split-K=5 (`n64_f32` com
//      quantização 1×128 FP8 fundida em `WaveLdsDownF32` 10,9 KiB LDS `Occ=4` e 0 `__syncthreads()` extra, além de
//      `n64`/`fp8` com `ra_ok ? load : 0`, `carregar_u4_nt` 128-bit + `ds_swizzle_b32(0x401F)`, `0 ds_bpermute`,
//      `<= 128 VGPRs`, `0` spill);
//    - Epílogo MoE 4-em-1: `320` CTAs — `sk5` (`L <= 16`, 0 K-loop) e `splitl` (`17 <= L <= 32`, `K_TILE=320` = 4 barreiras K,
//      `~21,2 KiB` LDS `Occ=3`, prefetch `kt=0` sob `__ballot`, 0 `atomicAdd`, 0 spill);
//    - `out_proj + hc_injetar` `[2560, 6144]`: `L = 1` vetorizado NT + `sk16_k1024_l8` (`Occ=2` 32 KiB, 6 tiles `K_TILE=1024`,
//      `alpha` em regs) + `sk8` (`Occ=2`, depth-2 `w_a`/`w_b`, `lds_alpha`) + `sk16_l32` (`Grid=160`, 24 barreiras vs 48,
//      `49.664 B` LDS (`Occ=1`) com `U64_STRIDE=128` + `ds_write_b128` + swizzle XOR (reduz conflitos de banco LDS, a verificar em PMC), depth-2 `w_a`/`w_b`, `lds_alpha`, 0 spill);
//    - QSA `HQ=24 / HKV=2 / D=256`: Split-KV `Block=192, Occ=4`, caminho branchless `2× exp2f` + D-R32-1 A1/A2
//      (`+inf -> NaN`, `-inf - (-inf)` sem NaN espúrio, Fase 2 `l_tot == 0 -> NaN`), split fino (`<16/32/64/128`),
//      software pipelining de `k_cache/v_cache` e Fase 2 sub-wave16 DPP;
//    - `lm_head + argmax` BF16 + CABECA-PODA (`poda2` v2 INT8 matematicamente exata `δ=0`, `V=248320, K=2560`):
//      caminho PODA-2 greedy (`mk_fn_lm_head_poda2_argmax_bf16`) lendo `lm_head.poda.q8` empacotado (1 KB/wave NT, 2× menos
//      HBM3!) com cota rigorosa `|L_v - Â_v| <= B_v`, ping-pong `q_a`/`q_b` + prefetch cross-tile em `L=1` e `2<=L<=8`,
//      double-buffer `K_TILE=256` em `9<=L<=32` (2× menos barreiras, 1024 threads ativas), filtragem vetorizada `float4`
//      `Block=1024` (4 iters / 9 barreiras, varredura DPP `0 ds_bpermute`, 0 `atomicAdd`) e refinamento BF16 paralelo
//      `Grid=(n_split, L)` (`Block=256 Occ=4`, `x_reg[5]` em VGPRs, `carregar_u4_nt`) + redução DPP (`0` LDS);
//    - Commit/rollback batched de `ple_conv_state`, 36 `conv_state` GDN e 36 `replayssm.ckpt` (`Grid=(64, 36, B)`) em 2 lançamentos
//      + micro-kernels do Mega-Grafo único `B=1` Greedy e `temp > 0` Leviathan `δ = 0` (`verificar_greedy_preparar_draft_b1`,
//      `lm_head_logits_bf16`, `amostrar_leviathan_preparar_draft_b1` e `empacotar_saida_megagrafo_b1`).
//
// @package megakernel.native.gfx942
// @llmdoc Compilado com `hipcc -O3 -shared -fPIC --offload-arch=gfx942 -Wall -Wextra` gerando `flash_decode_aux.so`
//         (ABI v6 unificada, 35 símbolos `mk_fn_*`: preserva 100% dos 32 símbolos da ABI v5 e adiciona
//         `mk_fn_lm_head_logits_bf16` (`1 <= L <= 32`, `M_TILES in {1, 2}` para `B = 1..8`),
//         `mk_fn_amostrar_leviathan_preparar_draft_b1` e `mk_fn_amostrar_leviathan_preparar_draft_lote`
//         para o Mega-Grafo de Lote `B = 1..8` em `temp > 0` e lotes mistos (greedy + `temp > 0` + vagas dummy)
//         com Leviathan `δ = 0` em GPU, fail-loud D-R32-1 em `NaN`/`+Inf`, partição contígua livre de corrida
//         de ULP em `top_p`/residual e sanitização de `top_k`).
//         Zero ATOM, zero aiter, zero SHA gate, zero macros experimentais, zero `__shfl*` (`0 ds_bpermute`).
//         Todos os identificadores e comentários seguem a convenção pt-BR do megakernel.
//         Salto v18/v19 (ABI v6 unificada, 35 símbolos `mk_fn_*`): adiciona `mk_fn_lm_head_logits_bf16` (MFMA `16×16×16` BF16 NT
//         streaming gravando `logits_bf16 [L, V]` em L2 + `max_vals [L, n_blks]`) e
//         `mk_fn_amostrar_leviathan_preparar_draft_b1` (histograma exato 16-bit BF16 em L2 + filtragem exata
//         `top_k`/`min_p`/`top_p` + rejeição especulativa Leviathan `δ = 0` + preparação 100% GPU de
//         `aceitos`/`ids_draft_sync`/`pos_draft_1/2`), habilitando o Mega-Grafo único `B=1` + overlap Host-GPU
//         também para `temperatura > 0` com zero sync intermediário e zero `lm_head` duplicado.
//         Salto v16-BoB (Wave 9B Best-of-Both, ABI v5, 32 símbolos `mk_fn_*` preservados): otimizações ISA `gfx942`
//         validadas em silício (`task-20150` + `rocprofv3 B=8`) preservando ordem FP32 100% bit-a-bit idêntica à v15
//         em todos os kernels modificados:
//         - GDN `gdn_passo_fundido_batched_bf16` (medido `-22,9%` em `task-20150`: `43,5 -> 33,6 µs`, `-0,371 ms/p` em B=8):
//           streaming NT `carregar_f4_nt`/`armazenar_f4_nt` em `S` (`s_head_f4`) e `s_snaps_opt`, hoist de
//           `a_log`/`dt_bias`/`w_norm` antes das cargas NT de `S`, leitura fundida `core0/core1` em `lds_red[16][132]`,
//           `wave_s` SGPR, `PtrGlobal` (`0 flat_*`) e `swizzle_xcd8_linear`; ordem FP32 das 3 reduções de norma
//           (`q_sq`, `k_sq`, `c_sq`) preservada bit-a-bit com v15 (`reduzir_soma_wave64(x0*x0) + reduzir_soma_wave64(x1*x1)`);
//         - GDN `gdn_passo_fundido_splitdv_bf16<6/3/2>` (medido `B=1: 8,05 -> 7,84 ms/p` em `task-20150`): `PtrGlobal`
//           (`23 -> 0 flat_*` em `S`/`conv_slot`, mantendo `S` temporal em B=1/2/3 e grade natural `(48, B, SDV)` com
//           `48 % 8 == 0`), `armazenar_f4_nt` em `s_snaps_opt`, `wave_s` SGPR (`readfirstlane`) e hoist de `-expf(a_log)`
//           fora do laço `j` (ordem FP32 preservada bit-a-bit com v15);
//         - HC K1 `hc_norm_down_mfma_splitk5_l4_bf16`: `swizzle_xcd8_linear`, `wave_s` SGPR, barreira de agendamento
//           `asm volatile("" ::: "memory")` ordenando `x`/`w_norm` antes de `carregar_u4_nt` em `w_down` e escrita
//           incondicional em `lds_red` (ordem FP32 preservada bit-a-bit com v15); `splitk4` mantido na versão v14/v15
//           (`Occ=4`, `K_TILE=128`, `w_down` temporal em L2/L3);
//         - GEMM skinny & duplo (`k256_n32`, `duplo_k256_n32`, `sk8_k512`, `duplo_sk8_k512`, `sk16`, `duplo_sk16`):
//           `asm volatile("" ::: "memory")` entre `carregar_a` e `carregar_w_nt` ordenando cargas de `A` antes de `W` NT,
//           além de `swizzle_xcd8_linear`, `wave_s` SGPR e `lds.red` sem branch em `sk8_k512`/`duplo_sk8_k512` (ordem FP32
//           preservada bit-a-bit com v15);
//         - Rollback/Commit GDN (`rollback_gdn_s_batched`: medido `-13,0%` em `task-20150`, `248,0 -> 215,8 µs`;
//           `commit_conv_ple_gdn_batched`: `9 -> 0 flat_*`): `PtrGlobal` (`0 flat_*`) + cópia 4-way desenrolada
//           `carregar_f4_nt`/`armazenar_f4_nt` em `rollback` (cópia bit-exata);
//         - `lm_head_poda2_l8_fase1_i8` (medido `-4,6%` em `task-20150`: `154,1 -> 147,1 µs`): `wave_s` SGPR e hoist de
//           `w_escala`/`w_cota` antes de `carregar_jan(t_id+1)` com `asm volatile("" ::: "memory")` (ordem FP32 preservada
//           bit-a-bit com v15);
//         - MoE `gate_up_sk4_fp8` e `down_scatter_fp8` mantidos na versão v14/v15 (sem clamping branchless).
//         Salto v15 (Wave 8B, ABI v5, 32 símbolos `mk_fn_*` preservados): otimizações ISA `gfx942` 100% lossless
//         guiadas por `rocprofv3 B=8` (v14):
//         - HC K2 `hc_up_mix_inject_mfma_bf16<M_TILES, N_SK>`: padrão Qwen4 v22 (NT burst `reg_w[5]` de `w_up` antes de
//           `parcial_down`, 0 loads globais / 0 `vmcnt(0)` no K-loop, swizzle XOR sem padding `down[L][80]` e `w[W_BUFS][8][16][8]`,
//           `W_BUFS=2` em `<1u,5u>` `18,9 KiB` e `<1u,4u>` `26,6 KiB`, `wave_s` SGPR, `swizzle_xcd8_linear` em `up_mix`
//           e `raw_inject` + NT em `w_inject`, escrita sem branch por `reg` em `lds.up`);
//         - `out_proj_hc_injetar_mfma` (`sk16_l32`, `sk8<16u>`, `sk16_k1024_l8`): `swizzle_xcd8_linear` (0 false-sharing L2
//           cross-XCD em `x_hc` RMW), `wave_s` SGPR, clamping branchless `x_in` (0 `saveexec` no K-loop), prefetch `x_in`+`w`
//           NT antes de `raw_inject` + `lds_alpha` paralelo em `L * 4` threads (4× menor latência no prólogo) e escrita
//           incondicional em `lds.red`;
//         - Roteador MoE `moe_rotear_silu_quant_a` / `moe_rotear_agrupar` (`BLOCK_DIM=1024`): scatter O(1) 100% paralelo em
//           `L * 10` threads via `lds_m0[eid] + __popc(mask_e & ((1u << t) - 1u))` (elimina loop serial `while(mask)` +
//           busca linear em `lds_top_e[t][0..9]`, saída 100% bit-a-bit idêntica);
//         - GEMM skinny & duplo (`sk16`, `duplo_sk16`, `k256_n32`, `duplo_k256_n32`): `swizzle_xcd8_linear`, `wave_s` SGPR,
//           escrita incondicional em `lds.red`; em `sk16`/`duplo_sk16`, upgrade completo com `carregar_u4_nt` em `W`/`W1`/`W2`
//           (-437 MB/passo de poluição L2), `U64_STRIDE=128` + `ds_write_b128` + swizzle XOR (`<1u>`: `32,0 KiB Occ=2`!),
//           branchless `A`/`W`, depth-2 `w_a`/`w_b` (`K=2560` desenrolado) e epílogo 1-pass;
//         - Epílogo MoE 4-em-1 `shared_down_reduce_hc_injetar` (`splitl` e `sk5`): `swizzle_xcd8_linear` (`splitl`: agrupa
//           as 2 metades L do mesmo `c0` no mesmo XCD para 2× reuso L2 intra-XCD de `w_sh_dn` + 0 false-sharing `x_hc`;
//           `sk5`: `carregar_u4_nt` em `w_sh_dn`), prefetch `kt=0` no topo antes de `lds_tok`/`lds_alpha`/`lds_sg`,
//           `lds_alpha` (wave 0) || `lds_sg` (wave 1) em paralelo, `wave_s` SGPR e escrita incondicional em `lds.red`.
//         Salto v14 (Wave 7A, ABI v5, 32 símbolos `mk_fn_*` preservados): otimizações ISA `gfx942` 100% lossless
//         guiadas por `rocprofv3 B=8` (v13):
//         - MoE `gate_up_sk4_fp8` e `down_scatter_fp8`: `swizzle_xcd8_linear(wg_id, total_ativos)` dinâmico sobre
//           `total_ativos = min(*n_tarefas_ptr, gridDim.y) * NI/NH` (balanceamento uniforme nos 8 XCDs sem XCDs ociosos
//           e reagrupamento das 5/20 fatias N do mesmo expert no mesmo XCD), `readfirstlane` em `wave` (escalas `sw` via
//           SMEM `s_load_dword` e bases de peso em SGPR sem `v_mad_u64_u32` no laço), prólogo `tok_ord` paralelo atrás do
//           prefetch NT `fg` (0 `vmcnt(0)` seriais), bloco único `if (ra_ok)` / fast-path `row_base + 3 < cnt_blk` (menos
//           `saveexec`), epílogo LDS linear sem branches por `reg` + leitura `float2` (`2*lane`, 0 conflito de banco vs
//           `ds_read2st64_b32`) e stores coalescidos (`global_store_short` em `inter_fp8`, `global_store_dwordx2` em
//           `parcial_rotas`);
//         - HC K1 `hc_norm_down_mfma_splitk4_bf16`: `swizzle_xcd8_linear` sobre `(n_blk, r, sk)` (20× reuso L2 local
//           no XCD de `x` e `w_norm`), `readfirstlane` em `wave`, hoist de `lds_inv_rms` fora do K-loop, cargas
//           `w_norm` + `x[0..M_TILES-1]` em paralelo (eliminando `vmcnt(0)` seriais) e escrita `lds.red` sem 8 `saveexec`;
//         - GDN `gdn_passo_fundido_batched_bf16`: `swizzle_xcd8_linear` (1 `req` inteiro de 48 cabeças por XCD em B=8),
//           `PtrGlobal` (`address_space(1)`, 0 `flat_*` -> 100% `global_*`), `readfirstlane` em `wave`, 4 barreiras/token
//           (vs 7 em v13, com overlap de `core+RMSNorm+gate` de `j` atrás de `snap+conv1d` de `j+1`) e padding `132` em
//           `lds_red` (0 conflito de banco 2-way em `ds_read2st64_b32`).
//         Salto v13 (Wave 6A, ABI v5, 32 símbolos `mk_fn_*`): MoE FP8 F32 em lote com padrão do host
//         `FLASH_MOE_F32_LOTE_MAX_L=8` (`sn40_sk5 + down_scatter_n64_f32` em `L <= 8`, `max_blocos <= 80`: `B=1/B=2` e
//         drafts `d2/d3`); `sn20_sk5` (`Grid=(20, max_blocos)`, `Block=320`, `Occ=4 = 20 waves/CU`, `5.120 B` LDS,
//         2 tiles N/CTA, 4× reuso de `fa`) + `down_scatter_n128_f32` (`Grid=(20, max_blocos)`, `Block=320`, `Occ=4`,
//         `11.200 B` LDS em union, quantização 1×128 fundida sob prefetch `w2`) disponíveis para `FLASH_MOE_F32_LOTE_MAX_L > 8`
//         (`9 <= L <= 32`, `80 < max_blocos <= 320`), preservando 100% o caminho `B=1` (`sn40_sk5` `max_blocos <= 40`).
//         Salto v12 (ABI v4, 30 símbolos): PODA-2 v2 (Fase 1 ping-pong cross-tile em `L<=8` + `K_TILE=256` em `9<=L<=32`,
//         Fase 3 paralela `Grid=(n_split, L)` `Occ=4` + redução DPP) e HC K2 com prefetch NT + double-buffer `w[2]`.
//         Nota numérica (A5/A9): a ordem associativa BF16/FP32 difere entre `L=1` (`fmaf` escalar / 5 waves) e
//         MFMA `L>=2` (`16×16×16`, Split-K e redução `((m0+m1)+m2)+m3`), entre `sn40_sk5`/`sn20_sk5` (Split-K=5) e
//         `sk8`/`sk4`/`sk2`, bem como entre `persistente.hsaco` e este caminho HIP Graph; não se afirma igualdade
//         bit-a-bit não medida — a verificação de divergência em silício e de A/B depende de medição real na MI300X.
//         Onda 2 B=1 Vales HBM3 (`T6-Flash`, ABI v8, 39 símbolos obrigatórios `SIMBOLOS_FLASH_DECODE_ABI_V8` + 1 opcional
//         `mk_fn_out_proj_hc_injetar_sk2_bf16` = 40 exports `mk_fn_*`):
//         - Atenção QSA densa 1-pass (`mk_fn_qsa_batched_bf16` com `eh_longo < 0`, `kernel_fn_qsa_curto_1pass_gate_batched_bf16`):
//           `Grid=(24, L)`, `Block=512`, `Occ=2`, `16,1 KiB` LDS, 16 splits intra-CTA em LDS sem `tmp_o`/`tmp_ml` e sem
//           `combinar_gate`, 0-ULP bit-idêntico ao Split-KV denso + D-R32-1 (ativado em silício apenas em `B=1`);
//         - Prólogo MTP3 fundido (`mk_fn_draft_prologo_embed_norms_bf16`): 1 lançamento
//           `embed_gather + gemma_rmsnorm(2560) || gemma_rmsnorm(10240)` 0-ULP bit-idêntico.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr uint32_t kFlashDecodeAbiVersao = 8u;
constexpr uint32_t kMaxLDec = 32u;
constexpr uint32_t kMaxBLote = 8u;
constexpr uint32_t kMaxRDec = 320u;        // 32 tokens × top-10 experts
constexpr uint32_t kOculto = 2560u;
constexpr uint32_t kVocabQwen38 = 248320u;
constexpr uint32_t kHcLarg = 10240u;       // 4 × 2560
constexpr uint32_t kHcLowRank = 320u;
constexpr uint32_t kPleCols = 160u;        // 16 cabeças × 160 = 2560
constexpr uint32_t kGdnCamadas = 36u;
constexpr uint32_t kGdnHv = 48u;
constexpr uint32_t kGdnConvC = 10240u;     // 2048 Q + 2048 K + 6144 V
constexpr uint32_t kGdnZDim = 6144u;       // 48 × 128
constexpr uint32_t kGdnQkvzba = 16480u;    // 10240 + 6144 + 48 + 48
constexpr uint32_t kGdnReplayStrideF4 = 65u;   // 260 floats = 65 float4 alinhados a 16 B ([0]=dec, [1..3]=0, [4..131]=k, [132..259]=delta)
constexpr uint32_t kQsaHq = 24u;
constexpr uint32_t kQsaHkv = 2u;
constexpr uint32_t kQsaQkv = 13312u;       // 6144 gate + 6144 Q + 512 K + 512 V
constexpr uint32_t kQsaNSplit = 16u;
constexpr uint32_t kMoeExperts = 512u;
constexpr uint32_t kMoeTopK = 10u;
constexpr uint32_t kMoeInter = 640u;
constexpr float kQsaEscalaLog2e = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)
constexpr float kInvSqrt2560 = 0.01976423537605237f;              // 2560^-0.5
constexpr float kInvSqrt128 = 0.08838834764831845f;               // 128^-0.5

#if defined(__clang__)
using F32x4 = float __attribute__((ext_vector_type(4)));
using BF16x4 = short __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
#else
using F32x4 = float __attribute__((vector_size(16)));
using BF16x4 = short __attribute__((vector_size(8)));
using U32x4 = uint32_t __attribute__((vector_size(16)));
#endif

__device__ __forceinline__ uint4 carregar_u4_nt(const uint4* ptr) {
#if defined(__clang__)
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t carregar_u32_nt(const uint32_t* ptr) {
#if defined(__clang__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
template <typename T>
using PtrGlobal = T __attribute__((address_space(1)))*;
template <typename T>
using PtrGlobalConst = const T __attribute__((address_space(1)))*;
#else
template <typename T>
using PtrGlobal = T*;
template <typename T>
using PtrGlobalConst = const T*;
#endif

// @llmdoc Leitura temporal de 128 bits (`F32x4`) em `address_space(1)` (0 `flat_*`, cacheada em L2/L3).
__device__ __forceinline__ F32x4 carregar_f4_global(PtrGlobalConst<F32x4> ptr) {
    return *ptr;
}

// @llmdoc Escrita temporal de 128 bits (`F32x4`) em `address_space(1)` (0 `flat_*`, cacheada em L2/L3).
__device__ __forceinline__ void armazenar_f4_global(PtrGlobal<F32x4> ptr, F32x4 v) {
    *ptr = v;
}

// @llmdoc Leitura streaming não-temporal de 128 bits (`F32x4`) em `address_space(1)` (0 `flat_*`, sem poluição L2/L3).
__device__ __forceinline__ F32x4 carregar_f4_nt(PtrGlobalConst<F32x4> ptr) {
#if defined(__clang__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

// @llmdoc Escrita streaming não-temporal de 128 bits (`F32x4`) em `address_space(1)` (0 `flat_*`, sem write-allocate L2/L3).
__device__ __forceinline__ void armazenar_f4_nt(PtrGlobal<F32x4> ptr, F32x4 v) {
#if defined(__clang__)
    __builtin_nontemporal_store(v, ptr);
#else
    *ptr = v;
#endif
}

#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
// @llmdoc Leitura streaming não-temporal de 128 bits (`uint4`) em `address_space(1)` (0 `flat_*`, base SGPR preservada).
__device__ __forceinline__ uint4 carregar_u4_nt(PtrGlobalConst<uint4> ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<PtrGlobalConst<U32x4>>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// @llmdoc Leitura streaming não-temporal de 128 bits (`F32x4`) para ponteiros de argumento `__global__`.
__device__ __forceinline__ F32x4 carregar_f4_nt(const F32x4* ptr) {
    return __builtin_nontemporal_load(ptr);
}

// @llmdoc Escrita streaming não-temporal de 128 bits (`F32x4`) para ponteiros de argumento `__global__`.
__device__ __forceinline__ void armazenar_f4_nt(F32x4* ptr, F32x4 v) {
    __builtin_nontemporal_store(v, ptr);
}
#endif

// @llmdoc Bijeção linear XCD-8 (`gfx942` MI300X, 8 XCDs / 4 MiB L2 por XCD): reagrupa blocos consecutivos
//         (`wg_id in [0, total)`) no mesmo XCD para maximizar reuso L2 local quando `gridDim.x` não é múltiplo de 8
//         ou dispersa blocos que compartilham ativações entre XCDs distintos.
__device__ __forceinline__ uint32_t swizzle_xcd8_linear(uint32_t wg_id, uint32_t total) {
    const uint32_t xcd = wg_id & 7u;
    const uint32_t slot = wg_id >> 3;
    const uint32_t base = total >> 3;
    const uint32_t rem = total & 7u;
    return xcd * base + ((xcd < rem) ? xcd : rem) + slot;
}

// @llmdoc Mantém ponteiro uniforme de wave em par SGPR no `address_space(1)` (0 `flat_*`, 0 `v_add_co_u32` 64-bit).
__device__ __forceinline__ PtrGlobalConst<uint8_t> ptr_para_sgpr_u8(const uint8_t* p) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(addr))));
    const uint32_t hi = uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(addr >> 32))));
    return reinterpret_cast<PtrGlobalConst<uint8_t>>(uint64_t(lo) | (uint64_t(hi) << 32));
}

// @llmdoc Desempacota 1 carga 128-bit `uint4` (`shuffle16x16`) em 2 operandos `long long` MFMA FP8 (`p` par e `p+1` ímpar)
//         via `ds_swizzle_b32` bitmode `0x401F` (`lane ^ 16` em cada meia-wave de 32 lanes, ZERO `ds_bpermute`, ZERO LDS).
//         Ciclo 2: elimina os 2 `v_cndmask` intermediários de `own`, usando diretamente `u.{x,y}` (`sub==0`) e `u.{z,w}` (`sub==1`).
__device__ __forceinline__ void desempacotar_par_w_fp8_swiz(
    uint4 u,
    uint32_t sub,
    long long& out0,
    long long& out1
) {
    const bool eh_sub0 = (sub == 0u);
    const uint32_t send_lo = eh_sub0 ? u.z : u.x;
    const uint32_t send_hi = eh_sub0 ? u.w : u.y;
    const uint32_t recv_lo = uint32_t(__builtin_amdgcn_ds_swizzle(int(send_lo), 0x401F));
    const uint32_t recv_hi = uint32_t(__builtin_amdgcn_ds_swizzle(int(send_hi), 0x401F));
    const uint32_t o0_lo = eh_sub0 ? u.x : recv_lo;
    const uint32_t o0_hi = eh_sub0 ? u.y : recv_hi;
    const uint32_t o1_lo = eh_sub0 ? recv_lo : u.z;
    const uint32_t o1_hi = eh_sub0 ? recv_hi : u.w;
    out0 = static_cast<long long>(uint64_t(o0_lo) | (uint64_t(o0_hi) << 32));
    out1 = static_cast<long long>(uint64_t(o1_lo) | (uint64_t(o1_hi) << 32));
}

__device__ __forceinline__ float bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_para_bf16_rne(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return uint16_t(bits >> 16);
}

// @llmdoc Converte 4 `int8_t` empacotados em `uint32_t` para `BF16x4` bit-exato (todo `int8` em `[-128, 127]` tem os 16 bits
//         inferiores de `float32` nulos, portanto o deslocamento para BF16 é 100% lossless para MFMA `16x16x16bf16_1k`).
__device__ __forceinline__ BF16x4 i8x4_para_bf16x4_mfma(uint32_t d) {
    const float f0 = float(int32_t(d << 24) >> 24);
    const float f1 = float(int32_t(d << 16) >> 24);
    const float f2 = float(int32_t(d << 8) >> 24);
    const float f3 = float(int32_t(d) >> 24);
    const uint32_t lo = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
    const uint32_t hi = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xffff0000u);
    return __builtin_bit_cast(BF16x4, make_uint2(lo, hi));
}

// @llmdoc Controles DPP nativos CDNA3 (`gfx942`): borboletas intra-linha de 16 lanes sem `ds_bpermute` nem `s_waitcnt`.
constexpr int kDppXor1 = 0xB1;         // quad_perm:[1,0,3,2]
constexpr int kDppXor2 = 0x4E;         // quad_perm:[2,3,0,1]
constexpr int kDppMeioEspelho = 0x141; // row_half_mirror (parceiro xor 4 após xor 1,2)
constexpr int kDppEspelho = 0x140;     // row_mirror (parceiro xor 8 após xor 1,2,4)

// @llmdoc Move registrador `uint32_t` entre lanes na mesma linha de 16 via instrução DPP CDNA3.
template <int CTRL>
__device__ __forceinline__ uint32_t dpp_mover_u32(uint32_t v) {
    return uint32_t(__builtin_amdgcn_mov_dpp(int(v), CTRL, 0xF, 0xF, false));
}

// @llmdoc Move registrador `float` entre lanes na mesma linha de 16 via instrução DPP CDNA3.
template <int CTRL>
__device__ __forceinline__ float dpp_mover_f32(float v) {
    return __uint_as_float(dpp_mover_u32<CTRL>(__float_as_uint(v)));
}

// @llmdoc Lê `uint32_t` de um lane fixo da wave64 para SGPR sem tráfego de LDS (`v_readlane_b32`).
__device__ __forceinline__ uint32_t ler_lane_u32(uint32_t v, int lane_src) {
    return uint32_t(__builtin_amdgcn_readlane(int(v), lane_src));
}

// @llmdoc Lê `float` de um lane fixo da wave64 para SGPR sem tráfego de LDS (`v_readlane_b32`).
__device__ __forceinline__ float ler_lane_f32(float v, int lane_src) {
    return __uint_as_float(ler_lane_u32(__float_as_uint(v), lane_src));
}

// @llmdoc Redução de soma em sub-wave16 (cada linha de 16 lanes independente) via DPP (`0 ds_bpermute`).
__device__ __forceinline__ float reduzir_soma_subwave16(float v) {
    v += dpp_mover_f32<kDppXor1>(v);
    v += dpp_mover_f32<kDppXor2>(v);
    v += dpp_mover_f32<kDppMeioEspelho>(v);
    v += dpp_mover_f32<kDppEspelho>(v);
    return v;
}

// @llmdoc Redução de soma em wave64 via DPP + `v_readlane_b32` (`0 ds_bpermute`, `0 s_waitcnt`).
__device__ __forceinline__ float reduzir_soma_wave64(float v) {
    v = reduzir_soma_subwave16(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return (r0 + r1) + (r2 + r3);
}

// @llmdoc Redução de soma em sub-wave32 (`lanes 0..31` e `32..63` independentes) via DPP + `v_readlane_b32`.
__device__ __forceinline__ float reduzir_soma_subwave32(float v) {
    v = reduzir_soma_subwave16(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return (__lane_id() & 32u) ? (r2 + r3) : (r0 + r1);
}

__device__ __forceinline__ float fmax_propagar_nan_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

// @llmdoc Redução de máximo NaN-propagante em sub-wave16 via DPP (`0 ds_bpermute`).
__device__ __forceinline__ float reduzir_max_subwave16_prop_nan(float v) {
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppXor1>(v));
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppXor2>(v));
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppMeioEspelho>(v));
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppEspelho>(v));
    return v;
}

// @llmdoc Redução de máximo IEEE `fmaxf` (ignora NaN) em sub-wave16 via DPP (`0 ds_bpermute`).
__device__ __forceinline__ float reduzir_max_subwave16_fmax(float v) {
    v = fmaxf(v, dpp_mover_f32<kDppXor1>(v));
    v = fmaxf(v, dpp_mover_f32<kDppXor2>(v));
    v = fmaxf(v, dpp_mover_f32<kDppMeioEspelho>(v));
    v = fmaxf(v, dpp_mover_f32<kDppEspelho>(v));
    return v;
}

// @llmdoc Redução de máximo NaN-propagante em wave64 via DPP + `v_readlane_b32` (`0 ds_bpermute`).
__device__ __forceinline__ float reduzir_max_wave64(float v) {
    v = reduzir_max_subwave16_prop_nan(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return fmax_propagar_nan_f32(fmax_propagar_nan_f32(r0, r1), fmax_propagar_nan_f32(r2, r3));
}

// @llmdoc Redução de máximo IEEE `fmaxf` (NaN nunca entra em `lmax`) em wave64 via DPP + `v_readlane_b32`.
__device__ __forceinline__ float reduzir_max_wave64_fmax(float v) {
    v = reduzir_max_subwave16_fmax(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

// @llmdoc Redução de máximo `uint32_t` em grupo de `TPG` (`64` ou `32`) lanes via DPP + `v_readlane_b32` (`0 ds_bpermute`).
template <uint32_t TPG>
__device__ __forceinline__ uint32_t reduzir_max_u32_dpp(uint32_t v) {
    static_assert(TPG == 64u || TPG == 32u, "TPG deve ser 64 ou 32");
    uint32_t o = dpp_mover_u32<kDppXor1>(v);
    v = (o > v) ? o : v;
    o = dpp_mover_u32<kDppXor2>(v);
    v = (o > v) ? o : v;
    o = dpp_mover_u32<kDppMeioEspelho>(v);
    v = (o > v) ? o : v;
    o = dpp_mover_u32<kDppEspelho>(v);
    v = (o > v) ? o : v;
    const uint32_t r0 = ler_lane_u32(v, 0);
    const uint32_t r1 = ler_lane_u32(v, 16);
    const uint32_t r2 = ler_lane_u32(v, 32);
    const uint32_t r3 = ler_lane_u32(v, 48);
    const uint32_t m01 = (r1 > r0) ? r1 : r0;
    const uint32_t m23 = (r3 > r2) ? r3 : r2;
    if constexpr (TPG == 64u) {
        return (m23 > m01) ? m23 : m01;
    } else {
        return (__lane_id() & 32u) ? m23 : m01;
    }
}

// @llmdoc Varredura inclusiva `int32_t` branchless em wave64 via `update_dpp` (`row_shr:1/2/4/8`) + `readlane` (`0 ds_bpermute`).
__device__ __forceinline__ int32_t varredura_inclusiva_wave64_i32(int32_t v, uint32_t lane) {
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xF, 0xF, true);
    const int32_t s0 = __builtin_amdgcn_readlane(v, 15);
    const int32_t s1 = __builtin_amdgcn_readlane(v, 31);
    const int32_t s2 = __builtin_amdgcn_readlane(v, 47);
    const uint32_t linha = lane >> 4;
    const int32_t s01 = s0 + s1;
    const int32_t s012 = s01 + s2;
    const int32_t add_lo = (linha == 1u) ? s0 : 0;
    const int32_t add_hi = (linha == 2u) ? s01 : s012;
    return v + ((linha >= 2u) ? add_hi : add_lo);
}

// @llmdoc Varredura inclusiva `uint32_t` em wave64 via `update_dpp` (`row_shr:1/2/4/8`) + `readlane` (`0 ds_bpermute`).
__device__ __forceinline__ uint32_t varredura_inclusiva_wave64_u32(uint32_t v, uint32_t lane) {
    return uint32_t(varredura_inclusiva_wave64_i32(int32_t(v), lane));
}

__device__ __forceinline__ void quantizar_par_fp8_fnuz_1x128(
    float x0,
    float x1,
    uint32_t lane,
    float* sa_slot,
    uint8_t* dst0,
    uint8_t* dst1
) {
    const float abs_par = (isnan(x0) || isnan(x1)) ? NAN : fmaxf(fabsf(x0), fabsf(x1));
    const float maximo = reduzir_max_wave64(abs_par);
    const bool bloco_nan = isnan(maximo);
    const float escala = bloco_nan ? NAN : (fmaxf(maximo, 1e-10f) * (1.0f / 240.0f));
    if (lane == 0u) *sa_slot = escala;
    const float inv = __builtin_amdgcn_rcpf(escala);
    const float s0 = x0 * inv;
    const float s1 = x1 * inv;
    const float a = fminf(240.0f, fmaxf(-240.0f, s0));
    const float b = fminf(240.0f, fmaxf(-240.0f, s1));
    const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    *dst0 = (bloco_nan || isnan(x0) || isnan(s0)) ? uint8_t(0x80u) : uint8_t(bits);
    *dst1 = (bloco_nan || isnan(x1) || isnan(s1)) ? uint8_t(0x80u) : uint8_t(bits >> 8);
}

// @llmdoc Variante coalescida 16-bit (`global_store_short`) de `quantizar_par_fp8_fnuz_1x128` para pares adjacentes
//         `(2*lane, 2*lane+1)`: produz exatamente os mesmos bytes FP8 E4M3FNUZ e a mesma propagação `NaN -> 0x80u`
//         em 1 única transação de 128 B por wave (metade dos `global_store_byte`).
__device__ __forceinline__ void quantizar_par_fp8_fnuz_1x128_u16(
    float x0,
    float x1,
    uint32_t lane,
    float* sa_slot,
    uint16_t* dst_u16
) {
    const float abs_par = (isnan(x0) || isnan(x1)) ? NAN : fmaxf(fabsf(x0), fabsf(x1));
    const float maximo = reduzir_max_wave64(abs_par);
    const bool bloco_nan = isnan(maximo);
    const float escala = bloco_nan ? NAN : (fmaxf(maximo, 1e-10f) * (1.0f / 240.0f));
    if (lane == 0u) *sa_slot = escala;
    const float inv = __builtin_amdgcn_rcpf(escala);
    const float s0 = x0 * inv;
    const float s1 = x1 * inv;
    const float a = fminf(240.0f, fmaxf(-240.0f, s0));
    const float b = fminf(240.0f, fmaxf(-240.0f, s1));
    const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    const uint16_t q0 = (bloco_nan || isnan(x0) || isnan(s0)) ? uint16_t(0x80u) : uint16_t(bits & 0xffu);
    const uint16_t q1 = (bloco_nan || isnan(x1) || isnan(s1)) ? uint16_t(0x80u) : uint16_t((bits >> 8) & 0xffu);
    *dst_u16 = uint16_t(q0 | (q1 << 8));
}

__device__ __forceinline__ uint32_t clampear_aceitos_req(int32_t ac_raw, uint32_t T) {
    if (ac_raw < 1) return 1u;
    const uint32_t ac = uint32_t(ac_raw);
    return (ac > T) ? T : ac;
}

__device__ __forceinline__ float dot_u4_bf16_acc(uint4 a, uint4 b, float acc) {
    const uint32_t ax[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bx[4] = {b.x, b.y, b.z, b.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(bf16_para_f32(uint16_t(ax[j])), bf16_para_f32(uint16_t(bx[j])), acc);
        acc = fmaf(bf16_para_f32(uint16_t(ax[j] >> 16)), bf16_para_f32(uint16_t(bx[j] >> 16)), acc);
    }
    return acc;
}

__device__ __forceinline__ float accum_normed_dot_u4(
    uint4 px,
    uint4 pw_norm,
    uint4 pw_down,
    float inv_rms,
    float acc,
    uint4& normed_out_u4
) {
    const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
    const uint32_t an[4] = {pw_norm.x, pw_norm.y, pw_norm.z, pw_norm.w};
    const uint32_t ad[4] = {pw_down.x, pw_down.y, pw_down.z, pw_down.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x0 = bf16_para_f32(uint16_t(ax[j]));
        const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
        const float w0 = 1.0f + bf16_para_f32(uint16_t(an[j]));
        const float w1 = 1.0f + bf16_para_f32(uint16_t(an[j] >> 16));
        const uint16_t n0_bf = f32_para_bf16_rne(x0 * inv_rms * w0);
        const uint16_t n1_bf = f32_para_bf16_rne(x1 * inv_rms * w1);
        ao[j] = uint32_t(n0_bf) | (uint32_t(n1_bf) << 16);
        acc = fmaf(bf16_para_f32(n0_bf), bf16_para_f32(uint16_t(ad[j])), acc);
        acc = fmaf(bf16_para_f32(n1_bf), bf16_para_f32(uint16_t(ad[j] >> 16)), acc);
    }
    normed_out_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
    return acc;
}

// @llmdoc Converte bits brutos IEEE-754 FP32 em chave `uint32_t` ordenável sem branch (`NaN -> 0xffffffff`, `-0.0 == +0.0`,
//         mínimo válido `-inf -> 0x007fffff`, logo `0u` é sentinela impossível para qualquer float32 válido).
__device__ __forceinline__ uint32_t uint_float_para_chave_radix_ord(uint32_t u) {
    const uint32_t abs_u = u & 0x7fffffffu;
    if (u == 0x80000000u) u = 0u;
    const uint32_t mask = uint32_t(int32_t(u) >> 31) | 0x80000000u;
    const uint32_t ord = u ^ mask;
    return (abs_u > 0x7f800000u) ? 0xffffffffu : ord;
}

__device__ __forceinline__ uint32_t float_para_chave_radix_ord(float x) {
    return uint_float_para_chave_radix_ord(__float_as_uint(x));
}

// @llmdoc Prefixo exclusivo + total de 16 contadores de wave em 1 `ds_read_b32` + 4 DPP (`row_shr:1/2/4/8`) + 2 `readlane` (`0 ds_bpermute`).
__device__ __forceinline__ void somar_prefixo_16_dpp(
    const uint32_t (&arr)[16],
    uint32_t lane,
    uint32_t wave_s,
    uint32_t& out_off,
    uint32_t& out_tot
) {
    const uint32_t v = (lane < 16u) ? arr[lane] : 0u;
    int32_t s = int32_t(v);
    s += __builtin_amdgcn_update_dpp(0, s, 0x111, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x112, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x114, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x118, 0xF, 0xF, true);
    const uint32_t exc = uint32_t(s) - v;
    out_off = uint32_t(__builtin_amdgcn_readlane(int(exc), int(wave_s)));
    out_tot = uint32_t(__builtin_amdgcn_readlane(s, 15));
}

// @llmdoc Acumula 4 buckets `uint32_t` por lane em `lds_hist` removendo até 2 buckets quentes da wave via `__ballot`+`__popcll`
//         (corta contenção de `ds_add_u32` em até 64× quando scores reais se concentram em poucos expoentes) + coalescência intra-thread.
__device__ __forceinline__ void acumular_hist4_wave(
    uint32_t* lds_hist,
    uint32_t lane,
    uint32_t b0,
    uint32_t b1_i,
    uint32_t b2_i,
    uint32_t b3_i
) {
    const uint64_t m_act = __ballot(true);
    const uint32_t fl0 = uint32_t(__builtin_ctzll(m_act));
    const uint32_t b_hot = uint32_t(__builtin_amdgcn_readlane(int(b0), int(fl0)));
    const bool h0 = (b0 == b_hot);
    const bool h1 = (b1_i == b_hot);
    const bool h2 = (b2_i == b_hot);
    const bool h3 = (b3_i == b_hot);
    const uint32_t cnt_hot =
        uint32_t(__popcll(__ballot(h0))) + uint32_t(__popcll(__ballot(h1))) +
        uint32_t(__popcll(__ballot(h2))) + uint32_t(__popcll(__ballot(h3)));
    if (lane == fl0) {
        atomicAdd(&lds_hist[b_hot], cnt_hot);
    }
    if (h0) b0 = 0xffffffffu;
    if (h1) b1_i = 0xffffffffu;
    if (h2) b2_i = 0xffffffffu;
    if (h3) b3_i = 0xffffffffu;

    const uint32_t rem_any =
        (b0 != 0xffffffffu) ? b0 : ((b1_i != 0xffffffffu) ? b1_i : ((b2_i != 0xffffffffu) ? b2_i : b3_i));
    const uint64_t m_rem = __ballot(rem_any != 0xffffffffu);
    if (m_rem == 0ull) return;

    const uint32_t fl1 = uint32_t(__builtin_ctzll(m_rem));
    const uint32_t b_hot2 = uint32_t(__builtin_amdgcn_readlane(int(rem_any), int(fl1)));
    const bool p0 = (b0 == b_hot2);
    const bool p1 = (b1_i == b_hot2);
    const bool p2 = (b2_i == b_hot2);
    const bool p3 = (b3_i == b_hot2);
    const uint32_t cnt_hot2 =
        uint32_t(__popcll(__ballot(p0))) + uint32_t(__popcll(__ballot(p1))) +
        uint32_t(__popcll(__ballot(p2))) + uint32_t(__popcll(__ballot(p3)));
    if (lane == fl1) {
        atomicAdd(&lds_hist[b_hot2], cnt_hot2);
    }
    if (p0) b0 = 0xffffffffu;
    if (p1) b1_i = 0xffffffffu;
    if (p2) b2_i = 0xffffffffu;
    if (p3) b3_i = 0xffffffffu;

    if (b0 != 0xffffffffu) {
        uint32_t c0 = 1u;
        if (b1_i == b0) { ++c0; b1_i = 0xffffffffu; }
        if (b2_i == b0) { ++c0; b2_i = 0xffffffffu; }
        if (b3_i == b0) { ++c0; b3_i = 0xffffffffu; }
        atomicAdd(&lds_hist[b0], c0);
    }
    if (b1_i != 0xffffffffu) {
        uint32_t c1 = 1u;
        if (b2_i == b1_i) { ++c1; b2_i = 0xffffffffu; }
        if (b3_i == b1_i) { ++c1; b3_i = 0xffffffffu; }
        atomicAdd(&lds_hist[b1_i], c1);
    }
    if (b2_i != 0xffffffffu) {
        uint32_t c2 = 1u;
        if (b3_i == b2_i) { ++c2; b3_i = 0xffffffffu; }
        atomicAdd(&lds_hist[b2_i], c2);
    }
    if (b3_i != 0xffffffffu) {
        atomicAdd(&lds_hist[b3_i], 1u);
    }
}

// @llmdoc Acumula 1 bucket condicional por lane em `hist` com skip rápido de wave vazia e coalescência do bucket quente (`0 ds_bpermute`).
__device__ __forceinline__ void acumular_hist1_wave(
    uint32_t* hist,
    uint32_t lane,
    bool hit,
    uint32_t bucket
) {
    const uint64_t m_hit = __ballot(hit);
    if (m_hit == 0ull) return;
    const uint32_t fl = uint32_t(__builtin_ctzll(m_hit));
    const uint32_t b_hot = uint32_t(__builtin_amdgcn_readlane(int(bucket), int(fl)));
    const uint64_t m_same = __ballot(hit && (bucket == b_hot));
    if (lane == fl) {
        atomicAdd(&hist[b_hot], uint32_t(__popcll(m_same)));
    }
    if (hit && (bucket != b_hot)) {
        atomicAdd(&hist[bucket], 1u);
    }
}

// Comparador NaN-aware para top-k decrescente (regra D-R32-1 / `torch.topk(..., largest=True)`):
// NaN vence finito; entre dois NaNs vence o menor índice; entre finitos vence maior valor e menor índice no empate.
__device__ __forceinline__ bool eh_melhor_topk_f32(float v, int32_t i, float bv, int32_t bi) {
    const bool v_nan = isnan(v);
    const bool bv_nan = isnan(bv);
    if (v_nan) return !bv_nan || (i < bi);
    if (bv_nan) return false;
    return (v > bv) || (v == bv && i < bi);
}

// Chave ordenável branchless `uint32_t` para logits BF16 (`idx in 0..511`), equivalente 100% a `eh_melhor_topk_f32`:
// `0u` = sentinela vazio (estritamente menor que `-INFINITY`, pois `chave(-INF) = 0x007f << 16 > 0`), `-0.0 == +0.0`,
// `NaN -> 0xffff` vence `+INF (0xff80)`, e menor `idx` vence no empate (`0xffffu - idx`). Habilita `v_max_u32` (1 ciclo)
// e redução DPP 100% intra-registrador (`0 ds_bpermute`).
__device__ __forceinline__ uint32_t bf16_para_chave_radix_ord(uint16_t b) {
    const uint32_t u = uint32_t(b);
    const bool eh_nan = (u & 0x7fffu) > 0x7f80u;
    const uint32_t u_norm = (u == 0x8000u) ? 0u : u;
    const uint32_t chave_fin = (u_norm & 0x8000u) ? ((~u_norm) & 0xffffu) : (u_norm ^ 0x8000u);
    return eh_nan ? 0xffffu : chave_fin;
}

__device__ __forceinline__ uint32_t chave_ord_topk_bf16(uint16_t b, uint32_t idx) {
    return (bf16_para_chave_radix_ord(b) << 16) | (0xffffu - idx);
}

// @llmdoc Decodifica chave empacotada `uint32_t` de `chave_ord_topk_bf16` de volta para `float` exato (100% branchless).
__device__ __forceinline__ float chave_topk_bf16_para_f32(uint32_t chave) {
    const uint32_t k16 = chave >> 16;
    const uint32_t b_fin = (k16 >= 0x8000u) ? (k16 ^ 0x8000u) : ((~k16) & 0xffffu);
    const uint32_t b = (k16 == 0xffffu) ? 0x7fc0u : b_fin;
    return bf16_para_f32(uint16_t(b));
}

// @llmdoc Redução argmax NaN-aware (`eh_melhor_topk_f32`) em sub-wave16 via DPP (`0 ds_bpermute`).
__device__ __forceinline__ void reduzir_argmax_subwave16(float& bv, int32_t& bi) {
    float ov = dpp_mover_f32<kDppXor1>(bv);
    int32_t oi = int32_t(dpp_mover_u32<kDppXor1>(uint32_t(bi)));
    if (eh_melhor_topk_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    ov = dpp_mover_f32<kDppXor2>(bv);
    oi = int32_t(dpp_mover_u32<kDppXor2>(uint32_t(bi)));
    if (eh_melhor_topk_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    ov = dpp_mover_f32<kDppMeioEspelho>(bv);
    oi = int32_t(dpp_mover_u32<kDppMeioEspelho>(uint32_t(bi)));
    if (eh_melhor_topk_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    ov = dpp_mover_f32<kDppEspelho>(bv);
    oi = int32_t(dpp_mover_u32<kDppEspelho>(uint32_t(bi)));
    if (eh_melhor_topk_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }
}

// @llmdoc Redução argmax NaN-aware (`eh_melhor_topk_f32`) em wave64 via DPP + `v_readlane_b32` (`0 ds_bpermute`).
__device__ __forceinline__ void reduzir_argmax_wave64(float& bv, int32_t& bi) {
    reduzir_argmax_subwave16(bv, bi);
    const float v0 = ler_lane_f32(bv, 0);
    const int32_t i0 = int32_t(ler_lane_u32(uint32_t(bi), 0));
    const float v1 = ler_lane_f32(bv, 16);
    const int32_t i1 = int32_t(ler_lane_u32(uint32_t(bi), 16));
    const float v2 = ler_lane_f32(bv, 32);
    const int32_t i2 = int32_t(ler_lane_u32(uint32_t(bi), 32));
    const float v3 = ler_lane_f32(bv, 48);
    const int32_t i3 = int32_t(ler_lane_u32(uint32_t(bi), 48));
    bv = v0;
    bi = i0;
    if (eh_melhor_topk_f32(v1, i1, bv, bi)) { bv = v1; bi = i1; }
    if (eh_melhor_topk_f32(v2, i2, bv, bi)) { bv = v2; bi = i2; }
    if (eh_melhor_topk_f32(v3, i3, bv, bi)) { bv = v3; bi = i3; }
}

// =================================================================================================
// 0. EMBEDDING + EXPANSÃO HC EM 1 LANÇAMENTO (`[L] -> [L, 10240]`, `Occ=4`, 0 LDS, 0 spill)
// =================================================================================================

__global__ __launch_bounds__(256, 4) void kernel_fn_embed_hc_expand_bf16(
    const int32_t* __restrict__ ids_in,
    const uint16_t* __restrict__ w_embed,
    uint16_t* __restrict__ x_hc_out,
    uint32_t L
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const int32_t tid_raw = ids_in[tok];
    uint4* dst_u4 = reinterpret_cast<uint4*>(x_hc_out + uint64_t(tok) * kHcLarg);

    // Proteção defensiva complementar dentro de HIP Graph (A4): nunca ler `w_embed` fora de `[0, VOCAB_QWEN38)`;
    // emite BF16 NaN (`0x7FC0`) para sinalizar erro visível sem page fault na GPU.
    if (tid_raw < 0 || uint32_t(tid_raw) >= kVocabQwen38) {
        const uint4 v_nan = make_uint4(0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u);
        for (uint32_t c = tid; c < 320u; c += 256u) {
            dst_u4[0u * 320u + c] = v_nan;
            dst_u4[1u * 320u + c] = v_nan;
            dst_u4[2u * 320u + c] = v_nan;
            dst_u4[3u * 320u + c] = v_nan;
        }
        return;
    }

    const uint64_t id = uint64_t(uint32_t(tid_raw));
    const uint4* emb_u4 = reinterpret_cast<const uint4*>(w_embed + id * kOculto);

    // 2560 BF16 = 320 uint4 (tid < 320 com passo 256 -> 1 ou 2 iterações).
    for (uint32_t c = tid; c < 320u; c += 256u) {
        const uint4 v = emb_u4[c];
        dst_u4[0u * 320u + c] = v;
        dst_u4[1u * 320u + c] = v;
        dst_u4[2u * 320u + c] = v;
        dst_u4[3u * 320u + c] = v;
    }
}

__global__ __launch_bounds__(256, 4) void kernel_fn_embed_gather_bf16(
    const int32_t* __restrict__ ids_in,
    const uint16_t* __restrict__ w_embed,
    uint16_t* __restrict__ emb_out,
    uint32_t L
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const int32_t tid_raw = ids_in[tok];
    uint4* dst_u4 = reinterpret_cast<uint4*>(emb_out + uint64_t(tok) * kOculto);

    // Proteção defensiva complementar dentro de HIP Graph (A4): emite BF16 NaN (`0x7FC0`) se ID OOB.
    if (tid_raw < 0 || uint32_t(tid_raw) >= kVocabQwen38) {
        const uint4 v_nan = make_uint4(0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u);
        for (uint32_t c = tid; c < 320u; c += 256u) {
            dst_u4[c] = v_nan;
        }
        return;
    }

    const uint64_t id = uint64_t(uint32_t(tid_raw));
    const uint4* emb_u4 = reinterpret_cast<const uint4*>(w_embed + id * kOculto);
    for (uint32_t c = tid; c < 320u; c += 256u) {
        dst_u4[c] = emb_u4[c];
    }
}

// =================================================================================================
// 1. HYPER-CONNECTIONS FUNDIDOS PARA FLASH-NEXT (`H=2560, HC=10240, LOWRANK=320`)
// =================================================================================================

// 1a. Kernel 1 HC `L = 1` (`norm + w_down + silu(bf16(bf16(dot) * 0.25))`):
//     Grid = 320 (1 CTA por linha `n` de `w_down [320, 10240]`), Block = 320 (5 waves64 -> 1 uint4/thread/ramo!).
//     Lê `w_down` 1× coalescido, grava `normed_out` pelos CTAs 0..3 (1 ramo por CTA), 100 B LDS, Occ=4, 0 spill.
__global__ __launch_bounds__(320, 4) void kernel_fn_hc_norm_down_silu_l1_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    uint16_t* __restrict__ down_out
) {
    const uint32_t n = blockIdx.x;
    if (n >= kHcLowRank) return;
    const uint32_t tid = threadIdx.x;   // 0..319
    const uint32_t wave = tid >> 6;     // 0..4
    const uint32_t lane = tid & 63u;

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(w_down + uint64_t(n) * kHcLarg);
    const uint4 wd[4] = {
        wd_u4[0u * 320u + tid],
        wd_u4[1u * 320u + tid],
        wd_u4[2u * 320u + tid],
        wd_u4[3u * 320u + tid],
    };

    __shared__ float lds_sq[4][5];
    __shared__ float lds_dot[5];

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 px = reinterpret_cast<const uint4*>(x + uint64_t(r) * kOculto)[tid];
        const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_sq[r][wave] = sq;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const float soma_sq =
            ((lds_sq[r][0] + lds_sq[r][1]) + (lds_sq[r][2] + lds_sq[r][3])) + lds_sq[r][4];
        const float inv_rms = rsqrtf(soma_sq * (1.0f / 2560.0f) + 1e-6f);
        const uint4 px = reinterpret_cast<const uint4*>(x + uint64_t(r) * kOculto)[tid];
        const uint4 pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * kOculto)[tid];
        uint4 normed_u4;
        acc = accum_normed_dot_u4(px, pw, wd[r], inv_rms, acc, normed_u4);
        if (n == r) {
            reinterpret_cast<uint4*>(normed_out + uint64_t(r) * kOculto)[tid] = normed_u4;
        }
    }

    acc = reduzir_soma_wave64(acc);
    if (lane == 0u) lds_dot[wave] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float tot = ((lds_dot[0] + lds_dot[1]) + (lds_dot[2] + lds_dot[3])) + lds_dot[4];
        const uint16_t down_bf = f32_para_bf16_rne(tot);
        const float v = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(down_bf) * 0.25f));
        down_out[n] = f32_para_bf16_rne(v * (1.0f / (1.0f + expf(-v))));
    }
}

// 1b-w16-l4. Macro-Kernel 1 HC FUSED Onda 2 (`N_BLK = 32`, `Grid = (10, 4, 5) = 200 CTAs`, `Block = 1024` = 16 waves/CTA)
//            para `2 <= L <= 4` (`B = 1`!):
//            - 200 CTAs <= 304 CUs = 1 única onda sem tail wave (`200 = 25 × 8` XCDs exatos via `swizzle_xcd8_linear`),
//              2× menos tráfego L2 de `x` e 2× menos RMSNorm redundante vs `splitk5_l4` (`400 CTAs`, 2 ondas);
//            - `waves 0..L-1` normalizam 1 token cada (ZERO loop!) emitindo `x[0..4]` + `w_norm` (L2) ANTES de `reg_w0`/`reg_w1`
//              NT (`asm memory`); `waves L..15` disparam `reg_w0`/`reg_w1` NT imediatamente no ciclo 0;
//            - `lds_norm[4][128]` (`4 KiB`) + `lds_w[32][128]` (`32 KiB`) + `lds_red[8][4][32]` (`4 KiB`) = `40 KiB <= 64 KiB`
//              FORA da union -> apenas 2 `__syncthreads()` totais, 4 MFMAs/wave, grava `parcial_down [20, L, 320]` (`128 B` coalescido).
// @llmdoc Campanha 2 Onda 2 (Frente B) HC K1 `2<=L<=4` (`B=1`): `Block=1024` (4 waves/SIMD), `N_BLK=32`, 200 CTAs em
//         1 onda (`25/XCD`), 2 barreiras totais (`40 KiB` LDS), `0 ds_bpermute`, `<= 128` VGPRs e 0 spill.
__global__ __launch_bounds__(1024, 1) void kernel_fn_hc_norm_down_mfma_w16_n32_l4_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 10u || blockIdx.y >= 4u || blockIdx.z >= 5u) return;
    const uint32_t wg_id = (blockIdx.z * 4u + blockIdx.y) * 10u + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, 200u);
    const uint32_t rsk = swz_id / 10u;
    const uint32_t n_blk = swz_id - rsk * 10u;  // 0..9  -> 10 × 32 = 320 linhas de w_down [320, 10240]
    const uint32_t sk = rsk >> 2;               // 0..4  -> fatia K de 512 elementos (`5 × 512 = 2560` exato!)
    const uint32_t r = rsk & 3u;                // 0..3  -> ramo HC

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;    // 0..63 -> 512 BF16 contíguos
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ union {
        uint4 u4[4][64];
        uint64_t u64[4][128];
    } lds_norm;                               //  4.096 B (`ds_write_b128` + swizzle XOR 0 conflito)
    __shared__ union {
        uint4 u4[32][64];
        uint64_t u64[32][128];
    } lds_w;                                  // 32.768 B (`ds_write_b128` + swizzle XOR 0 conflito)
    __shared__ float lds_red[8][4][32];       //  4.096 B -> total 40.960 B (`40 KiB <= 64 KiB`, 2 barreiras!)

    const uint32_t k_sk_base = sk * 512u;
    const uint16_t* w_down_base = w_down + uint64_t(r) * kOculto + k_sk_base;
    const uint32_t w_row0 = n_blk * 32u + wave_s;
    const uint32_t w_row1 = w_row0 + 16u;

    uint4 px[5];
    uint4 pw = make_uint4(0u, 0u, 0u, 0u);
    if (wave_s < L) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (uint64_t(wave_s) * 4u + r) * kOculto);
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            px[it] = x_u4[it * 64u + lane];
        }
        pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * kOculto + k_sk_base)[lane];
    }
    asm volatile("" ::: "memory");

    const uint4 reg_w0 = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row0) * kHcLarg) + lane
    );
    const uint4 reg_w1 = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row1) * kHcLarg) + lane
    );

    const uint32_t lane_sw_w = lane ^ (wave_s & 7u);
    const bool trocar_w_s = (wave_s >= 8u);  // SGPR wave-uniforme!

    if (wave_s < L) {
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2560.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * w0)) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * w1)) << 16);
        }
        const uint4 norm_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        if (n_blk == 0u) {
            const uint64_t off_xl = (uint64_t(wave_s) * 4u + r) * kOculto + k_sk_base;
            reinterpret_cast<uint4*>(normed_out + off_xl)[lane] = norm_u4;
        }
        lds_norm.u4[wave_s][lane ^ wave_s] = norm_u4;
    } else if (wave_s < 4u) {
        lds_norm.u4[wave_s][lane ^ wave_s] = make_uint4(0u, 0u, 0u, 0u);
    }

    lds_w.u4[wave_s][lane_sw_w] = trocar_w_s
        ? make_uint4(reg_w0.z, reg_w0.w, reg_w0.x, reg_w0.y) : reg_w0;
    lds_w.u4[wave_s + 16u][lane_sw_w] = trocar_w_s
        ? make_uint4(reg_w1.z, reg_w1.w, reg_w1.x, reg_w1.y) : reg_w1;
    __syncthreads();  // Barreira #1: `lds_norm` e `lds_w` prontos!

    const uint32_t w_n = wave_s >> 3;        // 0..1 -> 2 tiles N de 16 (32 colunas/CTA)
    const uint32_t w_k = wave_s & 7u;        // 0..7 -> Split-K=8 (64 BF16 = 4 MFMAs/wave)
    const uint32_t wk_u64_base = w_k * 16u;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t a_row = off16 & 3u;
    const uint32_t off16_7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mk = 0u; mk < 4u; ++mk) {
        const uint32_t col_u64 = wk_u64_base + (mk << 2) + grupo;
        const uint32_t u64_w = (((col_u64 >> 1) ^ off16_7) << 1) | ((col_u64 & 1u) ^ off16_hi);
        const uint32_t u64_a = (((col_u64 >> 1) ^ a_row) << 1) | (col_u64 & 1u);
        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds_w.u64[wn_row_base + off16][u64_w]);
        const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_norm.u64[a_row][u64_a]);
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
    }

    if (grupo == 0u) {
        const uint32_t col_out = wn_row_base + off16;
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds_red[w_k][reg][col_out] = acc[reg];
        }
    }
    __syncthreads();  // Barreira #2 (última!): redução determinística em árvore das 8 fatias.

    if (tid < L * 32u) {
        const uint32_t l = tid >> 5;
        const uint32_t n_loc = tid & 31u;
        const float s0 = (lds_red[0][l][n_loc] + lds_red[1][l][n_loc]) +
                         (lds_red[2][l][n_loc] + lds_red[3][l][n_loc]);
        const float s1 = (lds_red[4][l][n_loc] + lds_red[5][l][n_loc]) +
                         (lds_red[6][l][n_loc] + lds_red[7][l][n_loc]);
        const uint32_t slice_idx = r * 5u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * kHcLowRank + (n_blk * 32u + n_loc)] = s0 + s1;
    }
}

// 1b-w16-l16. Macro-Kernel 1 HC FUSED Onda 2 (`N_BLK = 32`, `Grid = (10, 4, 5) = 200 CTAs`, `Block = 1024`)
//             para `5 <= L <= 16` (`B = 2 / B = 4 / T = 8`):
//             - Cada wave normaliza EXATAMENTE 1 token (`l = wave_s`, ZERO loop!) com 4 waves/SIMD;
//             - Emite TODOS os loads L2 (`x[0..4]` + `w_norm`) ANTES dos 2 loads HBM3 NT `reg_w0`/`reg_w1` (`asm memory`);
//             - `lds_norm[16][128]` (`16 KiB`) + `lds_w[32][128]` (`32 KiB`) + `lds_red[8][16][32]` (`16 KiB`) =
//               `65.536 B` (`64 KiB` exatos FORA da union -> apenas 2 `__syncthreads()` totais, 4 MFMAs/wave!).
// @llmdoc Campanha 2 Onda 2 (Frente B) HC K1 `5<=L<=16`: `Block=1024` (4 waves/SIMD), `N_BLK=32`, 1 token/wave sem loop,
//         2 barreiras totais (`64 KiB` LDS), `200` CTAs (`25/XCD`), `0 ds_bpermute`, `<= 128` VGPRs e 0 spill.
__global__ __launch_bounds__(1024, 1) void kernel_fn_hc_norm_down_mfma_w16_n32_l16_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 10u || blockIdx.y >= 4u || blockIdx.z >= 5u) return;
    const uint32_t wg_id = (blockIdx.z * 4u + blockIdx.y) * 10u + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, 200u);
    const uint32_t rsk = swz_id / 10u;
    const uint32_t n_blk = swz_id - rsk * 10u;  // 0..9
    const uint32_t sk = rsk >> 2;               // 0..4
    const uint32_t r = rsk & 3u;                // 0..3

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_norm[16][128];    // 16.384 B (swizzle XOR `col ^ l`)
    __shared__ uint64_t lds_w[32][128];       // 32.768 B (swizzle XOR `col ^ (row & 15)`)
    __shared__ float lds_red[8][16][32];      // 16.384 B -> 65.536 B exatos (`64 KiB`, 2 barreiras totais!)

    const uint32_t k_sk_base = sk * 512u;
    const uint16_t* w_down_base = w_down + uint64_t(r) * kOculto + k_sk_base;
    const uint32_t w_row0 = n_blk * 32u + wave_s;
    const uint32_t w_row1 = w_row0 + 16u;

    uint4 px[5];
    uint4 pw = make_uint4(0u, 0u, 0u, 0u);
    if (wave_s < L) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (uint64_t(wave_s) * 4u + r) * kOculto);
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            px[it] = x_u4[it * 64u + lane];
        }
        pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * kOculto + k_sk_base)[lane];
    }
    asm volatile("" ::: "memory");

    const uint4 reg_w0 = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row0) * kHcLarg) + lane
    );
    const uint4 reg_w1 = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row1) * kHcLarg) + lane
    );

    const uint32_t c0 = lane * 2u;
    const uint32_t c1 = c0 + 1u;

    if (wave_s < L) {
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2560.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * w0)) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * w1)) << 16);
        }
        if (n_blk == 0u) {
            const uint64_t off_xl = (uint64_t(wave_s) * 4u + r) * kOculto + k_sk_base;
            reinterpret_cast<uint4*>(normed_out + off_xl)[lane] = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        }
        lds_norm[wave_s][c0 ^ wave_s] = uint64_t(ao[0]) | (uint64_t(ao[1]) << 32);
        lds_norm[wave_s][c1 ^ wave_s] = uint64_t(ao[2]) | (uint64_t(ao[3]) << 32);
    } else {
        lds_norm[wave_s][c0 ^ wave_s] = 0ULL;
        lds_norm[wave_s][c1 ^ wave_s] = 0ULL;
    }

    lds_w[wave_s][c0 ^ wave_s] = uint64_t(reg_w0.x) | (uint64_t(reg_w0.y) << 32);
    lds_w[wave_s][c1 ^ wave_s] = uint64_t(reg_w0.z) | (uint64_t(reg_w0.w) << 32);
    lds_w[wave_s + 16u][c0 ^ wave_s] = uint64_t(reg_w1.x) | (uint64_t(reg_w1.y) << 32);
    lds_w[wave_s + 16u][c1 ^ wave_s] = uint64_t(reg_w1.z) | (uint64_t(reg_w1.w) << 32);
    __syncthreads();  // Barreira #1: `lds_norm` e `lds_w` prontos!

    const uint32_t w_n = wave_s >> 3;        // 0..1
    const uint32_t w_k = wave_s & 7u;        // 0..7
    const uint32_t wk_u64_base = w_k * 16u;
    const uint32_t wn_row_base = w_n * 16u;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mk = 0u; mk < 4u; ++mk) {
        const uint32_t col_swiz = (wk_u64_base + (mk << 2) + grupo) ^ off16;
        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds_w[wn_row_base + off16][col_swiz]);
        const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_norm[off16][col_swiz]);
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
    }

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds_red[w_k][l_loc][col_out] = acc[reg];
    }
    __syncthreads();  // Barreira #2 (última!): redução determinística em árvore das 8 fatias.

    if (tid < L * 32u) {
        const uint32_t l = tid >> 5;
        const uint32_t n_loc = tid & 31u;
        const float s0 = (lds_red[0][l][n_loc] + lds_red[1][l][n_loc]) +
                         (lds_red[2][l][n_loc] + lds_red[3][l][n_loc]);
        const float s1 = (lds_red[4][l][n_loc] + lds_red[5][l][n_loc]) +
                         (lds_red[6][l][n_loc] + lds_red[7][l][n_loc]);
        const uint32_t slice_idx = r * 5u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * kHcLowRank + (n_blk * 32u + n_loc)] = s0 + s1;
    }
}

// 1b-w16-l32. Macro-Kernel 1 HC FUSED Onda 2 (`N_BLK = 32`, `Grid = (10, 4, 5) = 200 CTAs`, `Block = 1024`)
//             para `17 <= L <= 32` (`B = 8`!):
//             - Arquitetura vencedora Qwen4 Onda 1 (`6,9 us` em silício!) adaptada com 200 CTAs (`25/XCD`, 1 onda exata!):
//               ZERO K-loop (`K_SLICE = 512`, `5 × 512 = 2560` exato!), `16 waves/CTA` (4 waves/SIMD), 2 tokens desenrolados
//               por wave (`l0 = wave_s`, `l1 = wave_s + 16`), TODOS os loads L2 (`w_norm` + `px0[5]` + `px1[5]`) ANTES de
//               `reg_w0`/`reg_w1` NT (`asm memory`);
//             - `lds.tiles.norm[32][128]` (`32 KiB`) + `lds.tiles.w[32][128]` (`32 KiB`) = `64 KiB` exatos em union com
//               `lds.red[8][32][32]` (`32 KiB`), 8 MFMAs/wave, 3 barreiras totais, 1024 threads gravam `128 B` coalescidos!
// @llmdoc Campanha 2 Onda 2 (Frente B) HC K1 `17<=L<=32` (`B=8`): `Block=1024` (4 waves/SIMD), `N_BLK=32`, 200 CTAs em
//         1 onda (`25/XCD`), 0 K-loop, 3 barreiras (`64 KiB` LDS), `0 ds_bpermute`, `<= 128` VGPRs e 0 spill.
__global__ __launch_bounds__(1024, 1) void kernel_fn_hc_norm_down_mfma_w16_n32_l32_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 10u || blockIdx.y >= 4u || blockIdx.z >= 5u) return;
    const uint32_t wg_id = (blockIdx.z * 4u + blockIdx.y) * 10u + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, 200u);
    const uint32_t rsk = swz_id / 10u;
    const uint32_t n_blk = swz_id - rsk * 10u;  // 0..9
    const uint32_t sk = rsk >> 2;               // 0..4
    const uint32_t r = rsk & 3u;                // 0..3

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t norm[32][128];  // 32.768 B (swizzle XOR `col ^ (l & 15)`)
            uint64_t w[32][128];     // 32.768 B (swizzle XOR `col ^ (row & 15)`) -> 65.536 B exatos!
        } tiles;
        float red[8][32][32];        // 32.768 B (Split-K=8 × 32 tokens × 32 colunas)
    } lds;

    const uint32_t k_sk_base = sk * 512u;
    const uint16_t* w_down_base = w_down + uint64_t(r) * kOculto + k_sk_base;
    const uint32_t w_row0 = n_blk * 32u + wave_s;
    const uint32_t w_row1 = w_row0 + 16u;
    const uint32_t l0 = wave_s;
    const uint32_t l1 = wave_s + 16u;

    const uint4 pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * kOculto + k_sk_base)[lane];
    uint4 px0[5];
    uint4 px1[5];
    if (l0 < L) {
        const uint4* x_u4_0 = reinterpret_cast<const uint4*>(x + (uint64_t(l0) * 4u + r) * kOculto);
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            px0[it] = x_u4_0[it * 64u + lane];
        }
    }
    if (l1 < L) {
        const uint4* x_u4_1 = reinterpret_cast<const uint4*>(x + (uint64_t(l1) * 4u + r) * kOculto);
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            px1[it] = x_u4_1[it * 64u + lane];
        }
    }
    asm volatile("" ::: "memory");

    const uint4 reg_w0 = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row0) * kHcLarg) + lane
    );
    const uint4 reg_w1 = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row1) * kHcLarg) + lane
    );

    const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
    float wn[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wn[2 * j + 0] = 1.0f + bf16_para_f32(uint16_t(aw[j]));
        wn[2 * j + 1] = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
    }

    const uint32_t c0 = lane * 2u;
    const uint32_t c1 = c0 + 1u;

    auto normalizar_px = [&](uint32_t l, uint64_t row_base, const uint4 (&px)[5]) {
        const uint32_t l_swiz = l & 15u;
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2560.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * wn[2 * j + 0])) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * wn[2 * j + 1])) << 16);
        }
        if (n_blk == 0u) {
            reinterpret_cast<uint4*>(normed_out + row_base + k_sk_base)[lane] =
                make_uint4(ao[0], ao[1], ao[2], ao[3]);
        }
        lds.tiles.norm[l][c0 ^ l_swiz] = uint64_t(ao[0]) | (uint64_t(ao[1]) << 32);
        lds.tiles.norm[l][c1 ^ l_swiz] = uint64_t(ao[2]) | (uint64_t(ao[3]) << 32);
    };

    if (l0 < L) {
        normalizar_px(l0, (uint64_t(l0) * 4u + r) * kOculto, px0);
    } else {
        lds.tiles.norm[l0][c0 ^ wave_s] = 0ULL;
        lds.tiles.norm[l0][c1 ^ wave_s] = 0ULL;
    }
    if (l1 < L) {
        normalizar_px(l1, (uint64_t(l1) * 4u + r) * kOculto, px1);
    } else {
        lds.tiles.norm[l1][c0 ^ wave_s] = 0ULL;
        lds.tiles.norm[l1][c1 ^ wave_s] = 0ULL;
    }

    lds.tiles.w[wave_s][c0 ^ wave_s] = uint64_t(reg_w0.x) | (uint64_t(reg_w0.y) << 32);
    lds.tiles.w[wave_s][c1 ^ wave_s] = uint64_t(reg_w0.z) | (uint64_t(reg_w0.w) << 32);
    lds.tiles.w[wave_s + 16u][c0 ^ wave_s] = uint64_t(reg_w1.x) | (uint64_t(reg_w1.y) << 32);
    lds.tiles.w[wave_s + 16u][c1 ^ wave_s] = uint64_t(reg_w1.z) | (uint64_t(reg_w1.w) << 32);
    __syncthreads();  // Barreira #1: `lds.tiles.norm` e `lds.tiles.w` prontos!

    const uint32_t w_n = wave_s >> 3;        // 0..1 -> 2 tiles N de 16 (32 colunas/CTA)
    const uint32_t w_k = wave_s & 7u;        // 0..7 -> Split-K=8 (64 BF16 = 4 MFMAs/wave)
    const uint32_t wk_u64_base = w_k * 16u;
    const uint32_t wn_row_base = w_n * 16u;

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mk = 0u; mk < 4u; ++mk) {
        const uint32_t col_swiz = (wk_u64_base + (mk << 2) + grupo) ^ off16;
        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[wn_row_base + off16][col_swiz]);
        const BF16x4 a_x0 = __builtin_bit_cast(BF16x4, lds.tiles.norm[off16][col_swiz]);
        const BF16x4 a_x1 = __builtin_bit_cast(BF16x4, lds.tiles.norm[16u + off16][col_swiz]);
        acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x0, b_w, acc0, 0, 0, 0);
        acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x1, b_w, acc1, 0, 0, 0);
    }
    __syncthreads();  // Barreira #2: encerra leitura de `lds.tiles` antes do reuso da union como `lds.red`.

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[w_k][l_loc][col_out] = acc0[reg];
        lds.red[w_k][16u + l_loc][col_out] = acc1[reg];
    }
    __syncthreads();  // Barreira #3 (última!): 100% das 1024 threads reduzem 8 fatias e gravam cachelines de 128 B!

    if (tid < L * 32u) {
        const uint32_t l = tid >> 5;
        const uint32_t n_loc = tid & 31u;
        const float s0 = (lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) +
                         (lds.red[2][l][n_loc] + lds.red[3][l][n_loc]);
        const float s1 = (lds.red[4][l][n_loc] + lds.red[5][l][n_loc]) +
                         (lds.red[6][l][n_loc] + lds.red[7][l][n_loc]);
        const uint32_t slice_idx = r * 5u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * kHcLowRank + (n_blk * 32u + n_loc)] = s0 + s1;
    }
}

// 1b-red. Redução única Onda 3 `parcial_down [20, L, 320]` (`<= 800 KiB` L2/MALL) -> `down_out [L, 320]` (`<= 20 KiB` BF16 L2-tiny!)
//         com SiLU/div4 exato para `5 <= L <= 32`:
//         - `Grid = (L, 5)` com `swizzle_xcd8_linear(wg_id, L * 5u)` (agrupa as 5 fatias `g=0..4` do mesmo token no mesmo XCD,
//           0 false-sharing L2 cross-XCD em `down_out[l]` e balanceamento uniforme nos 8 XCDs);
//         - `Block = 320` (5 waves64 = 100% ativas -> `20 slices × 16 float4 = 320` threads = EXATAMENTE `1` único
//           `global_load_dwordx4` 128-bit/thread com offset 32-bit, ZERO `v_mad_u64_u32`, ZERO stall na fila VMEM!);
//         - `lds.f4[20][16]` (`5.120 B`, `Occ=4`, 0 conflito de banco LDS), `1` única `__syncthreads()` e redução na wave 0
//           preservando 100% a ordem FP32 bit-a-bit idêntica `sum_{r_p=0..3} (((p0+p1)+(p2+p3))+p4)` + `silu_f32` -> BF16 RNE.
// @llmdoc Campanha 2 Onda 3 (Alvo #2) HC redução única `parcial_down -> down_out`: `Block=320` (1 `float4` load/thread,
//         offset 32-bit, `swizzle_xcd8_linear`, `5.120 B` LDS sem conflito, 1 barreira), ordem FP32 100% preservada, 0 spill.
__global__ __launch_bounds__(320, 4) void kernel_fn_hc_parcial_down_silu_bf16(
    const float* __restrict__ parcial_down,
    uint16_t* __restrict__ down_out,
    uint32_t L
) {
    if (blockIdx.x >= L || blockIdx.y >= 5u) return;
    const uint32_t total_ctas = L * 5u;
    const uint32_t wg_id = blockIdx.x * 5u + blockIdx.y;
    const uint32_t swz = swizzle_xcd8_linear(wg_id, total_ctas);
    const uint32_t l = swz / 5u;
    const uint32_t g = swz - l * 5u;  // 0..4
    if (l >= L || g >= 5u) return;

    const uint32_t tid = threadIdx.x;  // 0..319
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 (SGPR!)
    const uint32_t slice = tid >> 4;   // 0..19 (20 slices = 4 ramos × 5 Split-K)
    const uint32_t col_f4 = tid & 15u; // 0..15 (16 float4 = 64 floats = 256 B coalescidos!)

    __shared__ union {
        float4 f4[20][16];
        float f[20][64];
    } lds;  // 5.120 B (`Occ=4` garantido, 0 conflito de banco em `ds_write_b128` e `ds_read_b32`!)

    const uint32_t off_f4 = (slice * L + l) * 80u + g * 16u + col_f4;
    lds.f4[slice][col_f4] = reinterpret_cast<const float4*>(parcial_down)[off_f4];
    __syncthreads();

    if (wave_s == 0u) {
        const uint32_t lane = tid;  // 0..63
        float s = 0.0f;
        #pragma unroll
        for (uint32_t r_p = 0u; r_p < 4u; ++r_p) {
            const float p0 = lds.f[r_p * 5u + 0u][lane];
            const float p1 = lds.f[r_p * 5u + 1u][lane];
            const float p2 = lds.f[r_p * 5u + 2u][lane];
            const float p3 = lds.f[r_p * 5u + 3u][lane];
            const float p4 = lds.f[r_p * 5u + 4u][lane];
            s += ((p0 + p1) + (p2 + p3)) + p4;
        }
        const float v = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s)) * 0.25f));
        down_out[l * kHcLowRank + g * 64u + lane] = f32_para_bf16_rne(v * (1.0f / (1.0f + expf(-v))));
    }
}

// 1b. Macro-Kernel 1 HC FUSED (`Gemma RMSNorm` inline + `w_down [320, 10240]` MFMA 16×16×16 BF16 Split-K=5, ZERO K-loop!)
//     para `2 <= L <= 4` (`B = 1`!): `H = 2560 = 5 × 512` exato!
//     Grid = (20 blocos de N=16, 4 ramos, 5 fatias Split-K de 512) = 400 CTAs, Block = 256 (`__launch_bounds__(256, 3)`
//     -> 912 slots >= 400 CTAs em `21,0 KiB` LDS!). Cada wave `0..3` corresponde ao token `l = wave_s` (SGPR),
//     reaproveita `px[sk]` da Fase A direto em VGPR (0 re-leitura de `x`), dispara `w_down` via `carregar_u4_nt`
//     (1024 B/linha coalescidos, 0 poluição L2/L3) após `x`/`w_norm`, usa `ds_write_b128` + swizzle XOR 128-bit (0 conflito LDS)
//     e executa 8 MFMAs contíguas com apenas 2 `__syncthreads()` totais. Grava `parcial_down[(r*5+sk), l, n]` (`[20, L, 320]` FP32, 0 `atomicAdd`).
// @llmdoc Onda 1 sobre v16-BoB HC K1 `2<=L<=4`: 2 acumuladores `sq0+sq1` (quebra cadeia FMA de 4 ciclos), `ds_write_b128`
//         com swizzle XOR 128-bit + inversão `u64` para `w_row >= 8` (metade dos `ds_write`, 0 conflito LDS), preservando
//         `swizzle_xcd8_linear(wg_id, 400u)`, `wave_s`, `carregar_u4_nt` e `asm volatile("" ::: "memory")`.
__global__ __launch_bounds__(256, 3) void kernel_fn_hc_norm_down_mfma_splitk5_l4_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 20u || blockIdx.y >= 4u || blockIdx.z >= 5u) return;
    const uint32_t wg_id = (blockIdx.z * 4u + blockIdx.y) * 20u + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, 400u);
    const uint32_t rsk = swz_id / 20u;
    const uint32_t n_blk = swz_id - rsk * 20u;  // 0..19 -> 20 × 16 = 320 linhas de w_down [320, 10240]
    const uint32_t sk = rsk >> 2;               // 0..4  -> fatia K de 512 elementos (`5 × 512 = 2560` exato!)
    const uint32_t r = rsk & 3u;                // 0..3  -> ramo HC
    if (n_blk >= 20u || r >= 4u || sk >= 5u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 (SGPR!)
    const uint32_t lane = tid & 63u;    // 0..63 -> 64 × 8 BF16 = 512 exato!
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ union {
        uint4 u4[4][64];
        uint64_t u64[4][128];
    } lds_norm;                                 // 4.096 B (`ds_write_b128` + swizzle XOR)
    __shared__ union {
        uint4 u4[16][64];
        uint64_t u64[16][128];
    } lds_w;                                    // 16.384 B (`ds_write_b128` + swizzle XOR 0 conflito)
    __shared__ float lds_red[4][4][16];         // 1.024 B -> total 21.504 B (`Occ=3` = 912 slots >= 400 CTAs!)

    const uint32_t k_sk_base = sk * 512u;
    const uint4* w_norm_u4 = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * kOculto + k_sk_base);
    const uint16_t* w_down_base = w_down + uint64_t(r) * kOculto + k_sk_base;

    // Carrega `x[wave_s]` (L2) e `w_norm` ANTES de disparar `w_down` NT, sobrepondo HBM3 de `w_down` ao RMSNorm.
    uint4 px[5];
    uint4 pw = make_uint4(0u, 0u, 0u, 0u);
    if (wave_s < L) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (uint64_t(wave_s) * 4u + r) * kOculto);
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            px[it] = x_u4[it * 64u + lane];
        }
        pw = w_norm_u4[lane];
    }
    asm volatile("" ::: "memory");

    // Dispara toda a fatia `w_down` (16 linhas × 512 BF16 = 4 `uint4`/thread via `carregar_u4_nt`).
    uint4 reg_w[4];
    #pragma unroll
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        const uint32_t w_row = wave_s * 4u + ri;
        reg_w[ri] = carregar_u4_nt(
            reinterpret_cast<const uint4*>(w_down_base + uint64_t(n_blk * 16u + w_row) * kHcLarg) + lane
        );
    }

    if (wave_s < L) {
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2560.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * w0)) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * w1)) << 16);
        }
        const uint4 norm_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        if (n_blk == 0u) {
            const uint64_t off_xl = (uint64_t(wave_s) * 4u + r) * kOculto + k_sk_base;
            reinterpret_cast<uint4*>(normed_out + off_xl)[lane] = norm_u4;
        }
        lds_norm.u4[wave_s][lane ^ wave_s] = norm_u4;
    } else {
        lds_norm.u4[wave_s][lane ^ wave_s] = make_uint4(0u, 0u, 0u, 0u);
    }

    const bool trocar_w = (wave_s >= 2u);  // `w_row = wave_s * 4 + ri >= 8` (SGPR!)
    #pragma unroll
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        const uint32_t w_row = wave_s * 4u + ri;
        const uint4 wv = trocar_w
            ? make_uint4(reg_w[ri].z, reg_w[ri].w, reg_w[ri].x, reg_w[ri].y)
            : reg_w[ri];
        lds_w.u4[w_row][lane ^ (w_row & 7u)] = wv;
    }
    __syncthreads();  // Barreira #1: `lds_norm` e `lds_w` prontos para as 8 MFMAs sem K-loop!

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t wave_u64_base = wave_s * 32u;  // 8 MFMAs/wave × 4 uint64_t = 32 uint64_t (128 BF16)
    const uint32_t a_row = off16 & 3u;
    const uint32_t off16_sw7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;
    #pragma unroll
    for (uint32_t mk = 0u; mk < 8u; ++mk) {
        const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
        const uint32_t u64_w = (((col_u64 >> 1) ^ off16_sw7) << 1) | ((col_u64 & 1u) ^ off16_hi);
        const uint32_t u64_a = (((col_u64 >> 1) ^ a_row) << 1) | (col_u64 & 1u);
        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds_w.u64[off16][u64_w]);
        const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_norm.u64[a_row][u64_a]);
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
    }

    if (grupo == 0u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds_red[wave_s][reg][off16] = acc[reg];
        }
    }
    __syncthreads();  // Barreira #2 (última!): redução determinística `0+1+2+3`.

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const float tot =
            (lds_red[0][l][n_loc] + lds_red[1][l][n_loc]) +
            (lds_red[2][l][n_loc] + lds_red[3][l][n_loc]);
        const uint32_t slice_idx = r * 5u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * kHcLowRank + (n_blk * 16u + n_loc)] = tot;
    }
}

// 1c. Macro-Kernel 1 HC FUSED (`Gemma RMSNorm + w_down [320, 10240]` MFMA 16×16×16 BF16 Split-K=4 para `5 <= L <= 32`):
//     Grid = (20 blocos N=16, 4 ramos, 4 fatias Split-K de 640 = 5 tiles K128) = 320 CTAs (~1 onda MI300X!).
//     Block = 256 (`__launch_bounds__(256, 4)`), LDS = 12.800 B <= 16 KiB (`Occ=4`, `47/59` VGPRs <= 128 no ELF, 0 spill!).
//     Calcula `inv_rms[0..L-1]` inline sobre `x` (hot em L2), grava `normed_out` nos CTAs `n_blk == 0` sem leitura
//     extra, dispara `x`/`w_norm` (L2) + `asm volatile("" ::: "memory")` ANTES de `carregar_u4_nt` em `w_down` (HBM3),
//     e acumula `parcial_down[(r*4+sk), l, n]` (`[16, L, 320]` FP32, 0 `atomicAdd`).
// @llmdoc Salto v17 (Wave 10) sobre v16-BoB HC K1 `5<=L<=32` (`splitk4` Occ=4, `K_TILE=128` preservado):
//         mantém exatamente `K_TILE=128`, a partição K por wave, a ordem canônica de `inv_rms`, `47/59` VGPRs
//         (`<= 128`, `Occ=4`) e `<= 12.800 B` LDS; aplica `swizzle_xcd8_linear(wg_id, total_wg)` (bijeção em 320 CTAs),
//         `wave_s` SGPR (`readfirstlane`), e cargas L2 de `x`/`w_norm` + `asm volatile("" ::: "memory")` antes de
//         `carregar_u4_nt` em `w_down`. Medido em silício MI300X (`task-20292`): `hc_norm_down<1u>` `-6,8%` (`11,9->11,1 us`),
//         efeito cascata L2/MALL em `moe_gate_up` `-5,9%` (`-0,573 ms/p`) e `moe_down` `-6,5%` (`-0,301 ms/p`), levando
//         `B=8 span_med` de `18,461 -> 17,721 ms (-4,01%)` e `B=4` para `840,6 tok/s` (0 spill, 0 `ds_bpermute`).
template <uint32_t M_TILES>
__global__ __launch_bounds__(256, 4) void kernel_fn_hc_norm_down_mfma_splitk4_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES deve ser 1 ou 2");

    if (blockIdx.x >= 20u || blockIdx.y >= 4u || blockIdx.z >= 4u) return;
    const uint32_t total_wg = gridDim.z * gridDim.y * gridDim.x;
    const uint32_t wg_id = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_wg);
    const uint32_t rsk = swz_id / 20u;
    const uint32_t n_blk = swz_id - rsk * 20u;  // 0..19 -> 20 × 16 = 320 linhas de w_down [320, 10240]
    const uint32_t sk = rsk >> 2;               // 0..3 -> fatia K de 640 elementos
    const uint32_t r = rsk & 3u;                // 0..3
    if (n_blk >= 20u || r >= 4u || sk >= 4u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t U64_STRIDE = 33u;

    __shared__ float lds_inv_rms[L_MAX];
    __shared__ union {
        struct {
            uint64_t norm[L_MAX][U64_STRIDE];
            uint64_t w[16][U64_STRIDE];
        } tiles;
        float red[4][L_MAX][16];
    } lds;

    // Fase A: `inv_rms[l]` paralelo por wave64 sobre o ramo `r` (`2560 = 320 uint4 = 5 × 64`, ordem canônica intacta!).
    for (uint32_t l = wave_s; l < L; l += 4u) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (uint64_t(l) * 4u + r) * kOculto);
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            const uint4 px = x_u4[it * 64u + lane];
            const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq = fmaf(v0, v0, sq);
                sq = fmaf(v1, v1, sq);
            }
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) {
            lds_inv_rms[l] = rsqrtf(sq * (1.0f / 2560.0f) + 1e-6f);
        }
    }
    __syncthreads();

    F32x4 acc[M_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t tok_sub = tid >> 4;
    const uint32_t col_u4 = tid & 15u;
    const uint32_t w_row = tid >> 4;
    const uint32_t w_c16 = tid & 15u;
    const uint32_t k_sk_base = sk * 640u;
    const uint16_t* w_norm_r = w_norm + uint64_t(r) * kOculto;
    const uint16_t* w_down_row =
        w_down + uint64_t(n_blk * 16u + w_row) * kHcLarg + uint64_t(r) * kOculto + k_sk_base;
    const uint32_t wave_u64_base = wave_s * 8u;

    // Hoist de `lds_inv_rms[l]` para VGPR fora do K-loop (elimina `5 * M_TILES` `ds_read_b32` + `lgkmcnt(0)`).
    float ir_reg[M_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        const uint32_t l = (mt << 4) + tok_sub;
        ir_reg[mt] = (l < L) ? lds_inv_rms[l] : 0.0f;
    }

    // Fase B (v17): em cada tile K=128, dispara loads L2 de `w_norm` + `x[0..M_TILES-1]` + barreira de agendamento
    // `asm volatile("" ::: "memory")` ANTES do `carregar_u4_nt` de `w_down` (HBM3 NT sem poluir L2 e sem bloquear L2!).
    #pragma unroll 1
    for (uint32_t kt = 0u; kt < 5u; ++kt) {
        const uint32_t k_off = kt * K_TILE;
        const uint32_t k_glob = k_sk_base + k_off;

        const uint4 pw = reinterpret_cast<const uint4*>(w_norm_r + k_glob)[col_u4];
        uint4 px_arr[M_TILES];
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t l = (mt << 4) + tok_sub;
            if (l < L) {
                const uint64_t off_xl = (uint64_t(l) * 4u + r) * kOculto + k_glob;
                px_arr[mt] = reinterpret_cast<const uint4*>(x + off_xl)[col_u4];
            } else {
                px_arr[mt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("" ::: "memory");
        const uint4 reg_w = carregar_u4_nt(reinterpret_cast<const uint4*>(w_down_row + k_off) + w_c16);

        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
        float wn[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wn[2 * j + 0] = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            wn[2 * j + 1] = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
        }

        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t l = (mt << 4) + tok_sub;
            if (l < L) {
                const uint4 px = px_arr[mt];
                const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
                const float ir = ir_reg[mt];
                uint32_t ao[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = bf16_para_f32(uint16_t(ax[j]));
                    const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                    ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * wn[2 * j + 0])) |
                            (uint32_t(f32_para_bf16_rne(x1 * ir * wn[2 * j + 1])) << 16);
                }
                if (n_blk == 0u) {
                    const uint64_t off_xl = (uint64_t(l) * 4u + r) * kOculto + k_glob;
                    reinterpret_cast<uint4*>(normed_out + off_xl)[col_u4] =
                        make_uint4(ao[0], ao[1], ao[2], ao[3]);
                }
                lds.tiles.norm[l][col_u4 * 2u + 0u] = uint64_t(ao[0]) | (uint64_t(ao[1]) << 32);
                lds.tiles.norm[l][col_u4 * 2u + 1u] = uint64_t(ao[2]) | (uint64_t(ao[3]) << 32);
            } else {
                lds.tiles.norm[l][col_u4 * 2u + 0u] = 0ULL;
                lds.tiles.norm[l][col_u4 * 2u + 1u] = 0ULL;
            }
        }

        lds.tiles.w[w_row][w_c16 * 2u + 0u] = uint64_t(reg_w.x) | (uint64_t(reg_w.y) << 32);
        lds.tiles.w[w_row][w_c16 * 2u + 1u] = uint64_t(reg_w.z) | (uint64_t(reg_w.w) << 32);
        __syncthreads();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[off16][col_u64]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.norm[(mt << 4) + off16][col_u64]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    // `lds.red` tem dimensão fixa `[4][L_MAX][16]` e somente `idx < L * 16` é lido após a barreira: 0 `saveexec`!
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            lds.red[wave_s][l][off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    const uint32_t slice_idx = r * 4u + sk;
    for (uint32_t idx = tid; idx < L * 16u; idx += 256u) {
        const uint32_t l = idx >> 4;
        const uint32_t n_loc = idx & 15u;
        const float tot =
            lds.red[0][l][n_loc] + lds.red[1][l][n_loc] + lds.red[2][l][n_loc] + lds.red[3][l][n_loc];
        parcial_down[(uint64_t(slice_idx) * L + l) * kHcLowRank + (n_blk * 16u + n_loc)] = tot;
    }
}

// 1d. Kernel 2 HC `L = 1` (`w_up [10240, 320] + sigmoid + hc_mix` + `w_inject [4, 10240]` no mesmo launch):
//     Grid = 644 (com `w_inject`) ou 640 (sem `w_inject`), Block = 256 (`__launch_bounds__(256, 4)`, Occ=4, 0 spill).
//     CTAs 0..639: 1 wave64 por coluna `d = bid*4 + wave` (lanes 0..39 lêem 40 uint4 = 320 BF16, zero LDS!).
//     CTAs 640..643: 1 CTA por ramo `b = 0..3` (5 iterações × 256 uint4 = 10240 BF16).
//     Nota associativa (A5): `L = 1` acumula `fmaf(nv, g, mix_acc)` e `down` em 5 waves, ordem distinta do caminho
//     MFMA `L >= 2` (16 parciais Split-K + soma `((m0+m1)+m2)+m3`); sem garantia de igualdade bit-a-bit entre `L=1` e `L>=2`.
__global__ __launch_bounds__(256, 4) void kernel_fn_hc_up_mix_inject_l1_bf16(
    const uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ down,
    const uint16_t* __restrict__ w_up,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ mixed_out,
    uint16_t* __restrict__ raw_inject_out
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    if (bid < 640u) {
        const uint32_t d = bid * 4u + wave;
        const bool k_ok = (lane < 40u);
        const uint4 dl = k_ok
            ? reinterpret_cast<const uint4*>(down)[lane]
            : make_uint4(0u, 0u, 0u, 0u);

        float mix_acc = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint4 wu = k_ok
                ? reinterpret_cast<const uint4*>(w_up + uint64_t(r * kOculto + d) * kHcLowRank)[lane]
                : make_uint4(0u, 0u, 0u, 0u);
            float p = k_ok ? dot_u4_bf16_acc(dl, wu, 0.0f) : 0.0f;
            p = reduzir_soma_wave64(p);
            if (lane == 0u) {
                const float up_v = bf16_para_f32(f32_para_bf16_rne(p));
                const float g = 1.0f / (1.0f + expf(-up_v));
                const float nv = bf16_para_f32(normed[r * kOculto + d]);
                mix_acc = fmaf(nv, g, mix_acc);
            }
        }
        if (lane == 0u) {
            mixed_out[d] = f32_para_bf16_rne(mix_acc * 0.25f);
        }
        return;
    }

    const uint32_t b = bid - 640u;
    if (b >= 4u || w_inject == nullptr || raw_inject_out == nullptr) return;

    const uint4* wi_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(b) * kHcLarg);
    const uint4* nv_u4 = reinterpret_cast<const uint4*>(normed);
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 5u; ++it) {
        const uint32_t idx = it * 256u + tid;
        acc = dot_u4_bf16_acc(nv_u4[idx], wi_u4[idx], acc);
    }
    acc = reduzir_soma_wave64(acc);

    __shared__ float lds_inj[4];
    if (lane == 0u) lds_inj[wave] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float tot = lds_inj[0] + lds_inj[1] + lds_inj[2] + lds_inj[3];
        raw_inject_out[b] = f32_para_bf16_rne(tot);
    }
}

// 1e. Kernel 2 HC MFMA 16×16×16 BF16 v15 `N_BLK = 16` Split-K=2 (`160 + 4 * L <= 288` CTAs -> 0 tail wave nas 304 CUs!):
//     Block = 512 (8 waves = 4 ramos `r` × 2 Split-K `sk`, `wave_s` em SGPR via `readfirstlane`), `K_TILE = 32`
//     (5 tiles de 16×32 BF16 = 64 B/linha `uint4` 100% coalescidos):
//     - `swizzle_xcd8_linear` separado em `bid < 160` (0 false-sharing L2 em `mixed_out`/`normed` entre XCDs) e
//       `bid >= 160` (agrupa os 4 ramos `b=0..3` do mesmo token no mesmo XCD -> 4× reuso L2 de `normed[l]`, + NT `w_inject`);
//     - NT burst completo `reg_w[5]` de `w_up` disparado ANTES da redução `parcial_down` + `expf` + Barreira #1
//       (oculta 100% da latência HBM3 de `w_up` e elimina 100% dos loads globais / `vmcnt(0)` no K-loop!);
//     - Swizzle XOR sem padding: `down[L_CAP_DOWN][80]` (`col ^ (l & 15)`, bijeção exata em `0..79`) e
//       `w[W_BUFS][8][16][8]` (`col ^ (row >> 1)`): `<1u,5u>` `18,9 KiB` (`Occ=3`, `W_BUFS=2`), `<1u,4u>` `26,6 KiB`
//       (`Occ=2`, `W_BUFS=2`), `<2u,4u>` `28,7 KiB` (`Occ=2`, `W_BUFS=1`); `reg_w[0]` gravado antes da Barreira #1 e
//       escrita sem branch por `reg` em `lds.up`.
// @llmdoc Salto v15 (Wave 8B) HC K2: padrão Qwen4 v22 (NT burst `reg_w[5]`, swizzle XOR 0-conflito sem padding,
//         `wave_s` SGPR, `swizzle_xcd8_linear` em `up_mix` e `raw_inject`, 0 `vmcnt(0)` no K-loop, 100% lossless).
template <uint32_t M_TILES, uint32_t N_SK>
__global__ __launch_bounds__(512, 2) void kernel_fn_hc_up_mix_inject_mfma_bf16(
    const uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ down,
    const float* __restrict__ parcial_down,
    const uint16_t* __restrict__ w_up,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ mixed_out,
    uint16_t* __restrict__ raw_inject_out,
    uint32_t L
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES deve ser 1 ou 2");
    static_assert(N_SK == 4u || N_SK == 5u, "N_SK deve ser 4 ou 5");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t L_CAP_DOWN = (N_SK == 5u) ? 4u : L_MAX;
    constexpr uint32_t W_BUFS = (M_TILES == 1u) ? 2u : 1u;

    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t lane = tid & 63u;

    __shared__ union {
        struct {
            uint64_t down[L_CAP_DOWN][80];         // Swizzle XOR `u64_idx ^ (l & 15)` (bijeção exata em 0..79)
            union {
                uint4 u4[W_BUFS][8][16][4];
                uint64_t u64[W_BUFS][8][16][8];
            } w;                                   // `ds_write_b128` + swizzle XOR 0 conflito CDNA3!
        } up_mix;
        float up[2][4][L_CAP_DOWN][16];
        float inj[8];
    } lds;

    if (bid < 160u) {
        const uint32_t d_blk = swizzle_xcd8_linear(bid, 160u);
        const uint32_t d_base = d_blk * 16u;
        const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
        const uint32_t r = wave_s >> 1;      // 0..3 (SGPR!)
        const uint32_t sk = wave_s & 1u;     // 0..1 (SGPR!)
        const uint32_t w_r_loc = lane >> 2;  // 0..15 (16 linhas)
        const uint32_t w_c_u4 = lane & 3u;   // 0..3 (4 uint4 = 32 BF16 = 64 B/linha!)
        const uint32_t w_c_u4_sw = w_c_u4 ^ ((w_r_loc >> 1) & 3u);
        const bool trocar_w_u64 = (w_r_loc >= 8u);
        const uint16_t* wu_r_base =
            w_up + uint64_t(r * kOculto + d_base + w_r_loc) * kHcLowRank + uint64_t(sk) * 160u;

        // 1. Prepara `down[0..L-1, 0..319]` BF16 em LDS achatado com L2-before-NT (0 private_seg, 0 `v_mad_u64_u32`):
        //    - Primeiras iterações (`idx + 512 < tot_valid`): 100% L2 puro com ponteiro incremental `stride_f4`.
        //    - Última passada (ou única em `L <= 4`): lê `parcial_down`/`down` para `s0..s3` (4 VGPRs!), dispara
        //      UM ÚNICO burst incondicional `reg_w[0..4]` NT (100% em VGPRs, `0 private_seg`!), e calcula os 4
        //      `expf + fdiv` da última passada sobrepostos à latência HBM3 de `reg_w[0..4]`!
        const uint32_t tot_valid = L * 80u;
        const float4* pf_base = reinterpret_cast<const float4*>(parcial_down);
        const uint32_t stride_f4 = L * 80u;

        uint32_t idx_ult = tid;
        if constexpr (N_SK != 5u) {
            for (; idx_ult + 512u < tot_valid; idx_ult += 512u) {
                const uint32_t l = idx_ult / 80u;
                const uint32_t u64_idx = idx_ult - l * 80u;
                const uint32_t swz_c = u64_idx ^ (l & 15u);
                if (parcial_down != nullptr) {
                    const float4* pf = pf_base + idx_ult;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (uint32_t r_p = 0u; r_p < 4u; ++r_p) {
                        const float4 p0 = pf[0];
                        const float4 p1 = pf[stride_f4];
                        const float4 p2 = pf[2u * stride_f4];
                        const float4 p3 = pf[3u * stride_f4];
                        pf += 4u * stride_f4;
                        s0 += ((p0.x + p1.x) + p2.x) + p3.x;
                        s1 += ((p0.y + p1.y) + p2.y) + p3.y;
                        s2 += ((p0.z + p1.z) + p2.z) + p3.z;
                        s3 += ((p0.w + p1.w) + p2.w) + p3.w;
                    }
                    const float v0 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s0)) * 0.25f));
                    const float v1 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s1)) * 0.25f));
                    const float v2 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s2)) * 0.25f));
                    const float v3 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s3)) * 0.25f));
                    const uint16_t b0 = f32_para_bf16_rne(v0 * (1.0f / (1.0f + expf(-v0))));
                    const uint16_t b1 = f32_para_bf16_rne(v1 * (1.0f / (1.0f + expf(-v1))));
                    const uint16_t b2 = f32_para_bf16_rne(v2 * (1.0f / (1.0f + expf(-v2))));
                    const uint16_t b3 = f32_para_bf16_rne(v3 * (1.0f / (1.0f + expf(-v3))));
                    lds.up_mix.down[l][swz_c] = uint64_t(b0) | (uint64_t(b1) << 16) |
                                                (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
                } else {
                    lds.up_mix.down[l][swz_c] = *reinterpret_cast<const uint64_t*>(down + uint64_t(idx_ult) * 4u);
                }
            }
        }

        // Fase final de `parcial_down` (L2): soma em 4 VGPRs `u0..u3` ANTES do único burst incondicional `reg_w[0..4]`!
        const bool tem_ult = (idx_ult < tot_valid);
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        uint64_t down_ult = 0ULL;
        if (tem_ult) {
            if (parcial_down != nullptr) {
                const float4* pf = pf_base + idx_ult;
                #pragma unroll
                for (uint32_t r_p = 0u; r_p < 4u; ++r_p) {
                    const float4 p0 = pf[0];
                    const float4 p1 = pf[stride_f4];
                    const float4 p2 = pf[2u * stride_f4];
                    const float4 p3 = pf[3u * stride_f4];
                    if constexpr (N_SK == 5u) {
                        const float4 p4 = pf[4u * stride_f4];
                        pf += 5u * stride_f4;
                        u0 += ((p0.x + p1.x) + (p2.x + p3.x)) + p4.x;
                        u1 += ((p0.y + p1.y) + (p2.y + p3.y)) + p4.y;
                        u2 += ((p0.z + p1.z) + (p2.z + p3.z)) + p4.z;
                        u3 += ((p0.w + p1.w) + (p2.w + p3.w)) + p4.w;
                    } else {
                        pf += 4u * stride_f4;
                        u0 += ((p0.x + p1.x) + p2.x) + p3.x;
                        u1 += ((p0.y + p1.y) + p2.y) + p3.y;
                        u2 += ((p0.z + p1.z) + p2.z) + p3.z;
                        u3 += ((p0.w + p1.w) + p2.w) + p3.w;
                    }
                }
            } else {
                down_ult = *reinterpret_cast<const uint64_t*>(down + uint64_t(idx_ult) * 4u);
            }
        }
        asm volatile("" ::: "memory");

        // Burst único incondicional `reg_w[0..4]` NT (100% em VGPRs, 0 `private_seg`, sobreposto aos 4 `silu` finais!).
        uint4 reg_w[5];
        #pragma unroll
        for (uint32_t kt = 0u; kt < 5u; ++kt) {
            reg_w[kt] = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_r_base + kt * 32u) + w_c_u4);
        }

        if (tem_ult) {
            const uint32_t l = idx_ult / 80u;
            const uint32_t u64_idx = idx_ult - l * 80u;
            const uint32_t swz_c = u64_idx ^ (l & 15u);
            if (parcial_down != nullptr) {
                const float v0 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(u0)) * 0.25f));
                const float v1 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(u1)) * 0.25f));
                const float v2 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(u2)) * 0.25f));
                const float v3 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(u3)) * 0.25f));
                const uint16_t b0 = f32_para_bf16_rne(v0 * (1.0f / (1.0f + expf(-v0))));
                const uint16_t b1 = f32_para_bf16_rne(v1 * (1.0f / (1.0f + expf(-v1))));
                const uint16_t b2 = f32_para_bf16_rne(v2 * (1.0f / (1.0f + expf(-v2))));
                const uint16_t b3 = f32_para_bf16_rne(v3 * (1.0f / (1.0f + expf(-v3))));
                down_ult = uint64_t(b0) | (uint64_t(b1) << 16) |
                           (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
            }
            lds.up_mix.down[l][swz_c] = down_ult;
        }
        for (uint32_t idx = tot_valid + tid; idx < L_CAP_DOWN * 80u; idx += 512u) {
            const uint32_t l = idx / 80u;
            const uint32_t u64_idx = idx - l * 80u;
            lds.up_mix.down[l][u64_idx ^ (l & 15u)] = 0ULL;
        }

        // Grava `reg_w[0]` em `lds.up_mix.w` via `ds_write_b128` ANTES da Barreira #1 (passagem por valor -> 0 `private_seg`!).
        auto gravar_w_lds = [&](uint32_t buf, uint4 rw) {
            const uint4 wv = trocar_w_u64 ? make_uint4(rw.z, rw.w, rw.x, rw.y) : rw;
            lds.up_mix.w.u4[buf][wave_s][w_r_loc][w_c_u4_sw] = wv;
        };
        gravar_w_lds(0u, reg_w[0]);
        __syncthreads();

        // 2. 8 waves = 4 ramos `r` × 2 Split-K `sk`, 5 tiles `K_TILE = 32` com ZERO load global e ZERO `__syncthreads()`.
        const uint32_t grupo = lane >> 4;
        const uint32_t off16 = lane & 15u;
        const uint32_t off16_pair_swz = (off16 >> 1) & 3u;
        const uint32_t off16_hi = off16 >> 3;
        const uint32_t a_swz = (N_SK == 5u) ? (off16 & 3u) : off16;
        const uint32_t sk_u64_base = sk * 40u;

        F32x4 acc[M_TILES];
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }

        #pragma unroll
        for (uint32_t kt = 0u; kt < 5u; ++kt) {
            const uint32_t k_u64_base = sk_u64_base + kt * 8u;
            if constexpr (W_BUFS == 2u) {
                const uint32_t cur = kt & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (kt + 1u < 5u) {
                    gravar_w_lds(nxt, reg_w[kt + 1u]);
                }
                #pragma unroll
                for (uint32_t mk = 0u; mk < 2u; ++mk) {
                    const uint32_t w_col = (mk << 2) + grupo;
                    const uint32_t d_col = k_u64_base + w_col;
                    const uint32_t w_u64_sw = (((w_col >> 1) ^ off16_pair_swz) << 1) | ((w_col & 1u) ^ off16_hi);
                    const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.up_mix.w.u64[cur][wave_s][off16][w_u64_sw]);
                    #pragma unroll
                    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                        const uint32_t a_row = (N_SK == 5u) ? (off16 & 3u) : ((mt << 4) + off16);
                        const BF16x4 a_d = __builtin_bit_cast(BF16x4, lds.up_mix.down[a_row][d_col ^ a_swz]);
                        acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_d, b_w, acc[mt], 0, 0, 0);
                    }
                }
                if (kt + 1u < 5u) {
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();
                }
            } else {
                if (kt > 0u) {
                    gravar_w_lds(0u, reg_w[kt]);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();
                }
                #pragma unroll
                for (uint32_t mk = 0u; mk < 2u; ++mk) {
                    const uint32_t w_col = (mk << 2) + grupo;
                    const uint32_t d_col = k_u64_base + w_col;
                    const uint32_t w_u64_sw = (((w_col >> 1) ^ off16_pair_swz) << 1) | ((w_col & 1u) ^ off16_hi);
                    const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.up_mix.w.u64[0][wave_s][off16][w_u64_sw]);
                    #pragma unroll
                    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                        const uint32_t a_row = (mt << 4) + off16;
                        const BF16x4 a_d = __builtin_bit_cast(BF16x4, lds.up_mix.down[a_row][d_col ^ a_swz]);
                        acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_d, b_w, acc[mt], 0, 0, 0);
                    }
                }
                if (kt + 1u < 5u) {
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
        __syncthreads();

        // 3. Redução Split-K=2 + `sigmoid(bf16(up)) * normed` em 1 única passada paralela (até 512 threads = 32×16!).
        if constexpr (N_SK == 5u) {
            if (grupo == 0u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.up[sk][r][reg][off16] = acc[0][reg];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                    lds.up[sk][r][l][off16] = acc[mt][reg];
                }
            }
        }
        __syncthreads();

        if (tid < L * 16u) {
            const uint32_t l = tid >> 4;
            const uint32_t d_loc = tid & 15u;
            const uint32_t d_glob = d_base + d_loc;
            const uint16_t* n_tok = normed + uint64_t(l) * kHcLarg + d_glob;
            uint16_t n_bf[4];
            #pragma unroll
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                n_bf[rb] = n_tok[uint64_t(rb) * kOculto];
            }
            float soma = 0.0f;
            #pragma unroll
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                const float up_f = lds.up[0][rb][l][d_loc] + lds.up[1][rb][l][d_loc];
                const float up_v = bf16_para_f32(f32_para_bf16_rne(up_f));
                const float g = 1.0f / (1.0f + expf(-up_v));
                soma += bf16_para_f32(n_bf[rb]) * g;
            }
            mixed_out[uint64_t(l) * kOculto + d_glob] = f32_para_bf16_rne(soma * 0.25f);
        }
        return;
    }

    // CTAs `160 .. 160 + 4*L - 1`: projeção `raw_inject_out[l, b]` com 512 threads (`swizzle_xcd8_linear` -> 4× reuso L2
    // de `normed[l]` no mesmo XCD + leitura temporal L2 em `w_inject` (80 KiB lido até 32×!) + 3 cargas em paralelo!).
    const uint32_t n_inj = 4u * L;
    const uint32_t inj_raw = bid - 160u;
    if (inj_raw >= n_inj || w_inject == nullptr || raw_inject_out == nullptr) return;
    const uint32_t inj_idx = swizzle_xcd8_linear(inj_raw, n_inj);
    const uint32_t l = inj_idx >> 2;
    const uint32_t b = inj_idx & 3u;

    const uint4* wi_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(b) * kHcLarg);
    const uint4* nv_u4 = reinterpret_cast<const uint4*>(normed + uint64_t(l) * kHcLarg);
    const uint4 n0 = nv_u4[tid];
    const uint4 w0 = wi_u4[tid];
    const uint4 n1 = nv_u4[tid + 512u];
    const uint4 w1 = wi_u4[tid + 512u];
    uint4 n2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w2 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 256u) {
        n2 = nv_u4[tid + 1024u];
        w2 = wi_u4[tid + 1024u];
    }
    float acc = dot_u4_bf16_acc(n0, w0, 0.0f);
    acc = dot_u4_bf16_acc(n1, w1, acc);
    if (tid < 256u) {
        acc = dot_u4_bf16_acc(n2, w2, acc);
    }
    acc = reduzir_soma_wave64(acc);
    if (lane == 0u) lds.inj[wave] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float tot = ((lds.inj[0] + lds.inj[1]) + (lds.inj[2] + lds.inj[3])) +
                          ((lds.inj[4] + lds.inj[5]) + (lds.inj[6] + lds.inj[7]));
        raw_inject_out[uint64_t(l) * 4u + b] = f32_para_bf16_rne(tot);
    }
}

// 1e-w16. Kernel 2 HC MFMA 16×16×16 BF16 Onda 2 (`Block = 1024`, Split-K=4, 0 K-loop, 0 `wave_barrier`,
//         100% cachelines cheias de `128 B` em `w_up`, `swizzle_xcd8_linear`, `down` `<= 20 KiB` L2-tiny e
//         `raw_inject` 1 CTA/token lendo `normed` 1×!):
//         - `Grid = (w_inject != nullptr) ? (160u + L) : 160u` (`164..192 CTAs <= 304 CUs`, 1 única onda!).
//         - CTAs `0..159` (`up_mix`): 16 waves = 4 ramos `r` × 4 Split-K `sk` (`80 BF16 = 5 MFMAs/wave`, 0 K-loop!).
//           As 4 waves do mesmo ramo `r` (`256` threads) carregam cooperativamente todas as `16` linhas × `320` BF16
//           (`40 uint4 = 640 B = 5 cachelines de 128 B` exatas!) para `w[4][16][80]` (`40 KiB`, swizzle XOR `col ^ row`,
//           bijeção exata em `0..79` e 0 conflito de banco 1-way!).
//           * `L_CAP == 4u` (`B=1`): `down[4][80]` (`2,5 KiB`) + `w[4][16][80]` (`40 KiB`) + `up[4][4][4][16]` (`4 KiB`)
//             = `46,5 KiB <= 64 KiB` FORA da union -> apenas 2 `__syncthreads()` totais!
//           * `L_CAP == 16u/32u` (`B=2/4/8`): `down` (`10/20 KiB`) + `w` (`40 KiB`) = `50/60 KiB <= 64 KiB` em union com
//             `up` (`16/32 KiB`), 3 barreiras; quando `parcial_down == nullptr`, lê `down` `<= 20 KiB` L2-tiny com
//             `L2-before-NT` (`40×` menos L2 e 0 `expf()` no prólogo!).
//         - CTAs `160 .. 160 + L - 1` (`raw_inject`): 1 CTA por token `l` lendo `normed[l, :]` 1 única vez para os 4 ramos!
// @llmdoc Frente P2 Ciclo-2 HC K2 `2<=L<=32`: `Block=1024` (Split-K=4, 16 waves/CU), 0 K-loop, `128 B`
//         cachelines cheias em `w_up` (`carregar_u4_nt`), `swizzle_xcd8_linear(bid, 160u)`, redução inline de
//         `parcial_down` 1-pass sem loop e apenas 2 barreiras em `L_CAP=4u` (`46,5 KiB`) E `L_CAP=8u` (`53 KiB`,
//         eliminando 96 launches/passo de `hc_parcial_down_silu` em `B=1 T=8` DFlash2 e `B=2 T=4`!), preservando
//         caminho dedicado `down` `<= 20 KiB` em `9<=L<=32` (`50/60 KiB` LDS, `<= 128` VGPRs, 0 spill).
template <uint32_t L_CAP, bool USA_PARCIAL>
__global__ __launch_bounds__(1024, 1) void kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16(
    const uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ down,
    const float* __restrict__ parcial_down,
    const uint16_t* __restrict__ w_up,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ mixed_out,
    uint16_t* __restrict__ raw_inject_out,
    uint32_t L
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u || L_CAP == 32u, "L_CAP deve ser 4, 8, 16 ou 32");
    constexpr uint32_t M_TILES = (L_CAP == 32u) ? 2u : 1u;
    constexpr bool UP_INLINE = (L_CAP <= 8u);
    constexpr uint32_t DOWN_SWZ_MASK = (L_CAP == 4u) ? 3u : ((L_CAP == 8u) ? 7u : 15u);

    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;

    __shared__ union {
        struct {
            uint64_t down[L_CAP][80];            // 2,5 / 5 / 10 / 20 KiB (swizzle XOR `col ^ (l & DOWN_SWZ_MASK)`)
            uint64_t w[4][16][80];               // 40 KiB (4 ramos × 16 linhas × 80 u64, swizzle XOR `col ^ row`)
            float up_inline[UP_INLINE ? 4u : 1u][UP_INLINE ? 4u : 1u][UP_INLINE ? L_CAP : 1u][UP_INLINE ? 16u : 1u];
        } up_mix;                                // L_CAP=4: 46,5 KiB (2 bar!); L_CAP=8: 53 KiB (2 bar!); 16/32: 50/60 KiB <= 64 KiB!
        float up[4][4][L_CAP][16];               // L_CAP=16: 16 KiB; L_CAP=32: 32 KiB
        float inj[4][16];                        // 256 B (4 ramos × 16 waves)
    } lds;

    if (bid < 160u) {
        const uint32_t d_base = swizzle_xcd8_linear(bid, 160u) * 16u;
        const uint32_t r = wave_s >> 2;          // 0..3 -> ramo HC (SGPR!)
        const uint32_t sk = wave_s & 3u;         // 0..3 -> Split-K=4 (`80 BF16 = 5 MFMAs`, SGPR!)
        const uint32_t r_tid = (sk << 6) | lane; // 0..255 (4 waves do ramo `r` cooperam nos 640 uint4!)
        const uint32_t w_r0 = r_tid >> 5;        // 0..7
        const uint32_t w_r1 = w_r0 + 8u;         // 8..15
        const uint32_t w_c32 = r_tid & 31u;      // 0..31 -> 512 B = 4 cachelines de 128 B exatas!
        const uint32_t w_rt = r_tid >> 3;        // 0..15 (para `sk < 2u`)
        const uint32_t w_ct = 32u + (r_tid & 7u);// 32..39 -> 128 B = 1 cacheline de 128 B exata!

        const uint4* wu_r_u4 = reinterpret_cast<const uint4*>(
            w_up + uint64_t(r * kOculto + d_base) * kHcLowRank
        );
        const uint4* wu_ptr0 = wu_r_u4 + uint64_t(w_r0) * 40u + w_c32;
        const uint4* wu_ptr1 = wu_r_u4 + uint64_t(w_r1) * 40u + w_c32;
        const uint4* wu_ptr2 = wu_r_u4 + uint64_t(w_rt) * 40u + w_ct;

        uint4 rw0;
        uint4 rw1;
        uint4 rw2 = make_uint4(0u, 0u, 0u, 0u);
        auto disparar_w_nt = [&]() {
            rw0 = carregar_u4_nt(wu_ptr0);
            rw1 = carregar_u4_nt(wu_ptr1);
            if (sk < 2u) {
                rw2 = carregar_u4_nt(wu_ptr2);
            }
        };

        auto carregar_down_rapido = [&]() {
            // Caminho rápido (`down` BF16 `[L, 320]` <= `20 KiB` L2-tiny): 1..2 `uint4`/thread, 0 `expf()` no prólogo!
            const uint32_t tot_u4 = L * 40u;
            const uint4* down_u4 = reinterpret_cast<const uint4*>(down);
            uint4 rd0 = make_uint4(0u, 0u, 0u, 0u);
            if (tid < tot_u4) {
                rd0 = down_u4[tid];
            }
            uint4 rd1 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (L_CAP == 32u) {
                if (tid < 256u && (tid + 1024u) < tot_u4) {
                    rd1 = down_u4[tid + 1024u];
                }
            }
            asm volatile("" ::: "memory");
            disparar_w_nt();

            constexpr uint32_t kTotCapU4 = L_CAP * 40u;
            if (tid < kTotCapU4) {
                const uint32_t dl0 = tid / 40u;
                const uint32_t dc0 = tid - dl0 * 40u;
                const uint32_t swz0 = dl0 & DOWN_SWZ_MASK;
                lds.up_mix.down[dl0][(dc0 * 2u + 0u) ^ swz0] = uint64_t(rd0.x) | (uint64_t(rd0.y) << 32);
                lds.up_mix.down[dl0][(dc0 * 2u + 1u) ^ swz0] = uint64_t(rd0.z) | (uint64_t(rd0.w) << 32);
            }
            if constexpr (L_CAP == 32u) {
                if (tid < 256u) {
                    const uint32_t idx1 = tid + 1024u;
                    const uint32_t dl1 = idx1 / 40u;
                    const uint32_t dc1 = idx1 - dl1 * 40u;
                    const uint32_t swz1 = dl1 & 15u;
                    lds.up_mix.down[dl1][(dc1 * 2u + 0u) ^ swz1] = uint64_t(rd1.x) | (uint64_t(rd1.y) << 32);
                    lds.up_mix.down[dl1][(dc1 * 2u + 1u) ^ swz1] = uint64_t(rd1.z) | (uint64_t(rd1.w) << 32);
                }
            }
        };

        if constexpr (!USA_PARCIAL) {
            (void)parcial_down;
            carregar_down_rapido();
        } else if (parcial_down == nullptr) {
            carregar_down_rapido();
        } else {
            // Redução inline 1-pass sem loop (`tot_f4 = L * 80 <= 640 <= 1024`) para `L_CAP == 4u` (`2<=L<=4`)
            // e `L_CAP == 8u` (`5<=L<=8`, elimina 96 launches/passo em `B=1 T=8` e `B=2 T=4` mantendo `9<=L<=32` dedicado!).
            static_assert(!USA_PARCIAL || L_CAP == 4u || L_CAP == 8u, "USA_PARCIAL=true suportado apenas em L_CAP <= 8u");
            const uint32_t tot_f4 = L * 80u;
            const float4* pf_base = reinterpret_cast<const float4*>(parcial_down);

            auto gravar_silu_f4 = [&](uint32_t idx, float s0, float s1, float s2, float s3) {
                const uint32_t l = idx / 80u;
                const uint32_t u64_idx = idx - l * 80u;
                const uint32_t swz_l = l & DOWN_SWZ_MASK;
                const float v0 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s0)) * 0.25f));
                const float v1 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s1)) * 0.25f));
                const float v2 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s2)) * 0.25f));
                const float v3 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s3)) * 0.25f));
                const uint16_t b0 = f32_para_bf16_rne(v0 * (1.0f / (1.0f + expf(-v0))));
                const uint16_t b1 = f32_para_bf16_rne(v1 * (1.0f / (1.0f + expf(-v1))));
                const uint16_t b2 = f32_para_bf16_rne(v2 * (1.0f / (1.0f + expf(-v2))));
                const uint16_t b3 = f32_para_bf16_rne(v3 * (1.0f / (1.0f + expf(-v3))));
                lds.up_mix.down[l][u64_idx ^ swz_l] =
                    uint64_t(b0) | (uint64_t(b1) << 16) | (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
            };

            const bool tem0 = (tid < tot_f4);
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if (tem0) {
                const float4* pf = pf_base + tid;
                #pragma unroll
                for (uint32_t r_p = 0u; r_p < 4u; ++r_p) {
                    const float4 p0 = pf[0];
                    const float4 p1 = pf[tot_f4];
                    const float4 p2 = pf[2u * tot_f4];
                    const float4 p3 = pf[3u * tot_f4];
                    const float4 p4 = pf[4u * tot_f4];
                    pf += 5u * tot_f4;
                    u0 += ((p0.x + p1.x) + (p2.x + p3.x)) + p4.x;
                    u1 += ((p0.y + p1.y) + (p2.y + p3.y)) + p4.y;
                    u2 += ((p0.z + p1.z) + (p2.z + p3.z)) + p4.z;
                    u3 += ((p0.w + p1.w) + (p2.w + p3.w)) + p4.w;
                }
            }
            asm volatile("" ::: "memory");
            disparar_w_nt();

            if (tem0) {
                gravar_silu_f4(tid, u0, u1, u2, u3);
            }
            for (uint32_t idx = tot_f4 + tid; idx < L_CAP * 80u; idx += 1024u) {
                const uint32_t l = idx / 80u;
                const uint32_t u64_idx = idx - l * 80u;
                lds.up_mix.down[l][u64_idx ^ (l & DOWN_SWZ_MASK)] = 0ULL;
            }
        }

        // Grava todo `w_up` (`16 linhas × 80 uint64_t` por ramo `r`) com swizzle XOR `col ^ row` (0 conflito LDS!).
        const uint32_t wc0 = w_c32 * 2u;
        lds.up_mix.w[r][w_r0][(wc0 + 0u) ^ w_r0] = uint64_t(rw0.x) | (uint64_t(rw0.y) << 32);
        lds.up_mix.w[r][w_r0][(wc0 + 1u) ^ w_r0] = uint64_t(rw0.z) | (uint64_t(rw0.w) << 32);
        lds.up_mix.w[r][w_r1][(wc0 + 0u) ^ w_r1] = uint64_t(rw1.x) | (uint64_t(rw1.y) << 32);
        lds.up_mix.w[r][w_r1][(wc0 + 1u) ^ w_r1] = uint64_t(rw1.z) | (uint64_t(rw1.w) << 32);
        if (sk < 2u) {
            const uint32_t wct0 = w_ct * 2u;
            lds.up_mix.w[r][w_rt][(wct0 + 0u) ^ w_rt] = uint64_t(rw2.x) | (uint64_t(rw2.y) << 32);
            lds.up_mix.w[r][w_rt][(wct0 + 1u) ^ w_rt] = uint64_t(rw2.z) | (uint64_t(rw2.w) << 32);
        }
        __syncthreads();  // Barreira #1: `down` e `w` completos em LDS!

        const uint32_t grupo = lane >> 4;
        const uint32_t off16 = lane & 15u;
        const uint32_t sk_u64_base = sk * 20u;
        const uint32_t a_row_base = (L_CAP == 4u) ? (off16 & 3u) : ((L_CAP == 8u) ? (off16 & 7u) : off16);

        F32x4 acc[M_TILES];
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }

        // 5 MFMAs × `M_TILES` back-to-back (ZERO K-loop, ZERO `lgkmcnt(0)`, ZERO `wave_barrier`, 0 conflito LDS!).
        #pragma unroll
        for (uint32_t mk = 0u; mk < 5u; ++mk) {
            const uint32_t d_col = sk_u64_base + (mk << 2) + grupo;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.up_mix.w[r][off16][d_col ^ off16]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                const uint32_t a_row = UP_INLINE ? a_row_base : ((mt << 4) + off16);
                const BF16x4 a_d = __builtin_bit_cast(BF16x4, lds.up_mix.down[a_row][d_col ^ a_row_base]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_d, b_w, acc[mt], 0, 0, 0);
            }
        }

        if constexpr (L_CAP == 4u) {
            // `up_inline` está FORA da union com `down`/`w`: ZERO barreira intermediária!
            if (grupo == 0u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.up_mix.up_inline[sk][r][reg][off16] = acc[0][reg];
                }
            }
            __syncthreads();  // Barreira #2 (última em L<=4!)
        } else if constexpr (L_CAP == 8u) {
            // `up_inline` (`8 KiB`) também cabe FORA da union (`53 KiB <= 64 KiB`): ZERO barreira intermediária em L=5..8!
            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.up_mix.up_inline[sk][r][(grupo << 2) + reg][off16] = acc[0][reg];
                }
            }
            __syncthreads();  // Barreira #2 (última em L=5..8!)
        } else {
            __syncthreads();  // Barreira #2: encerra leitura de `lds.up_mix` antes do reuso da union como `lds.up`.
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                    lds.up[sk][r][l][off16] = acc[mt][reg];
                }
            }
            __syncthreads();  // Barreira #3 (última!)
        }

        if (tid < L * 16u) {
            const uint32_t l = tid >> 4;
            const uint32_t d_loc = tid & 15u;
            const uint32_t d_glob = d_base + d_loc;
            const uint16_t* n_tok = normed + uint64_t(l) * kHcLarg + d_glob;
            uint16_t n_bf[4];
            #pragma unroll
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                n_bf[rb] = n_tok[uint64_t(rb) * kOculto];
            }
            float soma = 0.0f;
            #pragma unroll
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                float up_f;
                if constexpr (UP_INLINE) {
                    up_f = (lds.up_mix.up_inline[0][rb][l][d_loc] + lds.up_mix.up_inline[1][rb][l][d_loc]) +
                           (lds.up_mix.up_inline[2][rb][l][d_loc] + lds.up_mix.up_inline[3][rb][l][d_loc]);
                } else {
                    up_f = (lds.up[0][rb][l][d_loc] + lds.up[1][rb][l][d_loc]) +
                           (lds.up[2][rb][l][d_loc] + lds.up[3][rb][l][d_loc]);
                }
                const float up_v = bf16_para_f32(f32_para_bf16_rne(up_f));
                const float g = 1.0f / (1.0f + expf(-up_v));
                soma += bf16_para_f32(n_bf[rb]) * g;
            }
            mixed_out[uint64_t(l) * kOculto + d_glob] = f32_para_bf16_rne(soma * 0.25f);
        }
        return;
    }

    // CTAs `160 .. 160 + L - 1`: projeção `raw_inject_out[l, 0..3]` lendo `normed[l, :]` 1 única vez (`1280 uint4`)!
    const uint32_t l = bid - 160u;
    if (l >= L || w_inject == nullptr || raw_inject_out == nullptr) return;

    const uint4* nv_u4 = reinterpret_cast<const uint4*>(normed + uint64_t(l) * kHcLarg);
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(0u) * kHcLarg);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(1u) * kHcLarg);
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(2u) * kHcLarg);
    const uint4* w3_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(3u) * kHcLarg);

    const uint4 nv0 = nv_u4[tid];
    const uint4 wi0_0 = w0_u4[tid];
    const uint4 wi1_0 = w1_u4[tid];
    const uint4 wi2_0 = w2_u4[tid];
    const uint4 wi3_0 = w3_u4[tid];
    uint4 nv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wi0_1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wi1_1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wi2_1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wi3_1 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 256u) {
        const uint32_t idx1 = tid + 1024u;
        nv1 = nv_u4[idx1];
        wi0_1 = w0_u4[idx1];
        wi1_1 = w1_u4[idx1];
        wi2_1 = w2_u4[idx1];
        wi3_1 = w3_u4[idx1];
    }

    float a0 = dot_u4_bf16_acc(nv0, wi0_0, 0.0f);
    float a1 = dot_u4_bf16_acc(nv0, wi1_0, 0.0f);
    float a2 = dot_u4_bf16_acc(nv0, wi2_0, 0.0f);
    float a3 = dot_u4_bf16_acc(nv0, wi3_0, 0.0f);
    if (tid < 256u) {
        a0 = dot_u4_bf16_acc(nv1, wi0_1, a0);
        a1 = dot_u4_bf16_acc(nv1, wi1_1, a1);
        a2 = dot_u4_bf16_acc(nv1, wi2_1, a2);
        a3 = dot_u4_bf16_acc(nv1, wi3_1, a3);
    }
    a0 = reduzir_soma_wave64(a0);
    a1 = reduzir_soma_wave64(a1);
    a2 = reduzir_soma_wave64(a2);
    a3 = reduzir_soma_wave64(a3);
    if (lane == 0u) {
        lds.inj[0][wave_s] = a0;
        lds.inj[1][wave_s] = a1;
        lds.inj[2][wave_s] = a2;
        lds.inj[3][wave_s] = a3;
    }
    __syncthreads();

    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds.inj[tid][w + 0u] + lds.inj[tid][w + 1u]) +
                   (lds.inj[tid][w + 2u] + lds.inj[tid][w + 3u]);
        }
        raw_inject_out[uint64_t(l) * 4u + tid] = f32_para_bf16_rne(tot);
    }
}

// 1f. Gemma RMSNorm genérico BF16 para D múltiplo de 512 (prólogo draft MTP: D=2560 e D=10240).
__global__ __launch_bounds__(256, 4) void kernel_fn_gemma_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t L,
    uint32_t D
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    const uint32_t pares = D >> 1;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x + uint64_t(tok) * D);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + uint64_t(tok) * D);

    float soma_sq = 0.0f;
    for (uint32_t idx = tid; idx < pares; idx += 256u) {
        const uint32_t px = x_u32[idx];
        const float v0 = bf16_para_f32(uint16_t(px));
        const float v1 = bf16_para_f32(uint16_t(px >> 16));
        soma_sq = fmaf(v0, v0, soma_sq);
        soma_sq = fmaf(v1, v1, soma_sq);
    }
    soma_sq = reduzir_soma_wave64(soma_sq);
    __shared__ float lds_s[4];
    if (lane == 0u) lds_s[wave] = soma_sq;
    __syncthreads();
    const float inv_rms = rsqrtf((lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]) * (1.0f / float(D)) + 1e-6f);

    for (uint32_t idx = tid; idx < pares; idx += 256u) {
        const uint32_t px = x_u32[idx];
        const uint32_t pw = w_u32[idx];
        const float v0 = bf16_para_f32(uint16_t(px));
        const float v1 = bf16_para_f32(uint16_t(px >> 16));
        const float w0 = 1.0f + bf16_para_f32(uint16_t(pw));
        const float w1 = 1.0f + bf16_para_f32(uint16_t(pw >> 16));
        o_u32[idx] = uint32_t(f32_para_bf16_rne(v0 * inv_rms * w0)) |
                     (uint32_t(f32_para_bf16_rne(v1 * inv_rms * w1)) << 16);
    }
}

// 1g. Soma broadcast do prólogo draft MTP: `x_d[t, r, d] = bf16(h_fc[t, r, d] + e_fc[t, d])` (`H=2560, HC=10240`).
__global__ __launch_bounds__(256, 4) void kernel_fn_draft_somar_h_e_bf16(
    const uint16_t* __restrict__ h_fc,
    const uint16_t* __restrict__ e_fc,
    uint16_t* __restrict__ x_d_out,
    uint32_t L
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t PARES = 1280u;  // 2560 / 2 = 5 × 256

    const uint32_t* h_u32 = reinterpret_cast<const uint32_t*>(h_fc + uint64_t(tok) * kHcLarg);
    const uint32_t* e_u32 = reinterpret_cast<const uint32_t*>(e_fc + uint64_t(tok) * kOculto);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(x_d_out + uint64_t(tok) * kHcLarg);

    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        const uint32_t c = tid + i * 256u;
        const uint32_t pe = e_u32[c];
        const float e0 = bf16_para_f32(uint16_t(pe));
        const float e1 = bf16_para_f32(uint16_t(pe >> 16));
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t off = r * PARES + c;
            const uint32_t ph = h_u32[off];
            const float v0 = bf16_para_f32(uint16_t(ph)) + e0;
            const float v1 = bf16_para_f32(uint16_t(ph >> 16)) + e1;
            o_u32[off] = uint32_t(f32_para_bf16_rne(v0)) | (uint32_t(f32_para_bf16_rne(v1)) << 16);
        }
    }
}

// 1h. Prólogo draft MTP3 fundido (`T6-Flash`): `embed_gather + gemma_rmsnorm(D=2560) || gemma_rmsnorm(D=10240)`
//     em 1 único lançamento (`Grid = 2 * L`, `Block = 256`, `Occ = 4`, `16 B` LDS, `0 ds_bpermute`, 0-ULP bit-idêntico!):
//     - CTAs `0 .. L - 1`: busca `w_embed[ids_in[tok]]` em registradores (`5 × uint32_t/thread`, 0 escrita/leitura de
//       `draft_emb` na HBM3/L2!) e aplica `pre_fc_norm_embedding` com exatamente a mesma ordem FP32 de `gemma_rmsnorm`;
//     - CTAs `L .. 2*L - 1`: aplica `pre_fc_norm_hidden` sobre `x_in [L, 10240]` na mesma onda paralela!
// @llmdoc Onda 2 B=1 (`T6-Flash`) prólogo MTP3 fundido: substitui 3 lançamentos (`embed_gather` + 2× `gemma_rmsnorm`)
//         por 1 lançamento (`-8` lançamentos/passo no MTP3), 0-ULP bit-idêntico, proteção A4 OOB (`0x7FC0`) preservada.
__global__ __launch_bounds__(256, 4) void kernel_fn_draft_prologo_embed_norms_bf16(
    const int32_t* __restrict__ ids_in,
    const uint16_t* __restrict__ w_embed,
    const uint16_t* __restrict__ w_norm_e,
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_norm_h,
    uint16_t* __restrict__ e_n_out,
    uint16_t* __restrict__ h_n_out,
    uint32_t L
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= 2u * L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    __shared__ float lds_s[4];

    if (bid < L) {
        const uint32_t tok = bid;
        const int32_t tid_raw = ids_in[tok];
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(e_n_out + uint64_t(tok) * kOculto);
        constexpr uint32_t kParesE = kOculto >> 1;  // 1280 = 5 × 256

        // Proteção defensiva complementar A4 dentro de HIP Graph: emite BF16 NaN (`0x7FC0`) se ID OOB.
        if (tid_raw < 0 || uint32_t(tid_raw) >= kVocabQwen38) {
            #pragma unroll
            for (uint32_t it = 0u; it < 5u; ++it) {
                o_u32[tid + it * 256u] = 0x7fc07fc0u;
            }
            return;
        }

        const uint64_t id = uint64_t(uint32_t(tid_raw));
        const uint32_t* emb_u32 = reinterpret_cast<const uint32_t*>(w_embed + id * kOculto);
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_norm_e);

        uint32_t px_reg[5];
        float soma_sq = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t px = emb_u32[idx];
            px_reg[it] = px;
            const float v0 = bf16_para_f32(uint16_t(px));
            const float v1 = bf16_para_f32(uint16_t(px >> 16));
            soma_sq = fmaf(v0, v0, soma_sq);
            soma_sq = fmaf(v1, v1, soma_sq);
        }
        soma_sq = reduzir_soma_wave64(soma_sq);
        if (lane == 0u) lds_s[wave] = soma_sq;
        __syncthreads();
        const float inv_rms = rsqrtf((lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]) * (1.0f / float(kOculto)) + 1e-6f);

        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t px = px_reg[it];
            const uint32_t pw = w_u32[idx];
            const float v0 = bf16_para_f32(uint16_t(px));
            const float v1 = bf16_para_f32(uint16_t(px >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(pw));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(pw >> 16));
            o_u32[idx] = uint32_t(f32_para_bf16_rne(v0 * inv_rms * w0)) |
                         (uint32_t(f32_para_bf16_rne(v1 * inv_rms * w1)) << 16);
        }
        (void)kParesE;
        return;
    }

    const uint32_t tok = bid - L;
    constexpr uint32_t kParesH = kHcLarg >> 1;  // 5120 = 20 × 256
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_in + uint64_t(tok) * kHcLarg);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_norm_h);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(h_n_out + uint64_t(tok) * kHcLarg);

    float soma_sq = 0.0f;
    for (uint32_t idx = tid; idx < kParesH; idx += 256u) {
        const uint32_t px = x_u32[idx];
        const float v0 = bf16_para_f32(uint16_t(px));
        const float v1 = bf16_para_f32(uint16_t(px >> 16));
        soma_sq = fmaf(v0, v0, soma_sq);
        soma_sq = fmaf(v1, v1, soma_sq);
    }
    soma_sq = reduzir_soma_wave64(soma_sq);
    if (lane == 0u) lds_s[wave] = soma_sq;
    __syncthreads();
    const float inv_rms = rsqrtf((lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]) * (1.0f / float(kHcLarg)) + 1e-6f);

    for (uint32_t idx = tid; idx < kParesH; idx += 256u) {
        const uint32_t px = x_u32[idx];
        const uint32_t pw = w_u32[idx];
        const float v0 = bf16_para_f32(uint16_t(px));
        const float v1 = bf16_para_f32(uint16_t(px >> 16));
        const float w0 = 1.0f + bf16_para_f32(uint16_t(pw));
        const float w1 = 1.0f + bf16_para_f32(uint16_t(pw >> 16));
        o_u32[idx] = uint32_t(f32_para_bf16_rne(v0 * inv_rms * w0)) |
                     (uint32_t(f32_para_bf16_rne(v1 * inv_rms * w1)) << 16);
    }
}

// =================================================================================================
// 2. CAMADA 1 PLE ENGRAM BATCHED (`H=2560, HC=10240, PLE_COLS=160, ple_conv_stride=16`)
// =================================================================================================

// 2a. Hash n-gram + gather zero-copy da tabela Engram (RAM pinned / `ptr_ple_device`, 160 B/cabeça) + LUT BF16.
//     Grid = (B * T * 16 + 3) / 4, Block = 256 (1 wave64 por `(tok_glob, head 0..15)`, 40 lanes = 160 B/head).
__global__ __launch_bounds__(256, 4) void kernel_fn_ple_hash_gather_batched_bf16(
    const int64_t* __restrict__ ids_ple_ext,
    const uint8_t* __restrict__ tabela_ple_dev,
    const uint16_t* __restrict__ lut_bf16,
    const int64_t* __restrict__ mult_i64,
    const int64_t* __restrict__ sizes_i64,
    const int64_t* __restrict__ offs_i64,
    uint16_t* __restrict__ emb_out_bf16,
    uint32_t B,
    uint32_t T
) {
    const uint32_t L = B * T;
    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint64_t wid = uint64_t(blockIdx.x) * 4u + (threadIdx.x >> 6);
    if (wid >= total_wh) return;
    const uint32_t lane = threadIdx.x & 63u;
    if (lane >= 40u) return;

    const uint32_t tok_glob = uint32_t(wid >> 4);
    const uint32_t h = uint32_t(wid & 15u);
    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;

    constexpr int64_t kEosPle = 248044LL;
    const int64_t* ids_req = ids_ple_ext + uint64_t(req) * (T + 2u);
    const int64_t t0 = ids_req[j + 2u];
    const int64_t t1 = ids_req[j + 1u];
    const uint64_t m0 = uint64_t(mult_i64[0]);
    const uint64_t m1 = uint64_t(mult_i64[1]);
    const bool live1 = (t1 != kEosPle);
    uint64_t mixed = (uint64_t(t0) * m0) ^ (uint64_t(live1 ? t1 : kEosPle) * m1);
    if (h >= 8u) {
        const int64_t t2 = ids_req[j + 0u];
        const bool live2 = live1 && (t2 != kEosPle);
        const uint64_t m2 = uint64_t(mult_i64[2]);
        mixed ^= uint64_t(live2 ? t2 : kEosPle) * m2;
    }
    const int64_t signed_v = static_cast<int64_t>(mixed);
    const int64_t sz = sizes_i64[h];
    const int64_t off = offs_i64[h];
    // Proteção defensiva complementar dentro de HIP Graph (preserva ABI v5): evita divisão por zero e offset
    // negativo na tabela Engram zero-copy, emitindo BF16 NaN (`0x7FC0`) para sinalizar erro visível sem page fault.
    if (sz <= 0 || off < 0) {
        reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = 0x7fc07fc07fc07fc0ULL;
        return;
    }
    int64_t rem = signed_v % sz;
    if (rem < 0) rem += sz;
    const uint64_t row_idx = uint64_t(rem) + uint64_t(off);

    const uint32_t pack4 = carregar_u32_nt(
        reinterpret_cast<const uint32_t*>(tabela_ple_dev + row_idx * kPleCols) + lane
    );
    const uint64_t out4 =
        uint64_t(lut_bf16[pack4 & 255u]) |
        (uint64_t(lut_bf16[(pack4 >> 8) & 255u]) << 16) |
        (uint64_t(lut_bf16[(pack4 >> 16) & 255u]) << 32) |
        (uint64_t(lut_bf16[(pack4 >> 24) & 255u]) << 48);
    reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = out4;
}

// 2a-bis. Hash n-gram + gather híbrido `0-ULP` (prefixo `[0, linhas_hbm3)` residente em HBM3 a 5,3 TB/s +
//         cauda `[linhas_hbm3, total_linhas)` em RAM zero-copy `hipHostRegisterMapped`), com cargas `carregar_u32_nt`
//         para blindar o MALL de 256 MiB e fail-loud D-R32-1 (`0x7FC0`) em limites inválidos.
// @llmdoc Elimina 60%-100% dos gathers PCIe da PLE no Flash-Next aproveitando a HBM3 livre sem custo de ALU.
__global__ __launch_bounds__(256, 4) void kernel_fn_ple_hash_gather_hibrido_batched_bf16(
    const int64_t* __restrict__ ids_ple_ext,
    const uint8_t* __restrict__ tabela_ple_hbm3_dev,
    const uint8_t* __restrict__ tabela_ple_host_cauda_dev,
    const uint16_t* __restrict__ lut_bf16,
    const int64_t* __restrict__ mult_i64,
    const int64_t* __restrict__ sizes_i64,
    const int64_t* __restrict__ offs_i64,
    uint16_t* __restrict__ emb_out_bf16,
    uint64_t total_linhas,
    uint64_t linhas_hbm3,
    uint32_t B,
    uint32_t T
) {
    const uint32_t L = B * T;
    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint64_t wid = uint64_t(blockIdx.x) * 4u + (threadIdx.x >> 6);
    if (wid >= total_wh) return;
    const uint32_t lane = threadIdx.x & 63u;
    if (lane >= 40u) return;

    const uint32_t tok_glob = uint32_t(wid >> 4);
    const uint32_t h = uint32_t(wid & 15u);
    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;

    constexpr int64_t kEosPle = 248044LL;
    const int64_t* ids_req = ids_ple_ext + uint64_t(req) * (T + 2u);
    const int64_t t0 = ids_req[j + 2u];
    const int64_t t1 = ids_req[j + 1u];
    const uint64_t m0 = uint64_t(mult_i64[0]);
    const uint64_t m1 = uint64_t(mult_i64[1]);
    const bool live1 = (t1 != kEosPle);
    uint64_t mixed = (uint64_t(t0) * m0) ^ (uint64_t(live1 ? t1 : kEosPle) * m1);
    if (h >= 8u) {
        const int64_t t2 = ids_req[j + 0u];
        const bool live2 = live1 && (t2 != kEosPle);
        const uint64_t m2 = uint64_t(mult_i64[2]);
        mixed ^= uint64_t(live2 ? t2 : kEosPle) * m2;
    }
    const int64_t signed_v = static_cast<int64_t>(mixed);
    const int64_t sz = sizes_i64[h];
    const int64_t off = offs_i64[h];
    if (sz <= 0 || off < 0) {
        reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = 0x7fc07fc07fc07fc0ULL;
        return;
    }
    int64_t rem = signed_v % sz;
    if (rem < 0) rem += sz;
    const uint64_t row_idx = uint64_t(rem) + uint64_t(off);
    if (row_idx >= total_linhas) {
        reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = 0x7fc07fc07fc07fc0ULL;
        return;
    }

    uint32_t pack4 = 0u;
    if (row_idx < linhas_hbm3) {
        if (tabela_ple_hbm3_dev == nullptr) {
            reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = 0x7fc07fc07fc07fc0ULL;
            return;
        }
        pack4 = carregar_u32_nt(
            reinterpret_cast<const uint32_t*>(tabela_ple_hbm3_dev + row_idx * kPleCols) + lane
        );
    } else {
        if (tabela_ple_host_cauda_dev == nullptr) {
            reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = 0x7fc07fc07fc07fc0ULL;
            return;
        }
        pack4 = carregar_u32_nt(
            reinterpret_cast<const uint32_t*>(tabela_ple_host_cauda_dev + (row_idx - linhas_hbm3) * kPleCols) + lane
        );
    }
    const uint64_t out4 =
        uint64_t(lut_bf16[pack4 & 255u]) |
        (uint64_t(lut_bf16[(pack4 >> 8) & 255u]) << 16) |
        (uint64_t(lut_bf16[(pack4 >> 16) & 255u]) << 32) |
        (uint64_t(lut_bf16[(pack4 >> 24) & 255u]) << 48);
    reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * kPleCols)[lane] = out4;
}

// 2b. PLE gate + Gemma RMSNorm + janela `ent_conv [B, 10240, 9 + T]` lendo `conv_slot_ptrs[req]` com `ple_conv_stride`.
//     Grid = (B * T * 4), Block = 256 (`__launch_bounds__(256, 4)`, Occ=4, 0 spill).
__global__ __launch_bounds__(256, 4) void kernel_fn_ple_gate_norm_batched_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ key_in,
    const uint16_t* __restrict__ val_in,
    const uint16_t* __restrict__ w_norm_key,
    const uint16_t* __restrict__ w_norm_query,
    const uint16_t* __restrict__ w_norm_conv,
    const uint64_t* __restrict__ conv_slot_ptrs,
    uint16_t* __restrict__ gated_out,
    uint16_t* __restrict__ ent_conv_out,
    uint32_t ple_conv_stride,
    uint32_t B,
    uint32_t T
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tok_glob = bid >> 2;
    const uint32_t ramo = bid & 3u;
    const uint32_t L = B * T;
    if (tok_glob >= L) return;

    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    constexpr uint32_t ITERS = 5u;  // 5 × 256 = 1280 pares = 2560 elementos
    const uint64_t off_tok = (uint64_t(tok_glob) * 4u + ramo) * kOculto;
    const uint32_t off_w = ramo * kOculto;

    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_in + off_tok);
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(key_in + off_tok);
    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(val_in + uint64_t(tok_glob) * kOculto);
    const uint32_t* wk_u32 = reinterpret_cast<const uint32_t*>(w_norm_key + off_w);
    const uint32_t* wq_u32 = reinterpret_cast<const uint32_t*>(w_norm_query + off_w);
    const uint32_t* wc_u32 = reinterpret_cast<const uint32_t*>(w_norm_conv + off_w);
    uint32_t* g_u32 = reinterpret_cast<uint32_t*>(gated_out + off_tok);

    float kx[10], qx[10];
    float sq_k = 0.0f, sq_q = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pk = k_u32[idx];
        const uint32_t pq = x_u32[idx];
        const float k0 = bf16_para_f32(uint16_t(pk));
        const float k1 = bf16_para_f32(uint16_t(pk >> 16));
        const float q0 = bf16_para_f32(uint16_t(pq));
        const float q1 = bf16_para_f32(uint16_t(pq >> 16));
        kx[2u * i] = k0;
        kx[2u * i + 1u] = k1;
        qx[2u * i] = q0;
        qx[2u * i + 1u] = q1;
        sq_k = fmaf(k0, k0, fmaf(k1, k1, sq_k));
        sq_q = fmaf(q0, q0, fmaf(q1, q1, sq_q));
    }

    sq_k = reduzir_soma_wave64(sq_k);
    sq_q = reduzir_soma_wave64(sq_q);
    __shared__ float lds_sk[4], lds_sq[4], lds_dot[4];
    if (lane == 0u) {
        lds_sk[wave] = sq_k;
        lds_sq[wave] = sq_q;
    }
    __syncthreads();
    const float inv_k = rsqrtf((lds_sk[0] + lds_sk[1] + lds_sk[2] + lds_sk[3]) * (1.0f / 2560.0f) + 1e-6f);
    const float inv_q = rsqrtf((lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3]) * (1.0f / 2560.0f) + 1e-6f);

    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pwk = wk_u32[idx];
        const uint32_t pwq = wq_u32[idx];
        const float kn0 = bf16_para_f32(f32_para_bf16_rne(kx[2u * i] * inv_k * (1.0f + bf16_para_f32(uint16_t(pwk)))));
        const float kn1 = bf16_para_f32(f32_para_bf16_rne(kx[2u * i + 1u] * inv_k * (1.0f + bf16_para_f32(uint16_t(pwk >> 16)))));
        const float qn0 = bf16_para_f32(f32_para_bf16_rne(qx[2u * i] * inv_q * (1.0f + bf16_para_f32(uint16_t(pwq)))));
        const float qn1 = bf16_para_f32(f32_para_bf16_rne(qx[2u * i + 1u] * inv_q * (1.0f + bf16_para_f32(uint16_t(pwq >> 16)))));
        dot = fmaf(kn0, qn0, fmaf(kn1, qn1, dot));
    }

    dot = reduzir_soma_wave64(dot);
    if (lane == 0u) lds_dot[wave] = dot;
    __syncthreads();
    const float score = (lds_dot[0] + lds_dot[1] + lds_dot[2] + lds_dot[3]) * kInvSqrt2560;
    const float sinal = (score > 0.0f) ? 1.0f : ((score < 0.0f) ? -1.0f : 0.0f);
    const float mag = fmaxf(fabsf(score), 1e-6f);
    const float gate_f = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-(sinal * sqrtf(mag))))));

    float gv[10];
    float sq_g = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pv = v_u32[idx];
        const uint16_t gb0 = f32_para_bf16_rne(gate_f * bf16_para_f32(uint16_t(pv)));
        const uint16_t gb1 = f32_para_bf16_rne(gate_f * bf16_para_f32(uint16_t(pv >> 16)));
        g_u32[idx] = uint32_t(gb0) | (uint32_t(gb1) << 16);
        const float gf0 = bf16_para_f32(gb0);
        const float gf1 = bf16_para_f32(gb1);
        gv[2u * i] = gf0;
        gv[2u * i + 1u] = gf1;
        sq_g = fmaf(gf0, gf0, fmaf(gf1, gf1, sq_g));
    }

    sq_g = reduzir_soma_wave64(sq_g);
    if (lane == 0u) lds_sk[wave] = sq_g;
    __syncthreads();
    const float inv_g = rsqrtf((lds_sk[0] + lds_sk[1] + lds_sk[2] + lds_sk[3]) * (1.0f / 2560.0f) + 1e-6f);

    const uint32_t cols_ent = 9u + T;
    const uint16_t* hist_conv = reinterpret_cast<const uint16_t*>(conv_slot_ptrs[req]);
    uint16_t* ent_req = ent_conv_out + uint64_t(req) * kHcLarg * cols_ent;

    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pwc = wc_u32[idx];
        const uint16_t n0 = f32_para_bf16_rne(gv[2u * i] * inv_g * (1.0f + bf16_para_f32(uint16_t(pwc))));
        const uint16_t n1 = f32_para_bf16_rne(gv[2u * i + 1u] * inv_g * (1.0f + bf16_para_f32(uint16_t(pwc >> 16))));
        const uint32_t c0 = off_w + idx * 2u;
        const uint32_t c1 = c0 + 1u;
        ent_req[uint64_t(c0) * cols_ent + 9u + j] = n0;
        ent_req[uint64_t(c1) * cols_ent + 9u + j] = n1;

        if (j == 0u) {
            const uint16_t* h0 = hist_conv + uint64_t(c0) * ple_conv_stride;
            const uint16_t* h1 = hist_conv + uint64_t(c1) * ple_conv_stride;
            uint16_t* e0 = ent_req + uint64_t(c0) * cols_ent;
            uint16_t* e1 = ent_req + uint64_t(c1) * cols_ent;
            #pragma unroll
            for (uint32_t k = 0u; k < 9u; ++k) {
                e0[k] = h0[k];
                e1[k] = h1[k];
            }
        }
    }
}

// 2c. PLE conv1d dilatada 3 + IEEE SiLU + soma residual in-place batched (`Grid = (40, B * T)`, `Block = 256`).
__global__ __launch_bounds__(256, 4) void kernel_fn_ple_conv_silu_res_batched_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ gated_in,
    const uint16_t* __restrict__ ent_conv,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__ x_out,
    uint32_t B,
    uint32_t T
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t tok_glob = blockIdx.y;
    const uint32_t L = B * T;
    if (c >= kHcLarg || tok_glob >= L) return;

    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;
    const uint32_t cols_ent = 9u + T;
    const uint16_t* ec = ent_conv + (uint64_t(req) * kHcLarg + c) * cols_ent;
    const uint16_t* wc = w_conv + uint64_t(c) * 4u;

    float acc = bf16_para_f32(ec[j + 0u]) * bf16_para_f32(wc[0]);
    acc = fmaf(bf16_para_f32(ec[j + 3u]), bf16_para_f32(wc[1]), acc);
    acc = fmaf(bf16_para_f32(ec[j + 6u]), bf16_para_f32(wc[2]), acc);
    acc = fmaf(bf16_para_f32(ec[j + 9u]), bf16_para_f32(wc[3]), acc);

    const float cb = bf16_para_f32(f32_para_bf16_rne(acc));
    const float cy = bf16_para_f32(f32_para_bf16_rne(cb * (1.0f / (1.0f + expf(-cb)))));
    const uint64_t idx = uint64_t(tok_glob) * kHcLarg + c;
    const float g = bf16_para_f32(gated_in[idx]);
    const float x = bf16_para_f32(x_in[idx]);
    x_out[idx] = f32_para_bf16_rne(x + (g + cy));
}

// =================================================================================================
// 3. GDN BATCHED MULTI-SLOT (`H_K=16, H_V=48, D=128, C=10240, QKVZBA=16480, gdn_conv_stride=10`)
// =================================================================================================

// 3a+3b. Macro-Kernel GDN FUSED (`conv1d + SiLU + L2 norm + recorrência DeltaNet + gate + RMSNorm` em 1 launch!).
//        Grid = (48 cabeças V, B), Block = 512 (4 quartos de 32 linhas em `dk`, `s_reg[32]`, `<= 128 VGPRs`,
//        `0 AGPR`, `0 spill`, `Occupancy >= 2 CTAs/CU` -> 384 CTAs em `B=8` cabem em 1 única onda!).
//        Paraleliza 4× `conv1d+SiLU` de `Q/K/V` + `decay/beta`, pula escrita de snapshot em `j == T - 1`
//        (preservando guarda A2 `T_cap >= T - 1`), e opera direto sobre `conv_state[slot_r]` e `replayssm.ckpt[slot_r]`.
template <typename ConvPtr>
__device__ __forceinline__ float gdn_conv1d_silu_canal_inline(
    ConvPtr conv_slot,
    const uint16_t* __restrict__ qkvzba_req,
    const uint16_t* __restrict__ w_conv,
    uint32_t c,
    uint32_t gdn_conv_stride,
    uint32_t j
) {
    ConvPtr hist = conv_slot + uint64_t(c) * gdn_conv_stride;
    const uint16_t* q_col = qkvzba_req + c;
    const uint16_t* wc = w_conv + uint64_t(c) * 4u;

    const float x0 = bf16_para_f32((j < 3u) ? hist[j] : q_col[uint64_t(j - 3u) * kGdnQkvzba]);
    const float x1 = bf16_para_f32((j + 1u < 3u) ? hist[j + 1u] : q_col[uint64_t(j - 2u) * kGdnQkvzba]);
    const float x2 = bf16_para_f32((j + 2u < 3u) ? hist[j + 2u] : q_col[uint64_t(j - 1u) * kGdnQkvzba]);
    const float x3 = bf16_para_f32(q_col[uint64_t(j) * kGdnQkvzba]);

    const float w0 = bf16_para_f32(wc[0]);
    const float w1 = bf16_para_f32(wc[1]);
    const float w2 = bf16_para_f32(wc[2]);
    const float w3 = bf16_para_f32(wc[3]);

    const float y = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
    const float silu = y * (1.0f / (1.0f + expf(-y)));
    return bf16_para_f32(f32_para_bf16_rne(silu));
}

// Janela deslizante em registradores para `conv1d(K=4) + SiLU` (Ciclo-2 Flash-Next):
// Carrega `w_conv[c, 0..3]` e `conv_slot[c, 0..2]` UMA ÚNICA VEZ antes do laço `for (j = 0..T-1)`,
// reduzindo de `8 × T` para `7 + T` cargas 16-bit por canal e preservando ordem FMA 100% 0-ULP bit-exata.
struct GdnConvJanela {
    uint32_t w01;
    uint32_t w23;
    uint32_t h01;
    uint32_t h2;

    template <typename ConvPtr>
    __device__ __forceinline__ void carregar(
        ConvPtr conv_slot,
        const uint16_t* __restrict__ w_conv,
        uint32_t c,
        uint32_t gdn_conv_stride
    ) {
        const uint16_t* wc = w_conv + uint64_t(c) * 4u;
        w01 = uint32_t(wc[0]) | (uint32_t(wc[1]) << 16);
        w23 = uint32_t(wc[2]) | (uint32_t(wc[3]) << 16);
        ConvPtr hist = conv_slot + uint64_t(c) * gdn_conv_stride;
        h01 = uint32_t(hist[0]) | (uint32_t(hist[1]) << 16);
        h2 = uint32_t(hist[2]);
    }

    __device__ __forceinline__ float avancar(uint16_t x3_raw) {
        const float x0 = bf16_para_f32(uint16_t(h01 & 0xFFFFu));
        const float x1 = bf16_para_f32(uint16_t(h01 >> 16));
        const float x2 = bf16_para_f32(uint16_t(h2));
        const float x3 = bf16_para_f32(x3_raw);
        h01 = (h01 >> 16) | (h2 << 16);
        h2 = uint32_t(x3_raw);

        const float w0 = bf16_para_f32(uint16_t(w01 & 0xFFFFu));
        const float w1 = bf16_para_f32(uint16_t(w01 >> 16));
        const float w2 = bf16_para_f32(uint16_t(w23 & 0xFFFFu));
        const float w3 = bf16_para_f32(uint16_t(w23 >> 16));

        const float y = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
        const float silu = y * (1.0f / (1.0f + expf(-y)));
        return bf16_para_f32(f32_para_bf16_rne(silu));
    }
};

// 3a. Macro-Kernel GDN FUSED single-launch `float4` (`B >= 4`: `192..384 CTAs`, `Block = 512`, `Occ >= 2`, 0 spill).
//     Vetoriza leitura/escrita de `estado_S` e `s_snaps` em `float4` (4× menos instruções VMEM, 512 B coalescidos por
//     meia-wave), 100% DPP (`0 ds_bpermute`) e 4 barreiras por token (vs 7 em v13).
// @llmdoc Salto v16-BoB (Wave 9B) sobre v14 GDN `B >= 4` (medido `-22,9%` em `task-20150`: `43,5 -> 33,6 µs`,
//         `-0,371 ms/p` em B=8): streaming NT `carregar_f4_nt`/`armazenar_f4_nt` em `S` (`s_head_f4`) e `s_snaps_opt`,
//         hoist de `a_log`/`dt_bias`/`w_norm` antes das cargas NT de `S`, leitura fundida `core0/core1` em `lds_red`,
//         mantendo `swizzle_xcd8_linear` (1 `req` inteiro de 48 cabeças/XCD em B=8), `PtrGlobal` (0 `flat_*`),
//         `wave_s` SGPR (`readfirstlane`), 4 barreiras/token, `lds_red` stride `132` (0 conflito 2-way, 0 `ds_bpermute`)
//         e ordem FP32 100% bit-a-bit idêntica à v15 nas 3 reduções de norma (`q_sq`, `k_sq`, `c_sq`).
__global__ __launch_bounds__(512, 2) void kernel_fn_gdn_passo_fundido_batched_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint64_t* __restrict__ conv_ptrs,
    const uint16_t* __restrict__ w_conv,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ w_norm_bf16,
    const uint64_t* __restrict__ s_ptrs,
    float* __restrict__ s_snaps_opt,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t gdn_conv_stride,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T
) {
    if (blockIdx.x >= kGdnHv || blockIdx.y >= B) return;
    const uint32_t wg_id = blockIdx.y * kGdnHv + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, gridDim.y * kGdnHv);
    const uint32_t req = swz_id / kGdnHv;
    const uint32_t h = swz_id - req * kGdnHv;  // 0..47
    if (h >= kGdnHv || req >= B) return;

    const uint32_t hk = h / 3u;      // 16 cabeças Q/K replicadas 3× -> 48 cabeças V
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t dv_f4 = tid & 31u;  // 0..31 -> 128 floats coalescidos em 32 lanes
    const uint32_t k_grp = tid >> 5;   // 0..15 -> 16 grupos de 8 linhas em `dk` (= 128)
    const uint32_t dk_base = k_grp * 8u;

    __shared__ alignas(16) float lds_q[128];
    __shared__ alignas(16) float lds_k[128];
    __shared__ float lds_v[128];
    __shared__ alignas(16) float lds_delta[128];
    // Stride `132` floats = `33 * float4` (+4 bancos mod 32 entre linhas): elimina 100% conflito 2-way em `ds_read2st64_b32`.
    __shared__ union {
        float f[16][132];
        float4 f4[16][33];
    } lds_red;
    __shared__ float lds_decay;
    __shared__ float lds_beta;

    // Ciclo 2 (Alavanca 3): dispara cargas L2 leves (`a_log`/`dt_bias`/`w_norm`) SEM `expf()` antes do burst NT de `S`,
    // emitindo os 8 `carregar_f4_nt` de `S` imediatamente e ocultando `-expf(a_log)` atrás da latência HBM3 de `S`!
    uint16_t a_log_raw = 0u;
    uint16_t dtb_raw = 0u;
    if (wave_s == 5u && lane == 0u) {
        a_log_raw = a_log_bf16[h];
        dtb_raw = dt_bias_bf16[h];
    }
    uint16_t wn0_raw = 0u;
    uint16_t wn1_raw = 0u;
    if (wave_s == 0u) {
        wn0_raw = w_norm_bf16[lane];
        wn1_raw = w_norm_bf16[lane + 64u];
    }
    asm volatile("" ::: "memory");

    const PtrGlobal<F32x4> s_head_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<uintptr_t>(reinterpret_cast<float*>(s_ptrs[req]) + uint64_t(h) * 16384u)
    );
    const uint32_t s_lane_off = dk_base * 32u + dv_f4;

    F32x4 s_reg[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_reg[i] = carregar_f4_nt(s_head_f4 + s_lane_off + i * 32u);
    }

    float neg_exp_alog = 0.0f;
    float dtb = 0.0f;
    if (wave_s == 5u && lane == 0u) {
        neg_exp_alog = -expf(bf16_para_f32(a_log_raw));
        dtb = bf16_para_f32(dtb_raw);
    }
    const float w_n0 = bf16_para_f32(wn0_raw);
    const float w_n1 = bf16_para_f32(wn1_raw);

    const PtrGlobalConst<uint16_t> conv_slot =
        reinterpret_cast<PtrGlobalConst<uint16_t>>(uintptr_t(conv_ptrs[req]));
    const uint16_t* qkvzba_req = qkvzba + uint64_t(req) * T * kGdnQkvzba;
    uint16_t* gated_req = gated_out_bf16 + uint64_t(req) * T * kGdnZDim;
    float* snaps_req = (s_snaps_opt != nullptr && T_cap > 0u)
        ? (s_snaps_opt + uint64_t(req) * T_cap * kGdnHv * 16384u)
        : nullptr;

    #pragma unroll 1
    for (uint32_t j = 0u; j < T; ++j) {
        const uint16_t* row_qkvzba = qkvzba_req + uint64_t(j) * kGdnQkvzba;

        // Despacho escalar por `wave_s` (0 `saveexec` aninhado): `wave 1` faz Q + L2norm, `wave 2` faz K + L2norm,
        // `waves 3..4` fazem V, `wave 5` faz decay/beta — 1 única barreira no fim!
        if (wave_s == 1u) {
            const float q0 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, hk * 128u + lane, gdn_conv_stride, j);
            const float q1 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, hk * 128u + lane + 64u, gdn_conv_stride, j);
            const float qs0 = reduzir_soma_wave64(q0 * q0);
            const float qs1 = reduzir_soma_wave64(q1 * q1);
            const float q_inv = rsqrtf(qs0 + qs1 + 1e-6f) * kInvSqrt128;
            lds_q[lane] = q0 * q_inv;
            lds_q[lane + 64u] = q1 * q_inv;
        } else if (wave_s == 2u) {
            const float k0 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane, gdn_conv_stride, j);
            const float k1 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane + 64u, gdn_conv_stride, j);
            const float ks0 = reduzir_soma_wave64(k0 * k0);
            const float ks1 = reduzir_soma_wave64(k1 * k1);
            const float k_inv = rsqrtf(ks0 + ks1 + 1e-6f);
            lds_k[lane] = k0 * k_inv;
            lds_k[lane + 64u] = k1 * k_inv;
        } else if (wave_s == 3u || wave_s == 4u) {
            const uint32_t dv_v = ((wave_s - 3u) << 6) + lane;
            lds_v[dv_v] = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, 4096u + h * 128u + dv_v, gdn_conv_stride, j);
        } else if (wave_s == 5u) {
            if (lane == 0u) {
                const float b_raw = bf16_para_f32(row_qkvzba[16384u + h]);
                const float a_raw = bf16_para_f32(row_qkvzba[16432u + h]);
                const float x_sp = a_raw + dtb;
                const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
                lds_decay = expf(neg_exp_alog * sp);
                lds_beta = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
            }
        }
        __syncthreads();  // Barreira #1: Q/K/V/decay/beta prontos e `wave 0` finalizou leitura de `lds_red` de `j-1`.

        const float dec = lds_decay;
        const float beta = lds_beta;

        float4 pred_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        {
            const float4* k_f4 = reinterpret_cast<const float4*>(lds_k + dk_base);
            const float4 kv0 = k_f4[0];
            const float4 kv1 = k_f4[1];
            const float kv_loc[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float kv = kv_loc[i];
                s_reg[i][0] *= dec;
                s_reg[i][1] *= dec;
                s_reg[i][2] *= dec;
                s_reg[i][3] *= dec;
                pred_part.x = fmaf(kv, s_reg[i][0], pred_part.x);
                pred_part.y = fmaf(kv, s_reg[i][1], pred_part.y);
                pred_part.z = fmaf(kv, s_reg[i][2], pred_part.z);
                pred_part.w = fmaf(kv, s_reg[i][3], pred_part.w);
            }
        }
        lds_red.f4[k_grp][dv_f4] = pred_part;
        __syncthreads();  // Barreira #2: `pred_part` em `lds_red`.

        if (wave_s < 2u) {
            const uint32_t dv_c = (wave_s << 6) + lane;
            float pred = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < 16u; ++r) {
                pred += lds_red.f[r][dv_c];
            }
            lds_delta[dv_c] = beta * (lds_v[dv_c] - pred);
        }
        __syncthreads();  // Barreira #3: `lds_delta` pronto.

        const float4 delta = reinterpret_cast<const float4*>(lds_delta)[dv_f4];
        float4 core_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        {
            const float4* k_f4 = reinterpret_cast<const float4*>(lds_k + dk_base);
            const float4* q_f4 = reinterpret_cast<const float4*>(lds_q + dk_base);
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float4 kvh = k_f4[half];
                const float4 qvh = q_f4[half];
                const float k4[4] = {kvh.x, kvh.y, kvh.z, kvh.w};
                const float q4[4] = {qvh.x, qvh.y, qvh.z, qvh.w};
                const uint32_t base_i = half * 4u;
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t i = base_i + m;
                    const float kv = k4[m];
                    const float qv = q4[m];
                    s_reg[i][0] = fmaf(kv, delta.x, s_reg[i][0]);
                    s_reg[i][1] = fmaf(kv, delta.y, s_reg[i][1]);
                    s_reg[i][2] = fmaf(kv, delta.z, s_reg[i][2]);
                    s_reg[i][3] = fmaf(kv, delta.w, s_reg[i][3]);
                    core_part.x = fmaf(qv, s_reg[i][0], core_part.x);
                    core_part.y = fmaf(qv, s_reg[i][1], core_part.y);
                    core_part.z = fmaf(qv, s_reg[i][2], core_part.z);
                    core_part.w = fmaf(qv, s_reg[i][3], core_part.w);
                }
            }
        }
        lds_red.f4[k_grp][dv_f4] = core_part;
        __syncthreads();  // Barreira #4 (última do token!): `core_part` em `lds_red`; `lds_q/k/v/decay/beta` livres para `j+1`.

        // Grava snapshot NT apenas para `j < T - 1` (`j == T - 1` vai direto em `s_head_f4`, zero write-allocate L2/L3!).
        if (snaps_req != nullptr && (j + 1u < T) && j < T_cap) {
            F32x4* snap_f4 = reinterpret_cast<F32x4*>(
                snaps_req + (uint64_t(j) * kGdnHv + h) * 16384u
            ) + s_lane_off;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                armazenar_f4_nt(snap_f4 + i * 32u, s_reg[i]);
            }
        }

        // `wave 0` reduz `core` + RMSNorm + gate em 2 canais/thread (`lane` e `lane+64`) SEM barreiras extras:
        // `waves 1..5` avançam direto para `conv1d` de `j+1` (Barreira #1 de `j+1` protege a reescrita de `lds_red`).
        if (wave_s == 0u) {
            const uint16_t* z_ptr = row_qkvzba + 10240u + uint64_t(h) * 128u;
            const uint16_t z0_raw = z_ptr[lane];
            const uint16_t z1_raw = z_ptr[lane + 64u];
            float core0 = 0.0f;
            float core1 = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < 16u; ++r) {
                core0 += lds_red.f[r][lane];
                core1 += lds_red.f[r][lane + 64u];
            }
            const float c_bf0 = bf16_para_f32(f32_para_bf16_rne(core0));
            const float c_bf1 = bf16_para_f32(f32_para_bf16_rne(core1));
            const float c_sq0 = reduzir_soma_wave64(c_bf0 * c_bf0);
            const float c_sq1 = reduzir_soma_wave64(c_bf1 * c_bf1);
            const float inv_rms = rsqrtf((c_sq0 + c_sq1) * (1.0f / 128.0f) + 1e-6f);

            const float n0 = bf16_para_f32(f32_para_bf16_rne(c_bf0 * inv_rms)) * w_n0;
            const float n1 = bf16_para_f32(f32_para_bf16_rne(c_bf1 * inv_rms)) * w_n1;
            const float z0 = bf16_para_f32(z0_raw);
            const float z1 = bf16_para_f32(z1_raw);
            const float g0 = bf16_para_f32(f32_para_bf16_rne(n0)) * (1.0f / (1.0f + expf(-z0)));
            const float g1 = bf16_para_f32(f32_para_bf16_rne(n1)) * (1.0f / (1.0f + expf(-z1)));
            uint16_t* out_ptr = gated_req + (uint64_t(j) * kGdnHv + h) * 128u;
            out_ptr[lane] = f32_para_bf16_rne(g0);
            out_ptr[lane + 64u] = f32_para_bf16_rne(g1);
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        armazenar_f4_nt(s_head_f4 + s_lane_off + i * 32u, s_reg[i]);
    }
}

// 3b. Macro-Kernel GDN FUSED `Split-DV` (`SPLIT_DV = 6` em `B = 1`, `3` em `B = 2`, `2` em `B = 3` -> `288 CTAs = 94,7%`
//     das 304 CUs, 1 única onda!). Divide as 32 colunas `float4` (`DV = 128`) em `SPLIT_DV` fatias disjuntas (zero
//     comunicação cross-CTA na recorrência DeltaNet), 4 barreiras/token, `PtrGlobal` (0 `flat_*`), `S` temporal em B=1..3,
//     `armazenar_f4_nt` em `s_snaps_opt`, `wave_s` SGPR (`readfirstlane`) e grade natural `(48, B, SPLIT_DV)` (`48 % 8 == 0`
//     agrupa naturalmente todas as fatias da mesma cabeça no mesmo XCD!).
// @llmdoc Salto v16-BoB (Wave 9B) GDN `B<=3` (`SPLIT_DV=6/3/2`, medido `B=1: 8,05 -> 7,84 ms/p` em `task-20150`):
//         `PtrGlobal` (`23 -> 0 flat_*` em `S`/`conv_slot`, mantendo `S` temporal em L2/L3), `armazenar_f4_nt` em
//         `s_snaps_opt`, `wave_s` SGPR (`readfirstlane`), hoist `-expf(alog)` fora do laço `j`, redução DPP
//         `0 ds_bpermute`, 4 barreiras/token e ordem FP32 preservada bit-a-bit frente à v15.
template <uint32_t SPLIT_DV>
__global__ __launch_bounds__((SPLIT_DV == 6u) ? 256 : 512, (SPLIT_DV == 6u) ? 4 : 2)
void kernel_fn_gdn_passo_fundido_splitdv_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint64_t* __restrict__ conv_ptrs,
    const uint16_t* __restrict__ w_conv,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint64_t* __restrict__ s_ptrs,
    float* __restrict__ s_snaps_opt,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t gdn_conv_stride,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T
) {
    static_assert(SPLIT_DV == 6u || SPLIT_DV == 3u || SPLIT_DV == 2u, "SPLIT_DV deve ser 6, 3 ou 2");
    constexpr uint32_t BASE_F4 = 32u / SPLIT_DV;                       // 5, 10, 16
    constexpr uint32_t REM_F4 = 32u % SPLIT_DV;                        // 2, 2, 0
    constexpr uint32_t LANES_DV = (SPLIT_DV == 6u) ? 8u : 16u;         // 8, 16, 16
    constexpr uint32_t DV_STRIDE = LANES_DV * 4u;                      // 32, 64, 64 floats
    constexpr uint32_t BLOCK_DIM = (SPLIT_DV == 6u) ? 256u : 512u;     // 256, 512, 512 (`K_PER_TH = 4` em todos!)
    constexpr uint32_t K_GRPS = BLOCK_DIM / LANES_DV;                  // 32, 32, 32
    constexpr uint32_t K_PER_TH = 128u / K_GRPS;                       // 4, 4, 4
    constexpr uint32_t RED_ROWS = BLOCK_DIM / 16u;                     // 16, 32, 32

    // Grade natural `(48, B, SPLIT_DV)`: no CDNA3 (8 XCDs, x varia mais rápido), `(x + 48*y + 48*B*z) % 8 == x % 8`
    // agrupa naturalmente todas as `SPLIT_DV` fatias da mesma cabeça `h` no mesmo XCD.
    const uint32_t h = blockIdx.x;    // 0..47
    const uint32_t req = blockIdx.y;  // 0..B-1
    const uint32_t sdv = blockIdx.z;  // 0..SPLIT_DV-1
    if (h >= kGdnHv || req >= B || sdv >= SPLIT_DV) return;

    const uint32_t my_dv_f4 = BASE_F4 + ((sdv < REM_F4) ? 1u : 0u);
    const uint32_t dv_f4_base = sdv * BASE_F4 + ((sdv < REM_F4) ? sdv : REM_F4);
    const uint32_t my_dv_cnt = my_dv_f4 * 4u;
    const uint32_t dv_base = dv_f4_base * 4u;

    const uint32_t hk = h / 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // SGPR!
    const uint32_t lane = tid & 63u;
    const uint32_t dv_f4 = tid & (LANES_DV - 1u);
    const uint32_t k_grp = tid / LANES_DV;
    const uint32_t dk_base = k_grp * K_PER_TH;
    const uint32_t row16 = tid >> 4;
    const bool dv_ativo = (dv_f4 < my_dv_f4);

    __shared__ float lds_q[128];
    __shared__ float lds_k[128];
    __shared__ float lds_v[DV_STRIDE];
    __shared__ alignas(16) float lds_delta[DV_STRIDE];
    __shared__ union {
        float f[RED_ROWS][DV_STRIDE];
        float4 f4[RED_ROWS][LANES_DV];
    } lds_red;
    __shared__ float lds_decay;
    __shared__ float lds_beta;

    float neg_exp_alog = 0.0f;
    float dtb = 0.0f;
    if (wave_s == 3u && lane == 0u) {
        neg_exp_alog = -expf(bf16_para_f32(a_log_bf16[h]));
        dtb = bf16_para_f32(dt_bias_bf16[h]);
    }

    const PtrGlobal<F32x4> s_row_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<uintptr_t>(reinterpret_cast<float*>(s_ptrs[req]) + uint64_t(h) * 16384u)
    ) + uint64_t(dk_base) * 32u + dv_f4_base + dv_f4;

    F32x4 s_reg[K_PER_TH];
    #pragma unroll
    for (uint32_t i = 0u; i < K_PER_TH; ++i) {
        s_reg[i] = dv_ativo ? carregar_f4_global(s_row_f4 + i * 32u) : F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const PtrGlobalConst<uint16_t> conv_slot =
        reinterpret_cast<PtrGlobalConst<uint16_t>>(uintptr_t(conv_ptrs[req]));
    const uint16_t* qkvzba_req = qkvzba + uint64_t(req) * T * kGdnQkvzba;
    uint16_t* gated_req = gated_out_bf16 + uint64_t(req) * T * kGdnZDim;
    float* snaps_req = (s_snaps_opt != nullptr && T_cap > 0u)
        ? (s_snaps_opt + uint64_t(req) * T_cap * kGdnHv * 16384u)
        : nullptr;

    #pragma unroll 1
    for (uint32_t j = 0u; j < T; ++j) {
        const uint16_t* row_qkvzba = qkvzba_req + uint64_t(j) * kGdnQkvzba;

        if (wave_s == 0u) {
            const float q0 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, hk * 128u + lane, gdn_conv_stride, j);
            const float q1 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, hk * 128u + lane + 64u, gdn_conv_stride, j);
            const float q_sq = reduzir_soma_wave64(fmaf(q0, q0, q1 * q1));
            const float q_inv = rsqrtf(q_sq + 1e-6f) * kInvSqrt128;
            lds_q[lane] = q0 * q_inv;
            lds_q[lane + 64u] = q1 * q_inv;
        } else if (wave_s == 1u) {
            const float k0 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane, gdn_conv_stride, j);
            const float k1 = gdn_conv1d_silu_canal_inline(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane + 64u, gdn_conv_stride, j);
            const float k_sq = reduzir_soma_wave64(fmaf(k0, k0, k1 * k1));
            const float k_inv = rsqrtf(k_sq + 1e-6f);
            lds_k[lane] = k0 * k_inv;
            lds_k[lane + 64u] = k1 * k_inv;
        } else if (wave_s == 2u) {
            if (lane < my_dv_cnt) {
                lds_v[lane] = gdn_conv1d_silu_canal_inline(
                    conv_slot, qkvzba_req, w_conv, 4096u + h * 128u + dv_base + lane, gdn_conv_stride, j
                );
            }
        } else if (wave_s == 3u && lane == 0u) {
            const float b_raw = bf16_para_f32(row_qkvzba[16384u + h]);
            const float a_raw = bf16_para_f32(row_qkvzba[16432u + h]);
            const float x_sp = a_raw + dtb;
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            lds_decay = expf(neg_exp_alog * sp);
            lds_beta = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
        }
        __syncthreads();  // Barreira A

        const float dec = lds_decay;
        const float beta = lds_beta;

        float4 pred_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            const float kv = lds_k[dk_base + i];
            s_reg[i][0] *= dec;
            s_reg[i][1] *= dec;
            s_reg[i][2] *= dec;
            s_reg[i][3] *= dec;
            pred_part.x = fmaf(kv, s_reg[i][0], pred_part.x);
            pred_part.y = fmaf(kv, s_reg[i][1], pred_part.y);
            pred_part.z = fmaf(kv, s_reg[i][2], pred_part.z);
            pred_part.w = fmaf(kv, s_reg[i][3], pred_part.w);
        }
        if constexpr (LANES_DV == 8u) {
            // Reduz par de grupos K dentro da linha DPP de 16 lanes (`row_shr:8`, 0 `ds_bpermute`) para lanes 8..15.
            pred_part.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.x), 0x118, 0xF, 0xF, true));
            pred_part.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.y), 0x118, 0xF, 0xF, true));
            pred_part.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.z), 0x118, 0xF, 0xF, true));
            pred_part.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.w), 0x118, 0xF, 0xF, true));
            if (((lane & 8u) != 0u) && dv_ativo) {
                lds_red.f4[row16][dv_f4] = pred_part;
            }
        } else {
            if (dv_ativo) {
                lds_red.f4[row16][dv_f4] = pred_part;
            }
        }
        __syncthreads();  // Barreira B

        if (wave_s == 0u && lane < my_dv_cnt) {
            float pred =
                ((lds_red.f[0][lane] + lds_red.f[1][lane]) + (lds_red.f[2][lane] + lds_red.f[3][lane])) +
                ((lds_red.f[4][lane] + lds_red.f[5][lane]) + (lds_red.f[6][lane] + lds_red.f[7][lane])) +
                ((lds_red.f[8][lane] + lds_red.f[9][lane]) + (lds_red.f[10][lane] + lds_red.f[11][lane])) +
                ((lds_red.f[12][lane] + lds_red.f[13][lane]) + (lds_red.f[14][lane] + lds_red.f[15][lane]));
            if constexpr (RED_ROWS == 32u) {
                pred +=
                    ((lds_red.f[16][lane] + lds_red.f[17][lane]) + (lds_red.f[18][lane] + lds_red.f[19][lane])) +
                    ((lds_red.f[20][lane] + lds_red.f[21][lane]) + (lds_red.f[22][lane] + lds_red.f[23][lane])) +
                    ((lds_red.f[24][lane] + lds_red.f[25][lane]) + (lds_red.f[26][lane] + lds_red.f[27][lane])) +
                    ((lds_red.f[28][lane] + lds_red.f[29][lane]) + (lds_red.f[30][lane] + lds_red.f[31][lane]));
            }
            lds_delta[lane] = beta * (lds_v[lane] - pred);
        }
        __syncthreads();  // Barreira C

        const float4 delta = dv_ativo ? reinterpret_cast<const float4*>(lds_delta)[dv_f4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 core_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            const float kv = lds_k[dk_base + i];
            const float qv = lds_q[dk_base + i];
            s_reg[i][0] = fmaf(kv, delta.x, s_reg[i][0]);
            s_reg[i][1] = fmaf(kv, delta.y, s_reg[i][1]);
            s_reg[i][2] = fmaf(kv, delta.z, s_reg[i][2]);
            s_reg[i][3] = fmaf(kv, delta.w, s_reg[i][3]);
            core_part.x = fmaf(qv, s_reg[i][0], core_part.x);
            core_part.y = fmaf(qv, s_reg[i][1], core_part.y);
            core_part.z = fmaf(qv, s_reg[i][2], core_part.z);
            core_part.w = fmaf(qv, s_reg[i][3], core_part.w);
        }
        if constexpr (LANES_DV == 8u) {
            core_part.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.x), 0x118, 0xF, 0xF, true));
            core_part.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.y), 0x118, 0xF, 0xF, true));
            core_part.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.z), 0x118, 0xF, 0xF, true));
            core_part.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.w), 0x118, 0xF, 0xF, true));
            if (((lane & 8u) != 0u) && dv_ativo) {
                lds_red.f4[row16][dv_f4] = core_part;
            }
        } else {
            if (dv_ativo) {
                lds_red.f4[row16][dv_f4] = core_part;
            }
        }
        __syncthreads();  // Barreira D (já isola leituras de `lds_q/k/v/delta` da escrita da próxima iteração `j+1`!)

        if (wave_s == 0u && lane < my_dv_cnt) {
            float core =
                ((lds_red.f[0][lane] + lds_red.f[1][lane]) + (lds_red.f[2][lane] + lds_red.f[3][lane])) +
                ((lds_red.f[4][lane] + lds_red.f[5][lane]) + (lds_red.f[6][lane] + lds_red.f[7][lane])) +
                ((lds_red.f[8][lane] + lds_red.f[9][lane]) + (lds_red.f[10][lane] + lds_red.f[11][lane])) +
                ((lds_red.f[12][lane] + lds_red.f[13][lane]) + (lds_red.f[14][lane] + lds_red.f[15][lane]));
            if constexpr (RED_ROWS == 32u) {
                core +=
                    ((lds_red.f[16][lane] + lds_red.f[17][lane]) + (lds_red.f[18][lane] + lds_red.f[19][lane])) +
                    ((lds_red.f[20][lane] + lds_red.f[21][lane]) + (lds_red.f[22][lane] + lds_red.f[23][lane])) +
                    ((lds_red.f[24][lane] + lds_red.f[25][lane]) + (lds_red.f[26][lane] + lds_red.f[27][lane])) +
                    ((lds_red.f[28][lane] + lds_red.f[29][lane]) + (lds_red.f[30][lane] + lds_red.f[31][lane]));
            }
            gated_req[(uint64_t(j) * kGdnHv + h) * 128u + dv_base + lane] = f32_para_bf16_rne(core);
        }

        if (snaps_req != nullptr && (j + 1u < T) && j < T_cap && dv_ativo) {
            F32x4* snap_f4 = reinterpret_cast<F32x4*>(
                snaps_req + (uint64_t(j) * kGdnHv + h) * 16384u
            ) + uint64_t(dk_base) * 32u + dv_f4_base + dv_f4;
            #pragma unroll
            for (uint32_t i = 0u; i < K_PER_TH; ++i) {
                armazenar_f4_nt(snap_f4 + i * 32u, s_reg[i]);
            }
        }
    }

    if (dv_ativo) {
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            armazenar_f4_global(s_row_f4 + i * 32u, s_reg[i]);
        }
    }
}

// 3c. Epílogo in-place GDN `RMSNorm(core_bf16) * w_norm * sigmoid(z)` residente em L2 sobre `gated_out`:
//     Grid = (48, B * T), Block = 64 (1 wave64/cabeça/token, 0 B LDS, 0 `__syncthreads()`, Occ=8, 100% DPP!).
// @llmdoc Completa `kernel_fn_gdn_passo_fundido_splitdv_bf16` com fórmula bit-exata e zero scratch extra.
__global__ __launch_bounds__(64, 8) void kernel_fn_gdn_rmsnorm_gate_inplace_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ w_norm_bf16,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t L
) {
    const uint32_t h = blockIdx.x;    // 0..47
    const uint32_t tok = blockIdx.y;  // 0..B*T-1
    if (h >= kGdnHv || tok >= L) return;

    const uint32_t lane = threadIdx.x;  // 0..63
    uint16_t* g_dst = gated_out_bf16 + (uint64_t(tok) * kGdnHv + h) * 128u;
    const float c_bf0 = bf16_para_f32(g_dst[lane]);
    const float c_bf1 = bf16_para_f32(g_dst[lane + 64u]);

    const float c_sq = reduzir_soma_wave64(fmaf(c_bf0, c_bf0, c_bf1 * c_bf1));
    const float inv_rms = rsqrtf(c_sq * (1.0f / 128.0f) + 1e-6f);

    const float w_n0 = bf16_para_f32(w_norm_bf16[lane]);
    const float w_n1 = bf16_para_f32(w_norm_bf16[lane + 64u]);
    const float n0 = bf16_para_f32(f32_para_bf16_rne(c_bf0 * inv_rms)) * w_n0;
    const float n1 = bf16_para_f32(f32_para_bf16_rne(c_bf1 * inv_rms)) * w_n1;

    const uint16_t* row_qkvzba = qkvzba + uint64_t(tok) * kGdnQkvzba;
    const uint64_t z_base = 10240u + uint64_t(h) * 128u;
    const float z0 = bf16_para_f32(row_qkvzba[z_base + lane]);
    const float z1 = bf16_para_f32(row_qkvzba[z_base + lane + 64u]);
    const float g0 = bf16_para_f32(f32_para_bf16_rne(n0)) * (1.0f / (1.0f + expf(-z0)));
    const float g1 = bf16_para_f32(f32_para_bf16_rne(n1)) * (1.0f / (1.0f + expf(-z1)));
    g_dst[lane] = f32_para_bf16_rne(g0);
    g_dst[lane + 64u] = f32_para_bf16_rne(g1);
}

// 3d. Macro-Kernel GDN FUSED com Deferred Register-Replay (Zero-Snapshot, 0-ULP Bit-Exato, `B >= 4`):
//     Elimina `s_snaps` (3× escritas HBM3 em `T=4`) e a escrita especulativa `S_T` (`1×`), reduzindo o tráfego
//     de estado `S` de `7×` (5× forward + 2× rollback) para `2×` (1× leitura `S_base` + 1× escrita `S_comitado`
//     quando `n_rep > 0`, 0× rollback de `S`!), usando buffer ping-pong `gdn_replay_buf[2][n_vagas][T_cap][48][260]`
//     residente em L2 (`~1 KiB`/cabeça/token, alinhado a 16 B para `float4` coalescido).
// @llmdoc Ciclo 5A (ABI v7): replay rank-1 em registradores (`s_reg[i][m] *= dec; s_reg[i][m] = fmaf(kv, delta.m, s_reg[i][m])`)
//         100% bit-exato (0-ULP) frente ao estado pós-rollback de `s_snaps`, `0` barreiras extras, `0 ds_bpermute`,
//         `<= 128 VGPRs`, `0` spill, `0` corrida cross-CTA (ping-pong `b_cur = b_prev ^ 1`).
// @llmdoc Onda 4C GDN Deferred Register-Replay batched (`B >= 4`): pipeline 9-barreiras (`16 -> 9` em `T=4`),
//         calculando `conv1d[0..T-1]` em paralelo atrás do load NT de `s_reg[0..7]`, `lds_red_p`/`lds_red_c`
//         separados (`23,6 KiB <= 32 KiB`, `Occ=2`), `core[j-1]+RMSNorm+expf(z)` sobreposto a `lds_delta[j]`, 0-ULP!
__global__ __launch_bounds__(512, 2) void kernel_fn_gdn_passo_fundido_replay_batched_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint64_t* __restrict__ conv_ptrs,
    const uint16_t* __restrict__ w_conv,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ w_norm_bf16,
    const uint64_t* __restrict__ s_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dev_gdn_replay_n,
    const int32_t* __restrict__ dev_gdn_buf_idx,
    float* __restrict__ gdn_replay_buf_camada,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t gdn_conv_stride,
    uint32_t n_vagas,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T
) {
    if (blockIdx.x >= kGdnHv || blockIdx.y >= B) return;
    const uint32_t wg_id = blockIdx.y * kGdnHv + blockIdx.x;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, gridDim.y * kGdnHv);
    const uint32_t req = uint32_t(__builtin_amdgcn_readfirstlane(int(swz_id / kGdnHv)));
    const uint32_t h = uint32_t(__builtin_amdgcn_readfirstlane(int(swz_id - req * kGdnHv)));  // 0..47
    if (h >= kGdnHv || req >= B) return;

    const uint32_t hk = h / 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t dv_f4 = tid & 31u;  // 0..31 -> 128 floats coalescidos em 32 lanes
    const uint32_t k_grp = tid >> 5;   // 0..15 -> 16 grupos de 8 linhas em `dk` (= 128)
    const uint32_t dk_base = k_grp * 8u;

    const int32_t slot_raw = __builtin_amdgcn_readfirstlane(slot_ids[req]);
    const uint32_t slot_valido = (slot_raw >= 0 && uint32_t(slot_raw) < n_vagas) ? 1u : 0u;
    const uint32_t slot = slot_valido ? uint32_t(slot_raw) : 0u;
    const int32_t n_rep_raw = slot_valido ? __builtin_amdgcn_readfirstlane(dev_gdn_replay_n[slot]) : 0;
    const uint32_t n_rep = (n_rep_raw > 0)
        ? ((uint32_t(n_rep_raw) <= T_cap) ? uint32_t(n_rep_raw) : T_cap)
        : 0u;
    const uint32_t b_prev = slot_valido ? (uint32_t(__builtin_amdgcn_readfirstlane(dev_gdn_buf_idx[slot])) & 1u) : 0u;
    const uint32_t b_cur = b_prev ^ 1u;

    // 1. L2-before-NT: emite loads tiny (`a_log`, `dt_bias`, `w_norm`) ANTES dos 8 loads NT de `S`!
    uint16_t alog_bf = 0u;
    float dtb = 0.0f;
    if (wave_s == 4u && lane < 4u) {
        alog_bf = a_log_bf16[h];
        dtb = bf16_para_f32(dt_bias_bf16[h]);
    }
    uint16_t wn0_bf = 0u;
    uint16_t wn1_bf = 0u;
    if (wave_s == 2u) {
        wn0_bf = w_norm_bf16[lane];
        wn1_bf = w_norm_bf16[lane + 64u];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");

    // 2. Dispara os 8 loads NT de `S` (64 KiB/CTA) — latência ocultada pelo `conv1d` do 1º bloco de até 4 tokens!
    const PtrGlobal<F32x4> s_head_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<uintptr_t>(reinterpret_cast<float*>(s_ptrs[req]) + uint64_t(h) * 16384u)
    );
    const uint32_t s_lane_off = dk_base * 32u + dv_f4;

    F32x4 s_reg[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_reg[i] = carregar_f4_nt(s_head_f4 + s_lane_off + i * 32u);
    }
    __builtin_amdgcn_sched_barrier(0);

    // LDS total = 23.584 B <= 32 KiB (`Occ=2` garantido em 64 KiB/CU!).
    __shared__ alignas(16) float lds_q[4][128];
    __shared__ alignas(16) float lds_k[4][128];
    __shared__ float lds_v[4][128];
    __shared__ alignas(16) float lds_delta[128];
    __shared__ union {
        float f[16][132];
        float4 f4[16][33];
    } lds_red_p;
    __shared__ union {
        float f[16][132];
        float4 f4[16][33];
    } lds_red_c;
    __shared__ float lds_decay[4];
    __shared__ float lds_beta[4];

    const PtrGlobalConst<uint16_t> conv_slot =
        reinterpret_cast<PtrGlobalConst<uint16_t>>(uintptr_t(conv_ptrs[req]));
    const uint16_t* qkvzba_req = qkvzba + uint64_t(req) * T * kGdnQkvzba;
    uint16_t* gated_req = gated_out_bf16 + uint64_t(req) * T * kGdnZDim;
    const uint64_t base_cur_f4 =
        ((uint64_t(b_cur) * n_vagas + slot) * T_cap * kGdnHv + h) * kGdnReplayStrideF4;
    const uint64_t passo_tok_f4 = uint64_t(kGdnHv) * kGdnReplayStrideF4;
    const float w_n0 = (wave_s == 2u) ? bf16_para_f32(wn0_bf) : 0.0f;
    const float w_n1 = (wave_s == 2u) ? bf16_para_f32(wn1_bf) : 0.0f;
    const float neg_exp_alog = (wave_s == 4u && lane < 4u) ? -expf(bf16_para_f32(alog_bf)) : 0.0f;

    auto conv_bloco4_canal = [&](uint32_t c, uint32_t t0, uint32_t t_cnt, float (&out_t)[4]) {
        const uint64_t hist_off = uint64_t(c) * gdn_conv_stride;
        const uint16_t* q_col = qkvzba_req + c;
        const uint64_t w_pack = reinterpret_cast<const uint64_t*>(w_conv)[c];
        const float w0 = bf16_para_f32(uint16_t(w_pack));
        const float w1 = bf16_para_f32(uint16_t(w_pack >> 16));
        const float w2 = bf16_para_f32(uint16_t(w_pack >> 32));
        const float w3 = bf16_para_f32(uint16_t(w_pack >> 48));
        if (t0 == 0u) {
            const float h0 = bf16_para_f32(conv_slot[hist_off + 0u]);
            const float h1 = bf16_para_f32(conv_slot[hist_off + 1u]);
            const float h2 = bf16_para_f32(conv_slot[hist_off + 2u]);
            const float q0 = bf16_para_f32(q_col[0u]);
            const float q1 = (t_cnt > 1u) ? bf16_para_f32(q_col[1u * kGdnQkvzba]) : 0.0f;
            const float q2 = (t_cnt > 2u) ? bf16_para_f32(q_col[2u * kGdnQkvzba]) : 0.0f;
            const float q3 = (t_cnt > 3u) ? bf16_para_f32(q_col[3u * kGdnQkvzba]) : 0.0f;
            const float ys[4] = {
                fmaf(q0, w3, fmaf(h2, w2, fmaf(h1, w1, h0 * w0))),
                fmaf(q1, w3, fmaf(q0, w2, fmaf(h2, w1, h1 * w0))),
                fmaf(q2, w3, fmaf(q1, w2, fmaf(q0, w1, h2 * w0))),
                fmaf(q3, w3, fmaf(q2, w2, fmaf(q1, w1, q0 * w0)))
            };
            #pragma unroll
            for (uint32_t jj = 0u; jj < 4u; ++jj) {
                const float y = ys[jj];
                out_t[jj] = bf16_para_f32(f32_para_bf16_rne(y * (1.0f / (1.0f + expf(-y)))));
            }
        } else {
            #pragma unroll
            for (uint32_t jj = 0u; jj < 4u; ++jj) {
                const uint32_t j_abs = t0 + jj;
                if (jj < t_cnt) {
                    const float x0 = bf16_para_f32(q_col[uint64_t(j_abs - 3u) * kGdnQkvzba]);
                    const float x1 = bf16_para_f32(q_col[uint64_t(j_abs - 2u) * kGdnQkvzba]);
                    const float x2 = bf16_para_f32(q_col[uint64_t(j_abs - 1u) * kGdnQkvzba]);
                    const float x3 = bf16_para_f32(q_col[uint64_t(j_abs) * kGdnQkvzba]);
                    const float y = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
                    out_t[jj] = bf16_para_f32(f32_para_bf16_rne(y * (1.0f / (1.0f + expf(-y)))));
                } else {
                    out_t[jj] = 0.0f;
                }
            }
        }
    };

    auto preparar_bloco4 = [&](uint32_t t0, uint32_t t_cnt) {
        if (wave_s == 0u) {
            float qa[4], qb[4];
            conv_bloco4_canal(hk * 128u + lane, t0, t_cnt, qa);
            conv_bloco4_canal(hk * 128u + lane + 64u, t0, t_cnt, qb);
            #pragma unroll
            for (uint32_t jj = 0u; jj < 4u; ++jj) {
                if (jj < t_cnt) {
                    const float qs0 = reduzir_soma_wave64(qa[jj] * qa[jj]);
                    const float qs1 = reduzir_soma_wave64(qb[jj] * qb[jj]);
                    const float q_inv = rsqrtf(qs0 + qs1 + 1e-6f) * kInvSqrt128;
                    lds_q[jj][lane] = qa[jj] * q_inv;
                    lds_q[jj][lane + 64u] = qb[jj] * q_inv;
                }
            }
        } else if (wave_s == 1u) {
            float ka[4], kb[4];
            conv_bloco4_canal(2048u + hk * 128u + lane, t0, t_cnt, ka);
            conv_bloco4_canal(2048u + hk * 128u + lane + 64u, t0, t_cnt, kb);
            #pragma unroll
            for (uint32_t jj = 0u; jj < 4u; ++jj) {
                if (jj < t_cnt) {
                    const float ks0 = reduzir_soma_wave64(ka[jj] * ka[jj]);
                    const float ks1 = reduzir_soma_wave64(kb[jj] * kb[jj]);
                    const float k_inv = rsqrtf(ks0 + ks1 + 1e-6f);
                    lds_k[jj][lane] = ka[jj] * k_inv;
                    lds_k[jj][lane + 64u] = kb[jj] * k_inv;
                }
            }
        } else if (wave_s == 3u) {
            float va[4];
            conv_bloco4_canal(4096u + h * 128u + lane, t0, t_cnt, va);
            #pragma unroll
            for (uint32_t jj = 0u; jj < 4u; ++jj) {
                if (jj < t_cnt) lds_v[jj][lane] = va[jj];
            }
        } else if (wave_s == 5u) {
            float vb[4];
            conv_bloco4_canal(4096u + h * 128u + lane + 64u, t0, t_cnt, vb);
            #pragma unroll
            for (uint32_t jj = 0u; jj < 4u; ++jj) {
                if (jj < t_cnt) lds_v[jj][lane + 64u] = vb[jj];
            }
        } else if (wave_s == 4u && lane < t_cnt) {
            const uint16_t* row_q = qkvzba_req + uint64_t(t0 + lane) * kGdnQkvzba;
            const float b_raw = bf16_para_f32(row_q[16384u + h]);
            const float a_raw = bf16_para_f32(row_q[16432u + h]);
            const float x_sp = a_raw + dtb;
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            lds_decay[lane] = expf(neg_exp_alog * sp);
            lds_beta[lane] = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
        }
    };

    auto emitir_core_wave2 = [&](uint32_t j_out) {
        if (wave_s == 2u) {
            const uint16_t* z_ptr = qkvzba_req + uint64_t(j_out) * kGdnQkvzba + 10240u + uint64_t(h) * 128u;
            const uint16_t z0_raw = z_ptr[lane];
            const uint16_t z1_raw = z_ptr[lane + 64u];
            __builtin_amdgcn_sched_barrier(0);
            float core0 = 0.0f;
            float core1 = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < 16u; ++r) {
                core0 += lds_red_c.f[r][lane];
                core1 += lds_red_c.f[r][lane + 64u];
            }
            const float c_bf0 = bf16_para_f32(f32_para_bf16_rne(core0));
            const float c_bf1 = bf16_para_f32(f32_para_bf16_rne(core1));
            const float c_sq0 = reduzir_soma_wave64(c_bf0 * c_bf0);
            const float c_sq1 = reduzir_soma_wave64(c_bf1 * c_bf1);
            const float inv_rms = rsqrtf((c_sq0 + c_sq1) * (1.0f / 128.0f) + 1e-6f);
            const float n0 = bf16_para_f32(f32_para_bf16_rne(c_bf0 * inv_rms)) * w_n0;
            const float n1 = bf16_para_f32(f32_para_bf16_rne(c_bf1 * inv_rms)) * w_n1;
            const float z0 = bf16_para_f32(z0_raw);
            const float z1 = bf16_para_f32(z1_raw);
            const float g0 = bf16_para_f32(f32_para_bf16_rne(n0)) * (1.0f / (1.0f + expf(-z0)));
            const float g1 = bf16_para_f32(f32_para_bf16_rne(n1)) * (1.0f / (1.0f + expf(-z1)));
            uint16_t* out_ptr = gated_req + (uint64_t(j_out) * kGdnHv + h) * 128u;
            out_ptr[lane] = f32_para_bf16_rne(g0);
            out_ptr[lane + 64u] = f32_para_bf16_rne(g1);
        }
    };

    // 3. Oculta 100% da latência de `s_reg[0..7]` calculando o 1º bloco de até 4 tokens ANTES de consumir `s_reg`!
    const uint32_t t_cnt0 = (T < 4u) ? T : 4u;
    preparar_bloco4(0u, t_cnt0);

    // 4. Fase de Deferred Register-Replay (0 barreiras, 0 LDS, 0-ULP bit-exato frente ao estado pós-rollback).
    if (n_rep > 0u) {
        const uint64_t base_prev_f4 =
            ((uint64_t(b_prev) * n_vagas + slot) * T_cap * kGdnHv + h) * kGdnReplayStrideF4;
        const float4* __restrict__ rep_all_f4 = reinterpret_cast<const float4*>(gdn_replay_buf_camada);
        #pragma unroll 1
        for (uint32_t jr = 0u; jr < n_rep; ++jr) {
            const float4* rec_f4 = rep_all_f4 + base_prev_f4 + uint64_t(jr) * passo_tok_f4;
            const float dec_r = __uint_as_float(
                __builtin_amdgcn_readfirstlane(__float_as_uint(reinterpret_cast<const float*>(rec_f4)[0]))
            );
            const float4 delta_r = rec_f4[33u + dv_f4];
            const uint32_t k_f4_off = 1u + (k_grp << 1);
            const float4 kv0_r = rec_f4[k_f4_off];
            const float4 kv1_r = rec_f4[k_f4_off + 1u];
            const float kv_r[8] = {kv0_r.x, kv0_r.y, kv0_r.z, kv0_r.w, kv1_r.x, kv1_r.y, kv1_r.z, kv1_r.w};
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float kv = kv_r[i];
                s_reg[i][0] *= dec_r;
                s_reg[i][1] *= dec_r;
                s_reg[i][2] *= dec_r;
                s_reg[i][3] *= dec_r;
                s_reg[i][0] = fmaf(kv, delta_r.x, s_reg[i][0]);
                s_reg[i][1] = fmaf(kv, delta_r.y, s_reg[i][1]);
                s_reg[i][2] = fmaf(kv, delta_r.z, s_reg[i][2]);
                s_reg[i][3] = fmaf(kv, delta_r.w, s_reg[i][3]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            armazenar_f4_nt(s_head_f4 + s_lane_off + i * 32u, s_reg[i]);
        }
    }

    #pragma unroll 1
    for (uint32_t t0 = 0u; t0 < T; t0 += 4u) {
        const uint32_t t_cnt = ((T - t0) < 4u) ? (T - t0) : 4u;
        if (t0 > 0u) {
            __syncthreads();
            emitir_core_wave2(t0 - 1u);
            preparar_bloco4(t0, t_cnt);
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t jj = 0u; jj < t_cnt; ++jj) {
            const uint32_t j = t0 + jj;
            const float dec = lds_decay[jj];
            const float beta = lds_beta[jj];

            float4 pred_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4* k_f4 = reinterpret_cast<const float4*>(lds_k[jj] + dk_base);
            const float4 kv0 = k_f4[0];
            const float4 kv1 = k_f4[1];
            const float kv_loc[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float kv = kv_loc[i];
                s_reg[i][0] *= dec;
                s_reg[i][1] *= dec;
                s_reg[i][2] *= dec;
                s_reg[i][3] *= dec;
                pred_part.x = fmaf(kv, s_reg[i][0], pred_part.x);
                pred_part.y = fmaf(kv, s_reg[i][1], pred_part.y);
                pred_part.z = fmaf(kv, s_reg[i][2], pred_part.z);
                pred_part.w = fmaf(kv, s_reg[i][3], pred_part.w);
            }
            lds_red_p.f4[k_grp][dv_f4] = pred_part;
            __syncthreads();

            if (wave_s < 2u) {
                const uint32_t dv_c = (wave_s << 6) + lane;
                float pred = 0.0f;
                #pragma unroll 4
                for (uint32_t r = 0u; r < 16u; ++r) {
                    pred += lds_red_p.f[r][dv_c];
                }
                lds_delta[dv_c] = beta * (lds_v[jj][dv_c] - pred);
            } else if (jj > 0u) {
                emitir_core_wave2(j - 1u);
            }
            __syncthreads();

            if (slot_valido && j < T_cap) {
                float4* dst_f4 = reinterpret_cast<float4*>(gdn_replay_buf_camada) + base_cur_f4 + uint64_t(j) * passo_tok_f4;
                if (wave_s == 6u) {
                    if (lane < 32u) {
                        dst_f4[1u + lane] = reinterpret_cast<const float4*>(lds_k[jj])[lane];
                    } else {
                        const uint32_t l32 = lane - 32u;
                        dst_f4[33u + l32] = reinterpret_cast<const float4*>(lds_delta)[l32];
                    }
                } else if (wave_s == 7u && lane == 0u) {
                    dst_f4[0] = make_float4(dec, 0.0f, 0.0f, 0.0f);
                }
            }

            const float4 delta = reinterpret_cast<const float4*>(lds_delta)[dv_f4];
            const float4* q_f4 = reinterpret_cast<const float4*>(lds_q[jj] + dk_base);
            const float4 qv0 = q_f4[0];
            const float4 qv1 = q_f4[1];
            const float qv_loc[8] = {qv0.x, qv0.y, qv0.z, qv0.w, qv1.x, qv1.y, qv1.z, qv1.w};
            float4 core_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float kv = kv_loc[i];
                const float qv = qv_loc[i];
                s_reg[i][0] = fmaf(kv, delta.x, s_reg[i][0]);
                s_reg[i][1] = fmaf(kv, delta.y, s_reg[i][1]);
                s_reg[i][2] = fmaf(kv, delta.z, s_reg[i][2]);
                s_reg[i][3] = fmaf(kv, delta.w, s_reg[i][3]);
                core_part.x = fmaf(qv, s_reg[i][0], core_part.x);
                core_part.y = fmaf(qv, s_reg[i][1], core_part.y);
                core_part.z = fmaf(qv, s_reg[i][2], core_part.z);
                core_part.w = fmaf(qv, s_reg[i][3], core_part.w);
            }
            lds_red_c.f4[k_grp][dv_f4] = core_part;
        }
    }
    __syncthreads();
    if (T > 0u) emitir_core_wave2(T - 1u);
    // ZERO escrita final de `S_T`: `S_base` preserva o `S_comitado` e o próximo passo faz replay de `b_cur`!
}

// 3e. Macro-Kernel GDN FUSED `Split-DV` com Deferred Register-Replay (`SPLIT_DV = 6/3/2` para `B = 1/2/3`):
//     Cada CTA `sdv` aplica replay e grava `S_comitado` na sua fatia disjunta de `dv`, depois no laço especulativo
//     `sdv == 0` grava `(dec, k[0..127])` e todo `sdv` grava sua fatia disjunta de `delta` em `gdn_replay_buf[b_cur]`
//     — ZERO corrida cross-CTA (pois `b_cur = b_prev ^ 1` e fatias `delta` são disjuntas!), 0-ULP bit-exato!
// @llmdoc Ciclo 5A (ABI v7): `SPLIT_DV=6/3/2`, 0 `ds_bpermute`, `<= 128 VGPRs`, 0 spill, 0 escrita em `s_snaps` e `S_T`.
template <uint32_t SPLIT_DV>
__global__ __launch_bounds__((SPLIT_DV == 6u) ? 256 : 512, (SPLIT_DV == 6u) ? 4 : 2)
void kernel_fn_gdn_passo_fundido_replay_splitdv_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint64_t* __restrict__ conv_ptrs,
    const uint16_t* __restrict__ w_conv,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint64_t* __restrict__ s_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dev_gdn_replay_n,
    const int32_t* __restrict__ dev_gdn_buf_idx,
    float* __restrict__ gdn_replay_buf_camada,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t gdn_conv_stride,
    uint32_t n_vagas,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T
) {
    static_assert(SPLIT_DV == 6u || SPLIT_DV == 3u || SPLIT_DV == 2u, "SPLIT_DV deve ser 6, 3 ou 2");
    constexpr uint32_t BASE_F4 = 32u / SPLIT_DV;                       // 5, 10, 16
    constexpr uint32_t REM_F4 = 32u % SPLIT_DV;                        // 2, 2, 0
    constexpr uint32_t LANES_DV = (SPLIT_DV == 6u) ? 8u : 16u;         // 8, 16, 16
    constexpr uint32_t DV_STRIDE = LANES_DV * 4u;                      // 32, 64, 64 floats
    constexpr uint32_t DV_F4_STRIDE = LANES_DV + 1u;                   // 9, 17 (+4 bancos mod 32 por linha: 0 conflito!)
    constexpr uint32_t DV_STRIDE_PAD = DV_F4_STRIDE * 4u;              // 36, 68 floats
    constexpr uint32_t BLOCK_DIM = (SPLIT_DV == 6u) ? 256u : 512u;     // 256, 512, 512 (`K_PER_TH = 4` em todos!)
    constexpr uint32_t K_GRPS = BLOCK_DIM / LANES_DV;                  // 32, 32, 32
    constexpr uint32_t K_PER_TH = 128u / K_GRPS;                       // 4, 4, 4
    constexpr uint32_t RED_ROWS = BLOCK_DIM / 16u;                     // 16, 32, 32

    const uint32_t h = blockIdx.x;    // 0..47
    const uint32_t req = blockIdx.y;  // 0..B-1
    const uint32_t sdv = blockIdx.z;  // 0..SPLIT_DV-1
    if (h >= kGdnHv || req >= B || sdv >= SPLIT_DV) return;

    const uint32_t my_dv_f4 = BASE_F4 + ((sdv < REM_F4) ? 1u : 0u);
    const uint32_t dv_f4_base = sdv * BASE_F4 + ((sdv < REM_F4) ? sdv : REM_F4);
    const uint32_t my_dv_cnt = my_dv_f4 * 4u;
    const uint32_t dv_base = dv_f4_base * 4u;

    const uint32_t hk = h / 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t dv_f4 = tid & (LANES_DV - 1u);
    const uint32_t k_grp = tid / LANES_DV;
    const uint32_t dk_base = k_grp * K_PER_TH;
    const uint32_t row16 = tid >> 4;
    const bool dv_ativo = (dv_f4 < my_dv_f4);

    // Ciclo-2 Flash-Next: dispara `a_log`/`dt_bias` (L2) ANTES de `S`, escondendo `-expf(a_log)` atrás da leitura de `S`.
    uint16_t a_log_raw = 0u;
    uint16_t dtb_raw = 0u;
    if (wave_s == 3u && lane == 0u) {
        a_log_raw = a_log_bf16[h];
        dtb_raw = dt_bias_bf16[h];
    }
    asm volatile("" ::: "memory");

    const int32_t slot_raw = __builtin_amdgcn_readfirstlane(slot_ids[req]);
    const uint32_t slot_valido = (slot_raw >= 0 && uint32_t(slot_raw) < n_vagas) ? 1u : 0u;
    const uint32_t slot = slot_valido ? uint32_t(slot_raw) : 0u;
    const int32_t n_rep_raw = slot_valido ? __builtin_amdgcn_readfirstlane(dev_gdn_replay_n[slot]) : 0;
    const uint32_t n_rep = (n_rep_raw > 0)
        ? ((uint32_t(n_rep_raw) <= T_cap) ? uint32_t(n_rep_raw) : T_cap)
        : 0u;
    const uint32_t b_prev = slot_valido ? (uint32_t(__builtin_amdgcn_readfirstlane(dev_gdn_buf_idx[slot])) & 1u) : 0u;
    const uint32_t b_cur = b_prev ^ 1u;

    const PtrGlobal<F32x4> s_row_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<uintptr_t>(reinterpret_cast<float*>(s_ptrs[req]) + uint64_t(h) * 16384u)
    ) + uint64_t(dk_base) * 32u + dv_f4_base + dv_f4;

    F32x4 s_reg[K_PER_TH];
    #pragma unroll
    for (uint32_t i = 0u; i < K_PER_TH; ++i) {
        s_reg[i] = dv_ativo ? carregar_f4_global(s_row_f4 + i * 32u) : F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    float neg_exp_alog = 0.0f;
    float dtb = 0.0f;
    if (wave_s == 3u && lane == 0u) {
        neg_exp_alog = -expf(bf16_para_f32(a_log_raw));
        dtb = bf16_para_f32(dtb_raw);
    }

    // Fase de Deferred Register-Replay na fatia disjunta `dv_f4_base + dv_f4` (0 barreiras, 0-ULP bit-exato!).
    if (n_rep > 0u && dv_ativo) {
        const uint64_t base_prev_f4 =
            ((uint64_t(b_prev) * n_vagas + slot) * T_cap * kGdnHv + h) * kGdnReplayStrideF4;
        const uint64_t passo_tok_f4 = uint64_t(kGdnHv) * kGdnReplayStrideF4;
        const float4* __restrict__ rep_all_f4 = reinterpret_cast<const float4*>(gdn_replay_buf_camada);
        #pragma unroll 1
        for (uint32_t jr = 0u; jr < n_rep; ++jr) {
            const float4* rec_f4 = rep_all_f4 + base_prev_f4 + uint64_t(jr) * passo_tok_f4;
            const float dec_r = __uint_as_float(
                __builtin_amdgcn_readfirstlane(__float_as_uint(reinterpret_cast<const float*>(rec_f4)[0]))
            );
            const float4 delta_r = rec_f4[33u + dv_f4_base + dv_f4];
            const float4 kv4_r = rec_f4[1u + k_grp];
            const float kv_r[4] = {kv4_r.x, kv4_r.y, kv4_r.z, kv4_r.w};
            #pragma unroll
            for (uint32_t i = 0u; i < K_PER_TH; ++i) {
                const float kv = kv_r[i];
                s_reg[i][0] *= dec_r;
                s_reg[i][1] *= dec_r;
                s_reg[i][2] *= dec_r;
                s_reg[i][3] *= dec_r;
                s_reg[i][0] = fmaf(kv, delta_r.x, s_reg[i][0]);
                s_reg[i][1] = fmaf(kv, delta_r.y, s_reg[i][1]);
                s_reg[i][2] = fmaf(kv, delta_r.z, s_reg[i][2]);
                s_reg[i][3] = fmaf(kv, delta_r.w, s_reg[i][3]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            armazenar_f4_global(s_row_f4 + i * 32u, s_reg[i]);
        }
    }

    __shared__ alignas(16) float lds_q[128];
    __shared__ alignas(16) float lds_k[128];
    __shared__ float lds_v[DV_STRIDE];
    __shared__ alignas(16) float lds_delta[DV_STRIDE];
    __shared__ union {
        float f[RED_ROWS][DV_STRIDE_PAD];
        float4 f4[RED_ROWS][DV_F4_STRIDE];
    } lds_red;
    __shared__ float lds_decay;
    __shared__ float lds_beta;

    const PtrGlobalConst<uint16_t> conv_slot =
        reinterpret_cast<PtrGlobalConst<uint16_t>>(uintptr_t(conv_ptrs[req]));
    const uint16_t* qkvzba_req = qkvzba + uint64_t(req) * T * kGdnQkvzba;
    uint16_t* gated_req = gated_out_bf16 + uint64_t(req) * T * kGdnZDim;
    const uint64_t base_cur_f4 =
        ((uint64_t(b_cur) * n_vagas + slot) * T_cap * kGdnHv + h) * kGdnReplayStrideF4;
    const uint64_t passo_tok_f4 = uint64_t(kGdnHv) * kGdnReplayStrideF4;

    // Pré-carrega janela deslizante `conv1d` 1× fora do laço `j` (waves 0..2 compartilham os mesmos 8 VGPRs!).
    GdnConvJanela cv0{}, cv1{};
    if (T > 0u) {
        if (wave_s == 0u) {
            cv0.carregar(conv_slot, w_conv, hk * 128u + lane, gdn_conv_stride);
            cv1.carregar(conv_slot, w_conv, hk * 128u + lane + 64u, gdn_conv_stride);
        } else if (wave_s == 1u) {
            cv0.carregar(conv_slot, w_conv, 2048u + hk * 128u + lane, gdn_conv_stride);
            cv1.carregar(conv_slot, w_conv, 2048u + hk * 128u + lane + 64u, gdn_conv_stride);
        } else if (wave_s == 2u && lane < my_dv_cnt) {
            cv0.carregar(conv_slot, w_conv, 4096u + h * 128u + dv_base + lane, gdn_conv_stride);
        }
    }

    const uint16_t* row_qkvzba = qkvzba_req;
    float4* dst_cur_f4 = reinterpret_cast<float4*>(gdn_replay_buf_camada) + base_cur_f4;

    #pragma unroll 1
    for (uint32_t j = 0u; j < T; ++j) {
        if (wave_s == 0u) {
            const float q0 = cv0.avancar(row_qkvzba[hk * 128u + lane]);
            const float q1 = cv1.avancar(row_qkvzba[hk * 128u + lane + 64u]);
            const float q_sq = reduzir_soma_wave64(fmaf(q0, q0, q1 * q1));
            const float q_inv = rsqrtf(q_sq + 1e-6f) * kInvSqrt128;
            lds_q[lane] = q0 * q_inv;
            lds_q[lane + 64u] = q1 * q_inv;
        } else if (wave_s == 1u) {
            const float k0 = cv0.avancar(row_qkvzba[2048u + hk * 128u + lane]);
            const float k1 = cv1.avancar(row_qkvzba[2048u + hk * 128u + lane + 64u]);
            const float k_sq = reduzir_soma_wave64(fmaf(k0, k0, k1 * k1));
            const float k_inv = rsqrtf(k_sq + 1e-6f);
            lds_k[lane] = k0 * k_inv;
            lds_k[lane + 64u] = k1 * k_inv;
        } else if (wave_s == 2u) {
            if (lane < my_dv_cnt) {
                lds_v[lane] = cv0.avancar(row_qkvzba[4096u + h * 128u + dv_base + lane]);
            }
        } else if (wave_s == 3u && lane == 0u) {
            const float b_raw = bf16_para_f32(row_qkvzba[16384u + h]);
            const float a_raw = bf16_para_f32(row_qkvzba[16432u + h]);
            const float x_sp = a_raw + dtb;
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            lds_decay = expf(neg_exp_alog * sp);
            lds_beta = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
        }
        __syncthreads();  // Barreira A

        const float dec = lds_decay;
        const float beta = lds_beta;

        float4 pred_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        {
            // Leitura vetorizada `ds_read_b128` (`K_PER_TH == 4`, alinhado a 16 B) — 4× menos instruções LDS.
            const float4 kv4 = reinterpret_cast<const float4*>(lds_k)[k_grp];
            const float kv_loc[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
            #pragma unroll
            for (uint32_t i = 0u; i < K_PER_TH; ++i) {
                const float kv = kv_loc[i];
                s_reg[i][0] *= dec;
                s_reg[i][1] *= dec;
                s_reg[i][2] *= dec;
                s_reg[i][3] *= dec;
                pred_part.x = fmaf(kv, s_reg[i][0], pred_part.x);
                pred_part.y = fmaf(kv, s_reg[i][1], pred_part.y);
                pred_part.z = fmaf(kv, s_reg[i][2], pred_part.z);
                pred_part.w = fmaf(kv, s_reg[i][3], pred_part.w);
            }
        }
        if constexpr (LANES_DV == 8u) {
            pred_part.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.x), 0x118, 0xF, 0xF, true));
            pred_part.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.y), 0x118, 0xF, 0xF, true));
            pred_part.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.z), 0x118, 0xF, 0xF, true));
            pred_part.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(pred_part.w), 0x118, 0xF, 0xF, true));
            if (((lane & 8u) != 0u) && dv_ativo) {
                lds_red.f4[row16][dv_f4] = pred_part;
            }
        } else {
            if (dv_ativo) {
                lds_red.f4[row16][dv_f4] = pred_part;
            }
        }
        __syncthreads();  // Barreira B

        if (wave_s == 0u && lane < my_dv_cnt) {
            float pred =
                ((lds_red.f[0][lane] + lds_red.f[1][lane]) + (lds_red.f[2][lane] + lds_red.f[3][lane])) +
                ((lds_red.f[4][lane] + lds_red.f[5][lane]) + (lds_red.f[6][lane] + lds_red.f[7][lane])) +
                ((lds_red.f[8][lane] + lds_red.f[9][lane]) + (lds_red.f[10][lane] + lds_red.f[11][lane])) +
                ((lds_red.f[12][lane] + lds_red.f[13][lane]) + (lds_red.f[14][lane] + lds_red.f[15][lane]));
            if constexpr (RED_ROWS == 32u) {
                pred +=
                    ((lds_red.f[16][lane] + lds_red.f[17][lane]) + (lds_red.f[18][lane] + lds_red.f[19][lane])) +
                    ((lds_red.f[20][lane] + lds_red.f[21][lane]) + (lds_red.f[22][lane] + lds_red.f[23][lane])) +
                    ((lds_red.f[24][lane] + lds_red.f[25][lane]) + (lds_red.f[26][lane] + lds_red.f[27][lane])) +
                    ((lds_red.f[28][lane] + lds_red.f[29][lane]) + (lds_red.f[30][lane] + lds_red.f[31][lane]));
            }
            lds_delta[lane] = beta * (lds_v[lane] - pred);
        }
        __syncthreads();  // Barreira C: `lds_k`, `lds_delta` e `dec` prontos!

        // Gravação ping-pong disjunta em `b_cur`: `sdv==0` grava `(dec, k[0..127])`, todo `sdv` grava sua fatia `delta`.
        if (slot_valido && j < T_cap) {
            if (sdv == 0u) {
                if (wave_s == 1u && lane < 32u) {
                    dst_cur_f4[1u + lane] = reinterpret_cast<const float4*>(lds_k)[lane];
                } else if (wave_s == 3u && lane == 0u) {
                    dst_cur_f4[0] = make_float4(dec, 0.0f, 0.0f, 0.0f);
                }
            }
            if (wave_s == 2u && lane < my_dv_f4) {
                dst_cur_f4[33u + dv_f4_base + lane] = reinterpret_cast<const float4*>(lds_delta)[lane];
            }
        }

        const float4 delta = dv_ativo ? reinterpret_cast<const float4*>(lds_delta)[dv_f4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 core_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        {
            const float4 kv4 = reinterpret_cast<const float4*>(lds_k)[k_grp];
            const float4 qv4 = reinterpret_cast<const float4*>(lds_q)[k_grp];
            const float kv_loc[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
            const float qv_loc[4] = {qv4.x, qv4.y, qv4.z, qv4.w};
            #pragma unroll
            for (uint32_t i = 0u; i < K_PER_TH; ++i) {
                const float kv = kv_loc[i];
                const float qv = qv_loc[i];
                s_reg[i][0] = fmaf(kv, delta.x, s_reg[i][0]);
                s_reg[i][1] = fmaf(kv, delta.y, s_reg[i][1]);
                s_reg[i][2] = fmaf(kv, delta.z, s_reg[i][2]);
                s_reg[i][3] = fmaf(kv, delta.w, s_reg[i][3]);
                core_part.x = fmaf(qv, s_reg[i][0], core_part.x);
                core_part.y = fmaf(qv, s_reg[i][1], core_part.y);
                core_part.z = fmaf(qv, s_reg[i][2], core_part.z);
                core_part.w = fmaf(qv, s_reg[i][3], core_part.w);
            }
        }
        if constexpr (LANES_DV == 8u) {
            core_part.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.x), 0x118, 0xF, 0xF, true));
            core_part.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.y), 0x118, 0xF, 0xF, true));
            core_part.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.z), 0x118, 0xF, 0xF, true));
            core_part.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(core_part.w), 0x118, 0xF, 0xF, true));
            if (((lane & 8u) != 0u) && dv_ativo) {
                lds_red.f4[row16][dv_f4] = core_part;
            }
        } else {
            if (dv_ativo) {
                lds_red.f4[row16][dv_f4] = core_part;
            }
        }
        __syncthreads();  // Barreira D

        if (wave_s == 0u && lane < my_dv_cnt) {
            float core =
                ((lds_red.f[0][lane] + lds_red.f[1][lane]) + (lds_red.f[2][lane] + lds_red.f[3][lane])) +
                ((lds_red.f[4][lane] + lds_red.f[5][lane]) + (lds_red.f[6][lane] + lds_red.f[7][lane])) +
                ((lds_red.f[8][lane] + lds_red.f[9][lane]) + (lds_red.f[10][lane] + lds_red.f[11][lane])) +
                ((lds_red.f[12][lane] + lds_red.f[13][lane]) + (lds_red.f[14][lane] + lds_red.f[15][lane]));
            if constexpr (RED_ROWS == 32u) {
                core +=
                    ((lds_red.f[16][lane] + lds_red.f[17][lane]) + (lds_red.f[18][lane] + lds_red.f[19][lane])) +
                    ((lds_red.f[20][lane] + lds_red.f[21][lane]) + (lds_red.f[22][lane] + lds_red.f[23][lane])) +
                    ((lds_red.f[24][lane] + lds_red.f[25][lane]) + (lds_red.f[26][lane] + lds_red.f[27][lane])) +
                    ((lds_red.f[28][lane] + lds_red.f[29][lane]) + (lds_red.f[30][lane] + lds_red.f[31][lane]));
            }
            gated_req[(uint64_t(j) * kGdnHv + h) * 128u + dv_base + lane] = f32_para_bf16_rne(core);
        }
        row_qkvzba += kGdnQkvzba;
        dst_cur_f4 += passo_tok_f4;
    }
    // ZERO escrita final de `S_T`.
}

// 3f. Flush sob demanda do Deferred Register-Replay para uma lista de slots (`Grid = (48, n_camadas, n_slots)`, `Block = 512`):
//     Aplica os `n_rep` passos pendentes em `S_base` com 0-ULP bit-exato para slots com `dev_gdn_replay_n[slot] > 0`.
// @llmdoc Ciclo 5A (ABI v7): garante consistência de `replayssm.ckpt` em HBM3 antes de Tier-2 RAM, prefill incremental,
//         evicção, troca de regime ou debug/auditoria. No-op imediato (`return`) para slots com `n_rep <= 0`.
__global__ __launch_bounds__(512, 2) void kernel_fn_gdn_commit_replay_aplicar(
    const uint64_t* __restrict__ gdn_s_base_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dev_gdn_replay_n,
    const int32_t* __restrict__ dev_gdn_buf_idx,
    const float* __restrict__ gdn_replay_buf_all,
    uint32_t n_camadas_gdn,
    uint32_t n_vagas,
    uint32_t T_cap,
    uint32_t n_slots
) {
    const uint32_t h = blockIdx.x;
    const uint32_t camada = blockIdx.y;
    const uint32_t idx_s = blockIdx.z;
    if (h >= kGdnHv || camada >= n_camadas_gdn || idx_s >= n_slots) return;

    const int32_t slot_raw = __builtin_amdgcn_readfirstlane(slot_ids[idx_s]);
    if (slot_raw < 0 || uint32_t(slot_raw) >= n_vagas) return;
    const uint32_t slot = uint32_t(slot_raw);

    const int32_t n_rep_raw = __builtin_amdgcn_readfirstlane(dev_gdn_replay_n[slot]);
    if (n_rep_raw <= 0) return;
    const uint32_t n_rep = (uint32_t(n_rep_raw) <= T_cap) ? uint32_t(n_rep_raw) : T_cap;
    const uint32_t b_prev = uint32_t(__builtin_amdgcn_readfirstlane(dev_gdn_buf_idx[slot])) & 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t dv_f4 = tid & 31u;
    const uint32_t k_grp = tid >> 5;
    const uint32_t dk_base = k_grp * 8u;
    const uint32_t s_lane_off = dk_base * 32u + dv_f4;

    const PtrGlobal<F32x4> s_head_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<uintptr_t>(
            reinterpret_cast<float*>(gdn_s_base_ptrs[uint64_t(camada) * n_vagas + slot]) + uint64_t(h) * 16384u
        )
    );

    F32x4 s_reg[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_reg[i] = carregar_f4_nt(s_head_f4 + s_lane_off + i * 32u);
    }

    const uint64_t camada_stride_f4 = 2ull * uint64_t(n_vagas) * T_cap * kGdnHv * kGdnReplayStrideF4;
    const uint64_t base_prev_f4 =
        uint64_t(camada) * camada_stride_f4 +
        ((uint64_t(b_prev) * n_vagas + slot) * T_cap * kGdnHv + h) * kGdnReplayStrideF4;
    const uint64_t passo_tok_f4 = uint64_t(kGdnHv) * kGdnReplayStrideF4;
    const float4* __restrict__ rep_all_f4 = reinterpret_cast<const float4*>(gdn_replay_buf_all);

    #pragma unroll 1
    for (uint32_t jr = 0u; jr < n_rep; ++jr) {
        const float4* rec_f4 = rep_all_f4 + base_prev_f4 + uint64_t(jr) * passo_tok_f4;
        const float dec_r = __uint_as_float(
            __builtin_amdgcn_readfirstlane(__float_as_uint(reinterpret_cast<const float*>(rec_f4)[0]))
        );
        const float4 delta_r = rec_f4[33u + dv_f4];
        const uint32_t k_f4_off = 1u + (k_grp << 1);
        const float4 kv0_r = rec_f4[k_f4_off];
        const float4 kv1_r = rec_f4[k_f4_off + 1u];
        const float kv_r[8] = {kv0_r.x, kv0_r.y, kv0_r.z, kv0_r.w, kv1_r.x, kv1_r.y, kv1_r.z, kv1_r.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float kv = kv_r[i];
            s_reg[i][0] *= dec_r;
            s_reg[i][1] *= dec_r;
            s_reg[i][2] *= dec_r;
            s_reg[i][3] *= dec_r;
            s_reg[i][0] = fmaf(kv, delta_r.x, s_reg[i][0]);
            s_reg[i][1] = fmaf(kv, delta_r.y, s_reg[i][1]);
            s_reg[i][2] = fmaf(kv, delta_r.z, s_reg[i][2]);
            s_reg[i][3] = fmaf(kv, delta_r.w, s_reg[i][3]);
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        armazenar_f4_nt(s_head_f4 + s_lane_off + i * 32u, s_reg[i]);
    }
}

// 3g. Zera `dev_gdn_replay_n[slot] = 0` após `kernel_fn_gdn_commit_replay_aplicar` (ordem total cross-CTA na stream).
// @llmdoc Ciclo 5A (ABI v7): `Grid = (1)`, `Block = 64`, 0 corrida com o kernel de replay anterior.
__global__ __launch_bounds__(64, 4) void kernel_fn_gdn_zerar_replay_slots(
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ dev_gdn_replay_n,
    uint32_t n_vagas,
    uint32_t n_slots
) {
    for (uint32_t idx = threadIdx.x; idx < n_slots; idx += 64u) {
        const int32_t slot = slot_ids[idx];
        if (slot >= 0 && uint32_t(slot) < n_vagas) {
            dev_gdn_replay_n[slot] = 0;
        }
    }
}

// 3h. Atualiza metadados ping-pong de replay GDN em GPU (`0` host sync, `0` rollback de `S`!):
//     `dev_gdn_replay_n[slot] = aceitos` e `dev_gdn_buf_idx[slot] ^= 1` para cada slot único válido no bucket.
// @llmdoc Ciclo 5A (ABI v7): `Grid = (1)`, `Block = 64` (`B <= 8`), imune a slots duplicados ou `slot < 0`.
__global__ __launch_bounds__(64, 4) void kernel_fn_marcar_gdn_replay_batched(
    const int32_t* __restrict__ aceitos_por_req,
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ dev_gdn_replay_n,
    int32_t* __restrict__ dev_gdn_buf_idx,
    uint32_t n_vagas,
    uint32_t B,
    uint32_t T
) {
    if (threadIdx.x != 0u) return;
    for (uint32_t req = 0u; req < B; ++req) {
        const int32_t slot = slot_ids[req];
        if (slot < 0 || uint32_t(slot) >= n_vagas) continue;
        bool duplicado = false;
        for (uint32_t prev = 0u; prev < req; ++prev) {
            if (slot_ids[prev] == slot) {
                duplicado = true;
                break;
            }
        }
        if (duplicado) continue;
        // Falha fail-loud do verificador (ex.: NaN/+Inf grava `num_aceitos == 0`): não marcar replay sujo (achado 7644a689 #5).
        const int32_t ac_raw = aceitos_por_req[req];
        if (ac_raw <= 0) continue;
        const uint32_t aceitos = clampear_aceitos_req(ac_raw, T);
        dev_gdn_replay_n[slot] = int32_t(aceitos);
        dev_gdn_buf_idx[slot] = (dev_gdn_buf_idx[slot] ^ 1) & 1;
    }
}

// =================================================================================================
// 4. QSA BATCHED MULTI-SLOT (`HQ=24, HKV=2, D=256, GQA 12:1, QKV=13312, IDX=640`, CUDAGraph-safe!)
// =================================================================================================

// 4a. Fusão QSA `norm_rope_scatter + pool_comp` batched multi-slot (`Grid = (B * T, 31)`, `Block = 256`, Occ=4).
//     job 0..23:  Q head 0..23 (`qkv + 6144 + h*256`) -> `q_rope_out[t, 24, 256]`
//     job 24..25: K head 0..1 (`qkv + 12288 + h*256`) -> `k_cache` + V (`12800 + h*256`) -> `v_cache`
//     job 26..29: Indexer Q head 0..3 -> `iq_rope_out[t, 4, 128]` (+ job 26 copia `idx_k` -> `raw_key_cache`)
//     job 30:     Pooling de chaves comprimidas QSA (0 data race cross-CTA: lê `idx_qk` direto para `p_m >= pos_ini`
//                 e anel `[n_slots_fis, 64, 128]` para `p_m < pos_ini`, disjunto de `(pos_ini + j_tok) & 63` com `T <= 32`).
template <bool CAUDA_POR_SLOT = false>
__global__ __launch_bounds__(256, 4) void kernel_fn_qsa_norm_rope_scatter_pool_lote_bf16(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ idx_qk,
    const uint16_t* __restrict__ w_q_norm,
    const uint16_t* __restrict__ w_k_norm,
    const uint16_t* __restrict__ w_iq_norm,
    const uint16_t* __restrict__ w_k_ln,
    const uint16_t* __restrict__ cos_cache,
    const uint16_t* __restrict__ sin_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    const int32_t* __restrict__ mrope_delta_por_req,
    uint16_t* __restrict__ q_rope_out,
    uint16_t* __restrict__ iq_rope_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ raw_key_cache,
    uint16_t* __restrict__ comp_key_cache,
    int32_t rope_desl,
    uint32_t max_rope_pos,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    const int32_t* __restrict__ slot_ids_por_req = nullptr,
    uint32_t n_slots_fis = 0u
) {
    const uint32_t t_glob = blockIdx.x;
    const uint32_t job = blockIdx.y;
    const uint32_t L = B * T;
    if (t_glob >= L || job >= 31u) return;

    const uint32_t req = t_glob / T;
    const uint32_t j_tok = t_glob - req * T;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    const int32_t pos_ini_s = pos_por_req[req];
    if (pos_ini_s < 0) return;
    int32_t s_id_cauda = 0;
    if constexpr (CAUDA_POR_SLOT) {
        s_id_cauda = (slot_ids_por_req != nullptr) ? slot_ids_por_req[req] : -2;
        if (s_id_cauda < -1 || (s_id_cauda >= 0 && uint32_t(s_id_cauda) >= n_slots_fis)) {
            if (job < 24u) {
                q_rope_out[(uint64_t(t_glob) * kQsaHq + job) * 256u + tid] = 0x7fc0u;
            } else if (job >= 26u && job < 30u && tid < 128u) {
                iq_rope_out[(uint64_t(t_glob) * 4u + (job - 26u)) * 128u + tid] = 0x7fc0u;
            }
            return;
        }
    }
    const uint32_t pos_ini = uint32_t(pos_ini_s);
    const int32_t desl_efetivo = rope_desl + (mrope_delta_por_req != nullptr ? mrope_delta_por_req[req] : 0);
    const int64_t* pags_req = paginas_por_req + uint64_t(req) * pag_stride;

    __shared__ float lds_s[4];
    __shared__ float lds_n[256];

    if (job == 30u) {
        const uint32_t g_ini = pos_ini >> 2;
        const uint32_t g_fim = (pos_ini + T) >> 2;
        const uint32_t g = g_ini + j_tok;
        if (g >= g_fim) return;

        const uint32_t p_log_comp = g >> 2;
        if (p_log_comp >= pag_stride) return;
        const uint64_t p_fis = uint64_t(pags_req[p_log_comp]);
        const uint32_t g_in_pag = g & 3u;
        const uint64_t slot0 = (p_fis << 4) + (uint64_t(g_in_pag) << 2);

        float pooled = 0.0f;
        if (tid < 128u) {
            float soma = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t p_m = (g << 2) + m;
                uint16_t rk;
                if (p_m < pos_ini) {
                    if constexpr (CAUDA_POR_SLOT) {
                        rk = (s_id_cauda >= 0)
                            ? raw_key_cache[((uint64_t(uint32_t(s_id_cauda)) << 6) + (p_m & 63u)) * 128u + tid]
                            : 0u;
                    } else {
                        rk = raw_key_cache[(slot0 + m) * 128u + tid];
                    }
                } else {
                    const uint32_t tok_m = req * T + (p_m - pos_ini);
                    rk = idx_qk[uint64_t(tok_m) * 640u + 512u + tid];
                }
                soma += bf16_para_f32(rk);
            }
            pooled = bf16_para_f32(f32_para_bf16_rne(soma * 0.25f));
        }
        const float sq = reduzir_soma_wave64(pooled * pooled);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();

        uint16_t nb = 0u;
        if (tid < 128u) {
            const float inv = rsqrtf((lds_s[0] + lds_s[1]) * (1.0f / 128.0f) + 1e-6f);
            nb = f32_para_bf16_rne(pooled * inv * (1.0f + bf16_para_f32(w_k_ln[tid])));
            lds_n[tid] = bf16_para_f32(nb);
        }
        __syncthreads();

        if (tid < 128u) {
            int32_t pos_comp_s = int32_t(g * 4u) + desl_efetivo;
            if (pos_comp_s < 0) pos_comp_s = 0;
            if (uint32_t(pos_comp_s) >= max_rope_pos) pos_comp_s = int32_t(max_rope_pos - 1u);
            const uint32_t pos_comp = uint32_t(pos_comp_s);
            const uint16_t* cos_row = cos_cache + uint64_t(pos_comp) * 32u;
            const uint16_t* sin_row = sin_cache + uint64_t(pos_comp) * 32u;

            uint16_t out_bf = nb;
            if (tid < 32u) {
                const float c = bf16_para_f32(cos_row[tid]);
                const float s = bf16_para_f32(sin_row[tid]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
            } else if (tid < 64u) {
                const uint32_t j = tid - 32u;
                const float c = bf16_para_f32(cos_row[j]);
                const float s = bf16_para_f32(sin_row[j]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
            }
            comp_key_cache[((p_fis << 2) + g_in_pag) * 128u + tid] = out_bf;
        }
        return;
    }

    const uint32_t pos = pos_ini + j_tok;
    int32_t pos_rope_s = int32_t(pos) + desl_efetivo;
    if (pos_rope_s < 0) pos_rope_s = 0;
    if (uint32_t(pos_rope_s) >= max_rope_pos) pos_rope_s = int32_t(max_rope_pos - 1u);
    const uint32_t pos_rope = uint32_t(pos_rope_s);

    const uint16_t* cos_row = cos_cache + uint64_t(pos_rope) * 32u;
    const uint16_t* sin_row = sin_cache + uint64_t(pos_rope) * 32u;

    if (job < 26u) {
        const bool eh_q = (job < 24u);
        const uint32_t h = eh_q ? job : (job - 24u);
        const uint16_t* src = eh_q
            ? (qkv + uint64_t(t_glob) * kQsaQkv + 6144u + uint64_t(h) * 256u)
            : (qkv + uint64_t(t_glob) * kQsaQkv + 12288u + uint64_t(h) * 256u);
        const uint16_t* w_n = eh_q ? w_q_norm : w_k_norm;

        const float xv = bf16_para_f32(src[tid]);
        const float sq = reduzir_soma_wave64(xv * xv);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();
        const float inv = rsqrtf((lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]) * (1.0f / 256.0f) + 1e-6f);
        const uint16_t nb = f32_para_bf16_rne(xv * inv * (1.0f + bf16_para_f32(w_n[tid])));
        lds_n[tid] = bf16_para_f32(nb);
        __syncthreads();

        uint16_t out_bf = nb;
        if (tid < 32u) {
            const float c = bf16_para_f32(cos_row[tid]);
            const float s = bf16_para_f32(sin_row[tid]);
            out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
        } else if (tid < 64u) {
            const uint32_t j = tid - 32u;
            const float c = bf16_para_f32(cos_row[j]);
            const float s = bf16_para_f32(sin_row[j]);
            out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
        }

        if (eh_q) {
            // A3: Q não depende de `block_table`; sempre grava `q_rope_out` antes de checar bounds de página para K/V.
            q_rope_out[(uint64_t(t_glob) * kQsaHq + h) * 256u + tid] = out_bf;
        } else {
            const uint32_t p_log = pos >> 4;
            if (p_log >= pag_stride) return;
            const uint64_t p_fis = uint64_t(pags_req[p_log]);
            const uint64_t slot_fis = (p_fis << 4) + (pos & 15u);
            k_cache[(slot_fis * kQsaHkv + h) * 256u + tid] = out_bf;
            const uint16_t* v_src = qkv + uint64_t(t_glob) * kQsaQkv + 12800u + uint64_t(h) * 256u;
            v_cache[(slot_fis * kQsaHkv + h) * 256u + tid] = v_src[tid];
        }
    } else {
        const uint32_t h = job - 26u;
        float xv = 0.0f;
        if (tid < 128u) {
            const uint16_t* src = idx_qk + uint64_t(t_glob) * 640u + uint64_t(h) * 128u;
            xv = bf16_para_f32(src[tid]);
        }
        const float sq = reduzir_soma_wave64(xv * xv);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();

        uint16_t nb = 0u;
        if (tid < 128u) {
            const float inv = rsqrtf((lds_s[0] + lds_s[1]) * (1.0f / 128.0f) + 1e-6f);
            nb = f32_para_bf16_rne(xv * inv * (1.0f + bf16_para_f32(w_iq_norm[tid])));
            lds_n[tid] = bf16_para_f32(nb);
        }
        __syncthreads();

        if (tid < 128u) {
            uint16_t out_bf = nb;
            if (tid < 32u) {
                const float c = bf16_para_f32(cos_row[tid]);
                const float s = bf16_para_f32(sin_row[tid]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
            } else if (tid < 64u) {
                const uint32_t j = tid - 32u;
                const float c = bf16_para_f32(cos_row[j]);
                const float s = bf16_para_f32(sin_row[j]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
            }
            iq_rope_out[(uint64_t(t_glob) * 4u + h) * 128u + tid] = out_bf;

            if (h == 0u) {
                if constexpr (CAUDA_POR_SLOT) {
                    const uint32_t p_log = pos >> 4;
                    if (p_log < pag_stride && s_id_cauda >= 0) {
                        raw_key_cache[((uint64_t(uint32_t(s_id_cauda)) << 6) + (pos & 63u)) * 128u + tid] =
                            idx_qk[uint64_t(t_glob) * 640u + 512u + tid];
                    }
                } else {
                    const uint32_t p_log = pos >> 4;
                    if (p_log < pag_stride) {
                        const uint64_t p_fis = uint64_t(pags_req[p_log]);
                        const uint64_t slot_fis = (p_fis << 4) + (pos & 15u);
                        raw_key_cache[slot_fis * 128u + tid] = idx_qk[uint64_t(t_glob) * 640u + 512u + tid];
                    }
                }
            }
        }
    }
}

// 4b. Indexer QSA scores batched multi-slot com reuso `T×` de `comp_cache` por requisição (`Grid = (1216/B, B)`,
//     `Block = 256`, Occ=4, `0 LDS`, `0 ds_bpermute`): `swizzle_xcd8_linear` + partição contígua de páginas por CTA
//     (100% coalescing em `pags_req` e `scores_out` sem false-sharing entre XCDs), 1 wave64 = 1 página lógica `p_log`
//     (4 grupos contíguos), 1 sub-wave16 = 1 grupo lido em `uint4` (`NT_COMP=true` via `carregar_u4_nt` no target para
//     não poluir L2/MALL; `NT_COMP=false` temporal no draft `rope_desl != 0` para reuso em MALL entre `draft_sync -> d2 -> d3`),
//     `T_CAP in {1, 4, 8}`, pré-soma algébrica `q_sum = (q0+q1+q2+q3)*kInvSqrt128` e redução DPP sub-wave16.
// @llmdoc Frente P2 QSA longo (`64k–135k`, `B=1..8`, `T=1/4/8`): saturação completa `Occ=4` (`1216` CTAs) com varredura
//         contígua por CTA + `swizzle_xcd8_linear`, cacheamento MALL no draft (`NT_COMP=false` quando `rope_desl != 0`),
//         especialização `T_CAP=1u` para `d2/d3`, preservando integralmente as guardas defensivas (`pos_ini_s < 0`,
//         `g_lim_pag = pag_stride << 2`, `p_log >= pag_stride`, `g >= g_stride` e corte causal `g >= max_g_q -> -INFINITY`),
//         `vgpr <= 128`, `0` spill, `0 private_seg` e `0 ds_bpermute`.
template <uint32_t T_CAP, bool NT_COMP = true>
__global__ __launch_bounds__(256, 4) void kernel_fn_qsa_indexer_scores_batched(
    const uint16_t* __restrict__ iq_rope,
    const uint16_t* __restrict__ comp_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ scores_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride
) {
    static_assert(T_CAP == 1u || T_CAP == 4u || T_CAP == 8u, "T_CAP deve ser 1, 4 ou 8");
    const uint32_t n_ctas_x = gridDim.x;
    const uint32_t wg_lin = blockIdx.y * n_ctas_x + blockIdx.x;
    const uint32_t total_ctas = n_ctas_x * B;
    if (wg_lin >= total_ctas) return;
    const uint32_t swz = swizzle_xcd8_linear(wg_lin, total_ctas);
    const uint32_t req = swz / n_ctas_x;
    const uint32_t cta_x = swz - req * n_ctas_x;
    if (req >= B) return;

    const int32_t pos_ini_s = pos_por_req[req];
    if (pos_ini_s < 0) return;
    const uint32_t pos_ini = uint32_t(pos_ini_s);
    const uint32_t g_lim_pag = pag_stride << 2;
    const uint32_t g_teto = (g_stride < g_lim_pag) ? g_stride : g_lim_pag;
    const uint32_t G_bruto = (pos_ini + T) >> 2;
    const uint32_t G = (G_bruto < g_teto) ? G_bruto : g_teto;
    if (G == 0u) return;

    const uint32_t n_pags = (G + 3u) >> 2;
    const int64_t* pags_req = paginas_por_req + uint64_t(req) * pag_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t sub = lane >> 4;     // 0..3 -> 4 grupos contíguos dentro da página lógica
    const uint32_t l16 = lane & 15u;    // 0..15 -> 8 dims contíguas (`uint4`)
    const uint32_t d_base = l16 << 3;   // 0, 8, ..., 120

    // Partição contígua equilibrada de páginas por CTA (máxima localidade em `pags_req` e `scores_out`).
    const uint32_t base_p = n_pags / n_ctas_x;
    const uint32_t rem_p = n_pags - base_p * n_ctas_x;
    const uint32_t p_cta_ini = cta_x * base_p + ((cta_x < rem_p) ? cta_x : rem_p);
    const uint32_t p_cta_fim = p_cta_ini + base_p + ((cta_x < rem_p) ? 1u : 0u);
    const uint32_t p_ini = p_cta_ini + wave_s;
    constexpr uint32_t p_step = 4u;
    if (p_ini >= p_cta_fim) return;

    auto carregar_comp_u4 = [](const uint4* ptr) -> uint4 {
        if constexpr (NT_COMP) {
            return carregar_u4_nt(ptr);
        } else {
            return *ptr;
        }
    };

    auto carregar_pag = [&](uint32_t p_log) -> uint4 {
        if (p_log >= pag_stride) return make_uint4(0u, 0u, 0u, 0u);
        const uint64_t p_fis = uint64_t(pags_req[p_log]);
        const uint64_t c_slot = (p_fis << 2) + sub;
        return carregar_comp_u4(reinterpret_cast<const uint4*>(comp_cache + c_slot * 128u + d_base));
    };

    const bool scores_alinhado16 =
        ((reinterpret_cast<uintptr_t>(scores_out) & 15u) == 0u) && ((g_stride & 3u) == 0u);

    for (uint32_t t_ini = 0u; t_ini < T; t_ini += T_CAP) {
        const uint32_t t_cnt = (T - t_ini < T_CAP) ? (T - t_ini) : T_CAP;
        float q_sum[T_CAP][8];
        uint32_t max_g_q[T_CAP];
        float* dst_j[T_CAP];

        #pragma unroll
        for (uint32_t j = 0u; j < T_CAP; ++j) {
            if (j < t_cnt) {
                const uint32_t j_tok = t_ini + j;
                const uint32_t q = req * T + j_tok;
                const uint16_t* iq_q = iq_rope + uint64_t(q) * 512u + d_base;
                const uint4 rq0 = *reinterpret_cast<const uint4*>(iq_q + 0u);
                const uint4 rq1 = *reinterpret_cast<const uint4*>(iq_q + 128u);
                const uint4 rq2 = *reinterpret_cast<const uint4*>(iq_q + 256u);
                const uint4 rq3 = *reinterpret_cast<const uint4*>(iq_q + 384u);
                const uint32_t a0[4] = {rq0.x, rq0.y, rq0.z, rq0.w};
                const uint32_t a1[4] = {rq1.x, rq1.y, rq1.z, rq1.w};
                const uint32_t a2[4] = {rq2.x, rq2.y, rq2.z, rq2.w};
                const uint32_t a3[4] = {rq3.x, rq3.y, rq3.z, rq3.w};
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const float s_lo =
                        (bf16_para_f32(uint16_t(a0[k])) + bf16_para_f32(uint16_t(a1[k]))) +
                        (bf16_para_f32(uint16_t(a2[k])) + bf16_para_f32(uint16_t(a3[k])));
                    const float s_hi =
                        (bf16_para_f32(uint16_t(a0[k] >> 16)) + bf16_para_f32(uint16_t(a1[k] >> 16))) +
                        (bf16_para_f32(uint16_t(a2[k] >> 16)) + bf16_para_f32(uint16_t(a3[k] >> 16)));
                    q_sum[j][2u * k + 0u] = s_lo * kInvSqrt128;
                    q_sum[j][2u * k + 1u] = s_hi * kInvSqrt128;
                }
                max_g_q[j] = (pos_ini + j_tok + 1u) >> 2;
                dst_j[j] = scores_out + uint64_t(q) * g_stride;
            } else {
                #pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) q_sum[j][d] = 0.0f;
                max_g_q[j] = 0u;
                dst_j[j] = nullptr;
            }
        }

        const uint32_t max_g_min = (pos_ini + t_ini + 1u) >> 2;
        const uint32_t g_int = (G < max_g_min) ? G : max_g_min;
        const uint32_t n_pags_int = scores_alinhado16 ? (g_int >> 2) : 0u;
        const uint32_t p_int_fim = (p_cta_fim < n_pags_int) ? p_cta_fim : n_pags_int;

        auto processar_pag_int = [&](uint32_t p_log, uint4 c_val) {
            const uint32_t g_pag0 = p_log << 2;
            const uint32_t ac[4] = {c_val.x, c_val.y, c_val.z, c_val.w};
            float cf[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                cf[2u * k + 0u] = bf16_para_f32(uint16_t(ac[k]));
                cf[2u * k + 1u] = bf16_para_f32(uint16_t(ac[k] >> 16));
            }
            if (t_cnt == T_CAP) {
                #pragma unroll
                for (uint32_t j = 0u; j < T_CAP; ++j) {
                    float acc = q_sum[j][0] * cf[0];
                    #pragma unroll
                    for (uint32_t d = 1u; d < 8u; ++d) {
                        acc = fmaf(q_sum[j][d], cf[d], acc);
                    }
                    acc = reduzir_soma_subwave16(acc);
                    const float s0 = ler_lane_f32(acc, 0);
                    const float s1 = ler_lane_f32(acc, 16);
                    const float s2 = ler_lane_f32(acc, 32);
                    const float s3 = ler_lane_f32(acc, 48);
                    if (lane == 0u) {
                        *reinterpret_cast<float4*>(dst_j[j] + g_pag0) = make_float4(s0, s1, s2, s3);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < T_CAP; ++j) {
                    if (j < t_cnt) {
                        float acc = q_sum[j][0] * cf[0];
                        #pragma unroll
                        for (uint32_t d = 1u; d < 8u; ++d) {
                            acc = fmaf(q_sum[j][d], cf[d], acc);
                        }
                        acc = reduzir_soma_subwave16(acc);
                        const float s0 = ler_lane_f32(acc, 0);
                        const float s1 = ler_lane_f32(acc, 16);
                        const float s2 = ler_lane_f32(acc, 32);
                        const float s3 = ler_lane_f32(acc, 48);
                        if (lane == 0u) {
                            *reinterpret_cast<float4*>(dst_j[j] + g_pag0) = make_float4(s0, s1, s2, s3);
                        }
                    }
                }
            }
        };

        // Laço principal interior contíguo (`p_log < p_int_fim`): 2 páginas contíguas em voo por iteração
        // (coalescing máximo em `pags_req` e `scores_out`, 0 branch de alinhamento/cauda/causalidade).
        uint32_t p_log = p_ini;
        #pragma unroll 1
        for (; p_log + p_step < p_int_fim; p_log += (p_step << 1)) {
            const uint32_t p1 = p_log + p_step;
            const uint64_t pf0 = uint64_t(pags_req[p_log]);
            const uint64_t pf1 = uint64_t(pags_req[p1]);
            const uint4 c0 = carregar_comp_u4(reinterpret_cast<const uint4*>(comp_cache + ((pf0 << 2) + sub) * 128u + d_base));
            const uint4 c1 = carregar_comp_u4(reinterpret_cast<const uint4*>(comp_cache + ((pf1 << 2) + sub) * 128u + d_base));
            processar_pag_int(p_log, c0);
            processar_pag_int(p1, c1);
        }
        if (p_log < p_int_fim) {
            const uint64_t pf0 = uint64_t(pags_req[p_log]);
            const uint4 c0 = carregar_comp_u4(reinterpret_cast<const uint4*>(comp_cache + ((pf0 << 2) + sub) * 128u + d_base));
            processar_pag_int(p_log, c0);
            p_log += p_step;
        }

        if (p_log < p_cta_fim) {
            uint4 c_cur = carregar_pag(p_log);
            #pragma unroll 1
            for (; p_log < p_cta_fim; p_log += p_step) {
                const uint32_t p_nxt = p_log + p_step;
                uint4 c_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (p_nxt < p_cta_fim) {
                    c_nxt = carregar_pag(p_nxt);
                }

                const uint32_t g_pag0 = p_log << 2;
                const uint32_t g = g_pag0 + sub;
                const bool pag_cheia_vec = scores_alinhado16 && (g_pag0 + 3u < G) && (g_pag0 + 3u < g_stride);
                if (g < G) {
                    if (g >= g_stride) {
                        c_cur = c_nxt;
                        continue;
                    }
                    const bool pag_ok = (p_log < pag_stride);
                    const uint32_t ac[4] = {c_cur.x, c_cur.y, c_cur.z, c_cur.w};
                    float cf[8];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        cf[2u * k + 0u] = bf16_para_f32(uint16_t(ac[k]));
                        cf[2u * k + 1u] = bf16_para_f32(uint16_t(ac[k] >> 16));
                    }

                    #pragma unroll
                    for (uint32_t j = 0u; j < T_CAP; ++j) {
                        if (j < t_cnt) {
                            float acc = q_sum[j][0] * cf[0];
                            #pragma unroll
                            for (uint32_t d = 1u; d < 8u; ++d) {
                                acc = fmaf(q_sum[j][d], cf[d], acc);
                            }
                            acc = reduzir_soma_subwave16(acc);
                            if (pag_cheia_vec) {
                                const float sc = (pag_ok && g < max_g_q[j]) ? acc : -INFINITY;
                                const float s0 = ler_lane_f32(sc, 0);
                                const float s1 = ler_lane_f32(sc, 16);
                                const float s2 = ler_lane_f32(sc, 32);
                                const float s3 = ler_lane_f32(sc, 48);
                                if (lane == 0u) {
                                    *reinterpret_cast<float4*>(dst_j[j] + g_pag0) = make_float4(s0, s1, s2, s3);
                                }
                            } else if (l16 == 0u) {
                                dst_j[j][g] = (pag_ok && g < max_g_q[j]) ? acc : -INFINITY;
                            }
                        }
                    }
                }
                c_cur = c_nxt;
            }
        }
    }
}

// 4b-2. QSA Indexer CoW-aware multi-slot (`B >= 2`, `T <= 4`, `L = B*T <= 32`, `Grid = (1216)`, `Block = 256`):
//       Carrega a soma das 4 cabeças `iq_rope` de todas as `L` queries em `s_qsum[32][128]` (`16 KiB` exatos em LDS,
//       `Occ=4`, `0 ds_bpermute`). Para cada página lógica `p_log`, testa se todas as requisições ativas apontam para a
//       mesma página física `pf0` (Fork H2H CoW); nesse caso, lê `comp_cache` UMA ÚNICA VEZ da HBM3 para todas as
//       `B * T` queries (até `8×` menos tráfego HBM3, `0-ULP` bit-exato frente a `kernel_fn_qsa_indexer_scores_batched`).
// @llmdoc Onda 2A Flash-Next (`B=4..8` longo `64k–262k`): `16 KiB` LDS, `<= 64` VGPRs, `0` spill, `0 ds_bpermute`,
//         `Occ=4`, `0-ULP` bit-idêntico a `kernel_fn_qsa_indexer_scores_batched`, 100% capturável em HIP Graph.
__global__ __launch_bounds__(256, 4) void kernel_fn_qsa_indexer_scores_cow_lote_bf16(
    const uint16_t* __restrict__ iq_rope,
    const uint16_t* __restrict__ comp_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ scores_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride
) {
    const uint32_t n_ctas = gridDim.x;
    const uint32_t cta_x = swizzle_xcd8_linear(blockIdx.x, n_ctas);
    const uint32_t L = B * T;
    if (B == 0u || B > kMaxBLote || T == 0u || T > 4u || L > 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t sub = lane >> 4;
    const uint32_t l16 = lane & 15u;
    const uint32_t d_base = l16 << 3;

    __shared__ float s_qsum[32][128];

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    const uint32_t g_lim_pag = pag_stride << 2;
    const uint32_t g_teto = (g_stride < g_lim_pag) ? g_stride : g_lim_pag;
    const bool scores_alinhado16 =
        ((reinterpret_cast<uintptr_t>(scores_out) & 15u) == 0u) && ((g_stride & 3u) == 0u);

    const uint32_t total_qblk = L << 4;
    for (uint32_t qb = tid; qb < total_qblk; qb += 256u) {
        const uint32_t q = qb >> 4;
        const uint32_t d0 = (qb & 15u) << 3;
        const uint16_t* iq_q = iq_rope + uint64_t(q) * 512u + d0;
        const uint4 rq0 = *reinterpret_cast<const uint4*>(iq_q + 0u);
        const uint4 rq1 = *reinterpret_cast<const uint4*>(iq_q + 128u);
        const uint4 rq2 = *reinterpret_cast<const uint4*>(iq_q + 256u);
        const uint4 rq3 = *reinterpret_cast<const uint4*>(iq_q + 384u);
        const uint32_t a0[4] = {rq0.x, rq0.y, rq0.z, rq0.w};
        const uint32_t a1[4] = {rq1.x, rq1.y, rq1.z, rq1.w};
        const uint32_t a2[4] = {rq2.x, rq2.y, rq2.z, rq2.w};
        const uint32_t a3[4] = {rq3.x, rq3.y, rq3.z, rq3.w};
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float s_lo =
                (bf16_para_f32(uint16_t(a0[k])) + bf16_para_f32(uint16_t(a1[k]))) +
                (bf16_para_f32(uint16_t(a2[k])) + bf16_para_f32(uint16_t(a3[k])));
            const float s_hi =
                (bf16_para_f32(uint16_t(a0[k] >> 16)) + bf16_para_f32(uint16_t(a1[k] >> 16))) +
                (bf16_para_f32(uint16_t(a2[k] >> 16)) + bf16_para_f32(uint16_t(a3[k] >> 16)));
            s_qsum[q][d0 + 2u * k + 0u] = s_lo * INV_SQRT_128;
            s_qsum[q][d0 + 2u * k + 1u] = s_hi * INV_SQRT_128;
        }
    }
    __syncthreads();

    uint32_t n_pags_max = 0u;
    uint32_t n_pags_int_min = 0xffffffffu;
    uint32_t ativo_mask = 0u;
    uint32_t r_prim_ativo = 0u;
    for (uint32_t r = 0u; r < B; ++r) {
        const int32_t pos_s = pos_por_req[r];
        if (pos_s < 0) continue;
        const uint32_t pos_u = uint32_t(pos_s);
        const uint32_t G_bruto = (pos_u + T) >> 2;
        const uint32_t G_r = (G_bruto < g_teto) ? G_bruto : g_teto;
        const uint32_t np = (G_r + 3u) >> 2;
        if (np == 0u) continue;
        if (ativo_mask == 0u) r_prim_ativo = r;
        ativo_mask |= (1u << r);
        if (np > n_pags_max) n_pags_max = np;
        const uint32_t max_g_min = (pos_u + 1u) >> 2;
        const uint32_t g_int = (G_r < max_g_min) ? G_r : max_g_min;
        const uint32_t npi = scores_alinhado16 ? (g_int >> 2) : 0u;
        if (npi < n_pags_int_min) n_pags_int_min = npi;
    }
    if (n_pags_max == 0u || ativo_mask == 0u) return;

    const uint32_t base_p = n_pags_max / n_ctas;
    const uint32_t rem_p = n_pags_max - base_p * n_ctas;
    const uint32_t p_cta_ini = cta_x * base_p + ((cta_x < rem_p) ? cta_x : rem_p);
    const uint32_t p_cta_fim = p_cta_ini + base_p + ((cta_x < rem_p) ? 1u : 0u);
    const uint32_t p_ini = p_cta_ini + wave_s;
    if (p_ini >= p_cta_fim) return;

    auto pontuar_q_int = [&](uint32_t q, uint32_t g_pag0, const float cf[8]) {
        const float4 q0 = *reinterpret_cast<const float4*>(&s_qsum[q][d_base + 0u]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_qsum[q][d_base + 4u]);
        float acc = q0.x * cf[0];
        acc = fmaf(q0.y, cf[1], acc);
        acc = fmaf(q0.z, cf[2], acc);
        acc = fmaf(q0.w, cf[3], acc);
        acc = fmaf(q1.x, cf[4], acc);
        acc = fmaf(q1.y, cf[5], acc);
        acc = fmaf(q1.z, cf[6], acc);
        acc = fmaf(q1.w, cf[7], acc);
        acc = reduzir_soma_subwave16(acc);
        const float s0 = ler_lane_f32(acc, 0);
        const float s1 = ler_lane_f32(acc, 16);
        const float s2 = ler_lane_f32(acc, 32);
        const float s3 = ler_lane_f32(acc, 48);
        if (lane == 0u) {
            *reinterpret_cast<float4*>(scores_out + uint64_t(q) * g_stride + g_pag0) = make_float4(s0, s1, s2, s3);
        }
    };

    auto desempacotar_cf = [](uint4 c_val, float cf[8]) {
        const uint32_t ac[4] = {c_val.x, c_val.y, c_val.z, c_val.w};
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            cf[2u * k + 0u] = bf16_para_f32(uint16_t(ac[k]));
            cf[2u * k + 1u] = bf16_para_f32(uint16_t(ac[k] >> 16));
        }
    };

    const bool todos_ativos = (ativo_mask == ((1u << B) - 1u));
    #pragma unroll 1
    for (uint32_t p_log = p_ini; p_log < p_cta_fim; p_log += 4u) {
        const uint32_t g_pag0 = p_log << 2;
        if (p_log < n_pags_int_min) {
            const uint64_t pf0 = uint64_t(paginas_por_req[uint64_t(r_prim_ativo) * pag_stride + p_log]);
            bool todas_iguais = true;
            for (uint32_t r = r_prim_ativo + 1u; r < B; ++r) {
                if (!todos_ativos && (((ativo_mask >> r) & 1u) == 0u)) continue;
                if (uint64_t(paginas_por_req[uint64_t(r) * pag_stride + p_log]) != pf0) {
                    todas_iguais = false;
                    break;
                }
            }
            if (todas_iguais) {
                const uint4 c0 = *reinterpret_cast<const uint4*>(
                    comp_cache + ((pf0 << 2) + sub) * 128u + d_base
                );
                uint4 c_pref = make_uint4(0u, 0u, 0u, 0u);
                bool tem_pref = false;
                uint32_t p_nxt = p_log + 4u;
                if (p_nxt < p_cta_fim && p_nxt < n_pags_int_min) {
                    const uint64_t pf_n = uint64_t(paginas_por_req[uint64_t(r_prim_ativo) * pag_stride + p_nxt]);
                    bool ig_n = true;
                    for (uint32_t r = r_prim_ativo + 1u; r < B; ++r) {
                        if (!todos_ativos && (((ativo_mask >> r) & 1u) == 0u)) continue;
                        if (uint64_t(paginas_por_req[uint64_t(r) * pag_stride + p_nxt]) != pf_n) {
                            ig_n = false;
                            break;
                        }
                    }
                    if (ig_n) {
                        c_pref = *reinterpret_cast<const uint4*>(
                            comp_cache + ((pf_n << 2) + sub) * 128u + d_base
                        );
                        tem_pref = true;
                    }
                }
                float cf[8];
                desempacotar_cf(c0, cf);
                if (todos_ativos) {
                    for (uint32_t q = 0u; q < L; ++q) {
                        pontuar_q_int(q, g_pag0, cf);
                    }
                } else {
                    for (uint32_t r = r_prim_ativo; r < B; ++r) {
                        if (((ativo_mask >> r) & 1u) == 0u) continue;
                        const uint32_t q_base = r * T;
                        for (uint32_t j = 0u; j < T; ++j) {
                            pontuar_q_int(q_base + j, g_pag0, cf);
                        }
                    }
                }
                if (tem_pref) {
                    desempacotar_cf(c_pref, cf);
                    const uint32_t g_pag1 = p_nxt << 2;
                    if (todos_ativos) {
                        for (uint32_t q = 0u; q < L; ++q) {
                            pontuar_q_int(q, g_pag1, cf);
                        }
                    } else {
                        for (uint32_t r = r_prim_ativo; r < B; ++r) {
                            if (((ativo_mask >> r) & 1u) == 0u) continue;
                            const uint32_t q_base = r * T;
                            for (uint32_t j = 0u; j < T; ++j) {
                                pontuar_q_int(q_base + j, g_pag1, cf);
                            }
                        }
                    }
                    p_log = p_nxt;
                }
                continue;
            }
        }

        if (todos_ativos && p_log < n_pags_int_min) {
            uint64_t pf_cur = uint64_t(paginas_por_req[p_log]);
            uint4 c_cur = *reinterpret_cast<const uint4*>(comp_cache + ((pf_cur << 2) + sub) * 128u + d_base);
            for (uint32_t r = 0u; r < B; ++r) {
                uint64_t pf_nxt = pf_cur;
                uint4 c_nxt = c_cur;
                if (r + 1u < B) {
                    pf_nxt = uint64_t(paginas_por_req[uint64_t(r + 1u) * pag_stride + p_log]);
                    if (pf_nxt != pf_cur) {
                        c_nxt = *reinterpret_cast<const uint4*>(comp_cache + ((pf_nxt << 2) + sub) * 128u + d_base);
                    }
                }
                float cf[8];
                desempacotar_cf(c_cur, cf);
                const uint32_t q_base = r * T;
                for (uint32_t j = 0u; j < T; ++j) {
                    pontuar_q_int(q_base + j, g_pag0, cf);
                }
                pf_cur = pf_nxt;
                c_cur = c_nxt;
            }
            continue;
        }

        uint64_t pf_prev = 0xffffffffffffffffull;
        float cf[8];
        for (uint32_t r = r_prim_ativo; r < B; ++r) {
            if (((ativo_mask >> r) & 1u) == 0u) continue;
            const uint32_t pos_u = uint32_t(pos_por_req[r]);
            const uint32_t G_bruto = (pos_u + T) >> 2;
            const uint32_t G_r = (G_bruto < g_teto) ? G_bruto : g_teto;
            const uint32_t np_r = (G_r + 3u) >> 2;
            if (p_log >= np_r) continue;
            const bool pag_ok = (p_log < pag_stride);
            const uint64_t pf_r = pag_ok ? uint64_t(paginas_por_req[uint64_t(r) * pag_stride + p_log]) : 0ull;
            if (!pag_ok) {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) cf[k] = 0.0f;
                pf_prev = 0xffffffffffffffffull;
            } else if (pf_r != pf_prev) {
                const uint4 cr = *reinterpret_cast<const uint4*>(
                    comp_cache + ((pf_r << 2) + sub) * 128u + d_base
                );
                desempacotar_cf(cr, cf);
                pf_prev = pf_r;
            }
            const uint32_t max_g_min = (pos_u + 1u) >> 2;
            const uint32_t g_int = (G_r < max_g_min) ? G_r : max_g_min;
            const uint32_t npi_r = scores_alinhado16 ? (g_int >> 2) : 0u;
            if (p_log < npi_r) {
                const uint32_t q_base = r * T;
                for (uint32_t j = 0u; j < T; ++j) {
                    pontuar_q_int(q_base + j, g_pag0, cf);
                }
            } else {
                const uint32_t g = g_pag0 + sub;
                const bool pag_cheia_vec = scores_alinhado16 && (g_pag0 + 3u < G_r) && (g_pag0 + 3u < g_stride);
                if (g < G_r && g < g_stride) {
                    for (uint32_t j = 0u; j < T; ++j) {
                        const uint32_t q = r * T + j;
                        const uint32_t max_g_q = (pos_u + j + 1u) >> 2;
                        const float4 q0 = *reinterpret_cast<const float4*>(&s_qsum[q][d_base + 0u]);
                        const float4 q1 = *reinterpret_cast<const float4*>(&s_qsum[q][d_base + 4u]);
                        float acc = q0.x * cf[0];
                        acc = fmaf(q0.y, cf[1], acc);
                        acc = fmaf(q0.z, cf[2], acc);
                        acc = fmaf(q0.w, cf[3], acc);
                        acc = fmaf(q1.x, cf[4], acc);
                        acc = fmaf(q1.y, cf[5], acc);
                        acc = fmaf(q1.z, cf[6], acc);
                        acc = fmaf(q1.w, cf[7], acc);
                        acc = reduzir_soma_subwave16(acc);
                        const float sc = (pag_ok && g < max_g_q) ? acc : -INFINITY;
                        if (pag_cheia_vec) {
                            const float s0 = ler_lane_f32(sc, 0);
                            const float s1 = ler_lane_f32(sc, 16);
                            const float s2 = ler_lane_f32(sc, 32);
                            const float s3 = ler_lane_f32(sc, 48);
                            if (lane == 0u) {
                                *reinterpret_cast<float4*>(scores_out + uint64_t(q) * g_stride + g_pag0) =
                                    make_float4(s0, s1, s2, s3);
                            }
                        } else if (l16 == 0u) {
                            scores_out[uint64_t(q) * g_stride + g] = sc;
                        }
                    }
                }
            }
        }
    }
}

// 4c. QSA Radix Top-512 batched multi-slot longo (`Grid = (B * T)`, `Block = 1024`, ~40 KiB LDS, `0 ds_bpermute`):
//     Ciclo 8A: para `G_efetivo <= 65.536` (`<= 262.144` tokens — cobre 100% de 64k–256k!), faz 1 ÚNICA passagem HBM3/L2
//     em burst paralelo de até `16× float4` (64 VGPRs, `0 spill`, `0 private_seg`), sobreposta ao zeramento de LDS;
//     Passes 2, 3 e Emissão rodam 100% em VGPRs (eliminando 100% do fallback 4-pass HBM3 mesmo em camadas/platôs
//     concentrados!), com coalescência de buckets quentes por wave (`acumular_hist4_wave`/`acumular_hist1_wave`),
//     `somar_prefixo_16_dpp` (1 `ds_read` + 4 DPP vs 8 stalls) e `emitir_todos_ge` após Passe 3 (metade das barreiras!).
//     Para `G_efetivo > 65.536` (ou desalinhado), preserva compactação ordenada em LDS (`kCandCap=4096`) + fallback geral.
// @llmdoc Ciclo 8A + Frente F5 (QSA longo `64k–150k+`): 1 passada HBM3 residente em VGPRs (`<=128` VGPRs, `0` spill,
//         `0 private_seg`, `0 ds_bpermute`) com paridade 100% bit-a-bit em ordem crescente de `g` (incluindo NaN/±0/±inf/empates).
__global__ __launch_bounds__(1024, 1) void kernel_fn_qsa_radix_top512_batched(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ pos_por_req,
    int64_t* __restrict__ top_g_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t q = blockIdx.x;
    const uint32_t L = B * T;
    if (q >= L || k_top == 0u) return;

    const uint32_t req = q / T;
    const uint32_t j_tok = q - req * T;
    const int32_t pos_ini_s = pos_por_req[req];
    const uint32_t pos_ini = (pos_ini_s > 0) ? uint32_t(pos_ini_s) : 0u;
    const uint32_t g_lim_pag = pag_stride << 2;
    const uint32_t g_teto = (g_stride < g_lim_pag) ? g_stride : g_lim_pag;
    const uint32_t G_bruto = (pos_ini_s < 0) ? 0u : ((pos_ini + T) >> 2);
    const uint32_t G = (G_bruto < g_teto) ? G_bruto : g_teto;
    const uint32_t max_g_valido = (pos_ini_s < 0) ? 0u : ((pos_ini + j_tok + 1u) >> 2);
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;

    int64_t* row_top = top_g_out + uint64_t(q) * k_top;
    if (G_efetivo <= k_top) {
        for (uint32_t i = tid; i < k_top; i += 1024u) {
            row_top[i] = (i < G_efetivo) ? int64_t(i) : int64_t(-1);
        }
        return;
    }

    const float* row_scores = scores_in + uint64_t(q) * g_stride;
    const bool alinhado16 = ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u);
    const uint32_t g_vec_lim = alinhado16 ? (G_efetivo & ~3u) : 0u;

    constexpr uint32_t kCandCap = 4096u;
    constexpr uint32_t kRegChunks = 16u;       // 16 * 4096 = 65.536 grupos (~262.144 tokens) em 1 passada HBM3!
    constexpr uint32_t kHistP1Stride = 2056u;  // +8 uint32 (+32 B = 8 bancos): 4 cópias em bancos disjuntos {0,8,16,24}
    __shared__ uint32_t hist[2048];
    __shared__ union {
        uint32_t p1_hist[4][kHistP1Stride];
        struct {
            uint32_t g[kCandCap];
            uint32_t k[kCandCap];
        } cand;
    } lds_u;
    uint32_t* const s_cand_g = lds_u.cand.g;
    uint32_t* const s_cand_k = lds_u.cand.k;
    uint32_t* const lds_hist = lds_u.p1_hist[wave_s & 3u];
    __shared__ uint32_t s_wave_tot[2][16];
    __shared__ uint32_t s_wave_eq[2][16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b_lo = (1023u - tid) << 1;
        const uint32_t c0 = hist[b_lo + 0u];
        const uint32_t c1 = hist[b_lo + 1u];
        const uint32_t soma2 = c0 + c1;

        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma2, lane);
        if (lane == 63u) s_wave_tot[0][wave_s] = scan_w;
        __syncthreads();

        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot[0], lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma2;

        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c1 >= k_alvo) {
                s_alvo_bucket = b_lo + 1u;
                s_alvo_antes = exc;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b_lo;
                s_alvo_antes = exc + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    // Caminho 1-pass HBM3 residente em VGPRs (`G_efetivo <= 65.536`, alinhado 16B):
    // Frente P2 QSA longo: elimina 100% do mux dinâmico `selecionar_rk` via despacho estático por bloco de 4 chunks,
    // funde `conv4_chave` no Passe 1 (sobrepondo cargas L2 com histograma), reutiliza 4 cópias LDS (`p1_hist[4][2056]`)
    // nos Passes 2 e 3 (4× menos contenção de banco) e compacta a Emissão para apenas 2 barreiras (ou 4 com empates)
    // com `gt_bits`/`eq_bits` em registradores (`<= 128` VGPRs, `0` spill, `0 private_seg`, `0 ds_bpermute`).
    if (alinhado16 && G_efetivo <= kRegChunks * 4096u) {
        const uint32_t n_full = G_efetivo >> 12;             // 0..16 chunks cheios de 4096 elementos
        const uint32_t n_chunks = (G_efetivo + 4095u) >> 12; // 1..16 chunks totais
        const bool tem_tail = (n_chunks > n_full);

        uint4 rk0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk3 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk5 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk6 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk7 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk9 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk10 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk11 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk12 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk13 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk14 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk15 = make_uint4(0u, 0u, 0u, 0u);

        auto conv4_chave = [](uint4 raw) -> uint4 {
            return make_uint4(
                uint_float_para_chave_radix_ord(raw.x),
                uint_float_para_chave_radix_ord(raw.y),
                uint_float_para_chave_radix_ord(raw.z),
                uint_float_para_chave_radix_ord(raw.w)
            );
        };

        auto aplicar_todos_full = [&](auto&& fn) {
            if (n_full > 0u) {
                fn(0u, rk0);
                if (1u < n_full) fn(1u, rk1);
                if (2u < n_full) fn(2u, rk2);
                if (3u < n_full) fn(3u, rk3);
                if (n_full > 4u) {
                    fn(4u, rk4);
                    if (5u < n_full) fn(5u, rk5);
                    if (6u < n_full) fn(6u, rk6);
                    if (7u < n_full) fn(7u, rk7);
                    if (n_full > 8u) {
                        fn(8u, rk8);
                        if (9u < n_full) fn(9u, rk9);
                        if (10u < n_full) fn(10u, rk10);
                        if (11u < n_full) fn(11u, rk11);
                        if (n_full > 12u) {
                            fn(12u, rk12);
                            if (13u < n_full) fn(13u, rk13);
                            if (14u < n_full) fn(14u, rk14);
                            if (15u < n_full) fn(15u, rk15);
                        }
                    }
                }
            }
        };

        // 1) Burst paralelo de todas as cargas `global_load_dwordx4` (até 16 em voo simultaneamente!)
        const float* base_t = row_scores + tid * 4u;
        aplicar_todos_full([&](uint32_t c_idx, uint4& rk) {
            rk = *reinterpret_cast<const uint4*>(base_t + c_idx * 4096u);
        });

        uint4 rk_tail = make_uint4(0u, 0u, 0u, 0u);
        if (tem_tail) {
            const uint32_t g0 = (n_full << 12) + tid * 4u;
            if (g0 + 3u < G_efetivo) {
                rk_tail = *reinterpret_cast<const uint4*>(row_scores + g0);
            } else {
                const uint32_t t0 = (g0 + 0u < G_efetivo) ? __float_as_uint(row_scores[g0 + 0u]) : 0u;
                const uint32_t t1 = (g0 + 1u < G_efetivo) ? __float_as_uint(row_scores[g0 + 1u]) : 0u;
                const uint32_t t2 = (g0 + 2u < G_efetivo) ? __float_as_uint(row_scores[g0 + 2u]) : 0u;
                rk_tail = make_uint4(t0, t1, t2, 0u);
            }
        }

        // Oculta o zeramento das 4 cópias de `p1_hist` + barreira atrás do burst HBM3/L2 em voo!
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            lds_u.p1_hist[c][tid] = 0u;
            lds_u.p1_hist[c][tid + 1024u] = 0u;
        }
        __syncthreads();

        // Passe 1 (bits 31..21) fundido com `conv4_chave`: zero `selecionar_rk`, inicia assim que `rk0` retorna!
        aplicar_todos_full([&](uint32_t, uint4& rk) {
            rk = conv4_chave(rk);
            acumular_hist4_wave(lds_hist, lane, rk.x >> 21, rk.y >> 21, rk.z >> 21, rk.w >> 21);
        });
        if (tem_tail) {
            const uint32_t g0 = (n_full << 12) + tid * 4u;
            const uint32_t k0 = (g0 + 0u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.x) : 0u;
            const uint32_t k1 = (g0 + 1u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.y) : 0u;
            const uint32_t k2 = (g0 + 2u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.z) : 0u;
            const uint32_t k3 = (g0 + 3u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.w) : 0u;
            rk_tail = make_uint4(k0, k1, k2, k3);
            acumular_hist1_wave(lds_hist, lane, k0 != 0u, k0 >> 21);
            acumular_hist1_wave(lds_hist, lane, k1 != 0u, k1 >> 21);
            acumular_hist1_wave(lds_hist, lane, k2 != 0u, k2 >> 21);
            acumular_hist1_wave(lds_hist, lane, k3 != 0u, k3 >> 21);
        }
        __syncthreads();
        hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                    lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
        hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                            lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
        __syncthreads();

        uint32_t prefixo = 0u;
        uint32_t k_restante = k_top;
        bool emitir_todos_ge = false;

        localizar_bucket_decrescente(k_restante);
        const uint32_t b1 = s_alvo_bucket;
        prefixo |= (b1 << 21);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        // Passe 2 (bits 20..10): 100% em VGPRs com 1 cópia `hist` quando `s_alvo_cnt <= 2048` (sem redução 4x!)
        if (!emitir_todos_ge) {
            const bool p2_1copia = (s_alvo_cnt <= 2048u);
            if (p2_1copia) {
                hist[tid] = 0u;
                hist[tid + 1024u] = 0u;
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    lds_u.p1_hist[c][tid] = 0u;
                    lds_u.p1_hist[c][tid + 1024u] = 0u;
                }
            }
            uint32_t* const p2_dst = p2_1copia ? hist : lds_hist;
            __syncthreads();
            auto p2_chunk = [&](uint32_t, const uint4& kv) {
                const bool m0 = ((kv.x >> 21) == b1);
                const bool m1 = ((kv.y >> 21) == b1);
                const bool m2 = ((kv.z >> 21) == b1);
                const bool m3 = ((kv.w >> 21) == b1);
                if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                    acumular_hist1_wave(p2_dst, lane, m0, (kv.x >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m1, (kv.y >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m2, (kv.z >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m3, (kv.w >> 10) & 0x7ffu);
                }
            };
            aplicar_todos_full(p2_chunk);
            if (tem_tail) p2_chunk(n_full, rk_tail);
            __syncthreads();
            if (!p2_1copia) {
                hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                            lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
                hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                                    lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
                __syncthreads();
            }
            localizar_bucket_decrescente(k_restante);
            prefixo |= (s_alvo_bucket << 10);
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        // Passe 3 (bits 9..0): 100% em VGPRs com 1 cópia `hist` quando `s_alvo_cnt <= 2048` (0 redução 4x!)
        if (!emitir_todos_ge) {
            const bool p3_1copia = (s_alvo_cnt <= 2048u);
            if (p3_1copia) {
                hist[tid] = 0u;
                hist[tid + 1024u] = 0u;
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    lds_u.p1_hist[c][tid] = 0u;
                }
                hist[tid + 1024u] = 0u;
            }
            uint32_t* const p3_dst = p3_1copia ? hist : lds_hist;
            __syncthreads();
            auto p3_chunk = [&](uint32_t, const uint4& kv) {
                const bool m0 = ((kv.x & 0xfffffc00u) == prefixo);
                const bool m1 = ((kv.y & 0xfffffc00u) == prefixo);
                const bool m2 = ((kv.z & 0xfffffc00u) == prefixo);
                const bool m3 = ((kv.w & 0xfffffc00u) == prefixo);
                if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                    acumular_hist1_wave(p3_dst, lane, m0, kv.x & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m1, kv.y & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m2, kv.z & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m3, kv.w & 0x3ffu);
                }
            };
            aplicar_todos_full(p3_chunk);
            if (tem_tail) p3_chunk(n_full, rk_tail);
            __syncthreads();
            if (!p3_1copia) {
                hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                            lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
                __syncthreads();
            }
            localizar_bucket_decrescente(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        // Emissão compacta (2 barreiras sem empates / 4 com empates vs 16–32 antes): ordem estritamente crescente de `g`!
        const uint32_t limiar = prefixo;
        const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
        uint32_t* const s_blk_cnt_en = &lds_u.p1_hist[0][0];
        uint32_t* const s_blk_cnt_eq = &lds_u.p1_hist[0][256];
        uint32_t* const s_scan4_en = &lds_u.p1_hist[0][512];
        uint32_t* const s_scan4_eq = &lds_u.p1_hist[0][528];

        auto ler_s4_pref = [](uint32_t blk64, uint32_t p1, uint32_t p2, uint32_t p3) -> uint32_t {
            const uint32_t lo = (blk64 == 1u) ? p1 : 0u;
            const uint32_t hi = (blk64 == 2u) ? p2 : p3;
            return (blk64 >= 2u) ? hi : lo;
        };

        auto escanear_256_exc = [&](uint32_t* arr, uint32_t* s4, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
            __syncthreads();
            const uint32_t n_slots = n_chunks << 4;
            if (tid < 256u) {
                const uint32_t v = (tid < n_slots) ? arr[tid] : 0u;
                const uint32_t sc = varredura_inclusiva_wave64_u32(v, lane);
                arr[tid] = sc - v;
                if (lane == 63u) s4[wave_s] = sc;
            }
            __syncthreads();
            const uint32_t a0 = s4[0];
            const uint32_t a1 = s4[1];
            const uint32_t a2 = s4[2];
            p1 = a0;
            p2 = a0 + a1;
            p3 = a0 + a1 + a2;
        };

        uint64_t gt_bits = 0ull;
        uint64_t eq_bits = 0ull;
        auto marcar_chunk_em = [&](uint32_t c_idx, const uint4& kv) {
            uint32_t m_gt = 0u;
            uint32_t m_eq = 0u;
            if (emitir_todos_ge) {
                if (kv.x >= limiar) m_gt |= 1u;
                if (kv.y >= limiar) m_gt |= 2u;
                if (kv.z >= limiar) m_gt |= 4u;
                if (kv.w >= limiar) m_gt |= 8u;
                gt_bits |= (uint64_t(m_gt) << (c_idx << 2));
                const uint32_t c_en = uint32_t(__popc(m_gt));
                const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
                if (lane == 63u) s_blk_cnt_en[(c_idx << 4) + wave_s] = w_en;
            } else {
                if (kv.x > limiar) m_gt |= 1u; else if (kv.x == limiar) m_eq |= 1u;
                if (kv.y > limiar) m_gt |= 2u; else if (kv.y == limiar) m_eq |= 2u;
                if (kv.z > limiar) m_gt |= 4u; else if (kv.z == limiar) m_eq |= 4u;
                if (kv.w > limiar) m_gt |= 8u; else if (kv.w == limiar) m_eq |= 8u;
                gt_bits |= (uint64_t(m_gt) << (c_idx << 2));
                eq_bits |= (uint64_t(m_eq) << (c_idx << 2));
                const uint32_t c_eq = uint32_t(__popc(m_eq));
                const uint32_t w_eq = (__ballot(c_eq > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_eq, lane) : 0u;
                if (lane == 63u) s_blk_cnt_eq[(c_idx << 4) + wave_s] = w_eq;
            }
        };
        aplicar_todos_full(marcar_chunk_em);
        if (tem_tail) marcar_chunk_em(n_full, rk_tail);

        if (!emitir_todos_ge) {
            uint32_t eq_p1 = 0u, eq_p2 = 0u, eq_p3 = 0u;
            escanear_256_exc(s_blk_cnt_eq, s_scan4_eq, eq_p1, eq_p2, eq_p3);
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                uint32_t m_en = uint32_t((gt_bits >> (c << 2)) & 0xfu);
                const uint32_t m_eq = uint32_t((eq_bits >> (c << 2)) & 0xfu);
                const uint32_t idx = (c << 4) + wave_s;
                const uint32_t off_eq_w = s_blk_cnt_eq[idx] + ler_s4_pref(idx >> 6, eq_p1, eq_p2, eq_p3);
                if (off_eq_w < cota_empate && __ballot(m_eq != 0u) != 0ull) {
                    const uint32_t c_eq = uint32_t(__popc(m_eq));
                    const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
                    uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        if ((m_eq >> e) & 1u) {
                            if (r_eq < cota_empate) m_en |= (1u << e);
                            ++r_eq;
                        }
                    }
                    gt_bits |= (uint64_t(m_en) << (c << 2));
                }
                const uint32_t c_en = uint32_t(__popc(m_en));
                const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
                if (lane == 63u) s_blk_cnt_en[idx] = w_en;
            }
        }

        uint32_t en_p1 = 0u, en_p2 = 0u, en_p3 = 0u;
        escanear_256_exc(s_blk_cnt_en, s_scan4_en, en_p1, en_p2, en_p3);
        if (__ballot(gt_bits != 0ull) != 0ull) {
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t m_en = uint32_t((gt_bits >> (c << 2)) & 0xfu);
                if (__ballot(m_en != 0u) == 0ull) continue;
                const uint32_t c_en = uint32_t(__popc(m_en));
                const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
                const uint32_t idx = (c << 4) + wave_s;
                const uint32_t off_en = s_blk_cnt_en[idx] + ler_s4_pref(idx >> 6, en_p1, en_p2, en_p3);
                if (m_en != 0u) {
                    const uint32_t g0 = (c << 12) + tid * 4u;
                    uint32_t pos = off_en + (scan_en - c_en);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        if (((m_en >> e) & 1u) && pos < k_top) {
                            row_top[pos] = int64_t(g0 + e);
                            ++pos;
                        }
                    }
                }
            }
        }
        return;
    }

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    // Caminho para contextos ultra-longos (`G_efetivo > 65.536`, > 262k tokens) ou ponteiro desalinhado (`!alinhado16`):
    // Passe 1 (bits 31..21) com 4 cópias em bancos disjuntos + `acumular_hist4_wave`.
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        lds_u.p1_hist[c][tid] = 0u;
        lds_u.p1_hist[c][tid + 1024u] = 0u;
    }
    __syncthreads();
    #pragma unroll 1
    for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
        const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
        acumular_hist4_wave(
            lds_hist, lane,
            float_para_chave_radix_ord(v.x) >> 21,
            float_para_chave_radix_ord(v.y) >> 21,
            float_para_chave_radix_ord(v.z) >> 21,
            float_para_chave_radix_ord(v.w) >> 21
        );
    }
    for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
        const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
        atomicAdd(&lds_hist[k >> 21], 1u);
    }
    __syncthreads();
    hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
    hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                        lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
    __syncthreads();
    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    const uint32_t antes1 = s_alvo_antes;
    const uint32_t cnt1 = s_alvo_cnt;
    prefixo |= (b1 << 21);
    k_restante -= antes1;
    if (cnt1 == k_restante) emitir_todos_ge = true;

    const uint64_t mask_lt = (lane == 0u) ? 0ull : ((1ull << lane) - 1ull);

    if (!emitir_todos_ge && (antes1 + cnt1 <= kCandCap)) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();

        uint32_t n_cand = 0u;
        uint32_t par_p2 = 0u;
        #pragma unroll 1
        for (uint32_t g_base = 0u; g_base < G_efetivo; g_base += 4096u) {
            const uint32_t g0 = g_base + tid * 4u;
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool ok[4] = {false, false, false, false};

            if (alinhado16 && g0 + 3u < G_efetivo) {
                const float4 v = *reinterpret_cast<const float4*>(row_scores + g0);
                ks[0] = float_para_chave_radix_ord(v.x);
                ks[1] = float_para_chave_radix_ord(v.y);
                ks[2] = float_para_chave_radix_ord(v.z);
                ks[3] = float_para_chave_radix_ord(v.w);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t top11 = ks[e] >> 21;
                    if (top11 >= b1) {
                        ok[e] = true;
                        if (top11 == b1) atomicAdd(&hist[(ks[e] >> 10) & 0x7ffu], 1u);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t g_e = g0 + e;
                    if (g_e < G_efetivo) {
                        ks[e] = float_para_chave_radix_ord(row_scores[g_e]);
                        const uint32_t top11 = ks[e] >> 21;
                        if (top11 >= b1) {
                            ok[e] = true;
                            if (top11 == b1) atomicAdd(&hist[(ks[e] >> 10) & 0x7ffu], 1u);
                        }
                    }
                }
            }

            const uint32_t c_thr = uint32_t(ok[0]) + uint32_t(ok[1]) + uint32_t(ok[2]) + uint32_t(ok[3]);
            const uint32_t scan_w = (__ballot(c_thr > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_thr, lane) : 0u;
            if (lane == 63u) s_wave_tot[par_p2][wave_s] = scan_w;
            __syncthreads();

            uint32_t off_w = 0u, blk_tot = 0u;
            somar_prefixo_16_dpp(s_wave_tot[par_p2], lane, wave_s, off_w, blk_tot);
            if (c_thr > 0u) {
                uint32_t pos = n_cand + off_w + (scan_w - c_thr);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if (ok[e] && pos < kCandCap) {
                        s_cand_g[pos] = g0 + e;
                        s_cand_k[pos] = ks[e];
                        ++pos;
                    }
                }
            }
            n_cand += blk_tot;
            par_p2 ^= 1u;
        }
        __syncthreads();

        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        if (!emitir_todos_ge) {
            hist[tid] = 0u;
            hist[tid + 1024u] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand; i += 1024u) {
                const uint32_t k = s_cand_k[i];
                if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
            }
            __syncthreads();
            localizar_bucket_decrescente(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        const uint32_t limiar = prefixo;
        const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
        uint32_t out_so_far = 0u;
        uint32_t eq_so_far = 0u;
        uint32_t par_em = 0u;

        for (uint32_t base = 0u; base < n_cand && out_so_far < k_top; base += 1024u) {
            const uint32_t i = base + tid;
            bool is_gt = false, is_eq = false;
            if (i < n_cand) {
                const uint32_t k = s_cand_k[i];
                if (emitir_todos_ge) {
                    is_gt = (k >= limiar);
                } else {
                    is_gt = (k > limiar);
                    is_eq = (k == limiar);
                }
            }
            uint32_t rank_eq = 0u, blk_eq_tot = 0u;
            if (!emitir_todos_ge && eq_so_far < cota_empate) {
                const uint64_t b_eq = __ballot(is_eq);
                const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt));
                const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
                if (lane == 0u) s_wave_eq[par_em][wave_s] = w_eq_tot;
                __syncthreads();
                uint32_t off_eq = 0u;
                somar_prefixo_16_dpp(s_wave_eq[par_em], lane, wave_s, off_eq, blk_eq_tot);
                rank_eq = eq_so_far + off_eq + w_eq_exc;
            }
            const bool entra = is_gt || (is_eq && (eq_so_far < cota_empate) && (rank_eq < cota_empate));
            const uint64_t b_en = __ballot(entra);
            const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt));
            const uint32_t w_en_tot = uint32_t(__popcll(b_en));
            if (lane == 0u) s_wave_tot[par_em][wave_s] = w_en_tot;
            __syncthreads();
            uint32_t off_en = 0u, blk_en_tot = 0u;
            somar_prefixo_16_dpp(s_wave_tot[par_em], lane, wave_s, off_en, blk_en_tot);
            if (entra) {
                const uint32_t pos = out_so_far + off_en + w_en_exc;
                if (pos < k_top) row_top[pos] = int64_t(s_cand_g[i]);
            }
            out_so_far += blk_en_tot;
            eq_so_far += blk_eq_tot;
            par_em ^= 1u;
        }
        return;
    }

    // Fallback geral (`G_efetivo > 65.536` ou `!alinhado16`, e `antes1 + cnt1 > 4096`): `float4` + `Block = 1024`.
    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
            const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
            const uint32_t k0 = float_para_chave_radix_ord(v.x);
            const uint32_t k1 = float_para_chave_radix_ord(v.y);
            const uint32_t k2 = float_para_chave_radix_ord(v.z);
            const uint32_t k3 = float_para_chave_radix_ord(v.w);
            acumular_hist1_wave(hist, lane, (k0 & 0xffe00000u) == prefixo, (k0 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k1 & 0xffe00000u) == prefixo, (k1 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k2 & 0xffe00000u) == prefixo, (k2 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k3 & 0xffe00000u) == prefixo, (k3 >> 10) & 0x7ffu);
        }
        for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if ((k & 0xffe00000u) == prefixo) atomicAdd(&hist[(k >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
            const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
            const uint32_t k0 = float_para_chave_radix_ord(v.x);
            const uint32_t k1 = float_para_chave_radix_ord(v.y);
            const uint32_t k2 = float_para_chave_radix_ord(v.z);
            const uint32_t k3 = float_para_chave_radix_ord(v.w);
            acumular_hist1_wave(hist, lane, (k0 & 0xfffffc00u) == prefixo, k0 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k1 & 0xfffffc00u) == prefixo, k1 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k2 & 0xfffffc00u) == prefixo, k2 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k3 & 0xfffffc00u) == prefixo, k3 & 0x3ffu);
        }
        for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t out_so_far = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t par_fb = 0u;

    for (uint32_t g_base = 0u; g_base < G_efetivo && out_so_far < k_top; g_base += 1024u) {
        const uint32_t g = g_base + tid;
        bool is_gt = false, is_eq = false;
        if (g < G_efetivo) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if (emitir_todos_ge) {
                is_gt = (k >= limiar);
            } else {
                is_gt = (k > limiar);
                is_eq = (k == limiar);
            }
        }
        uint32_t rank_eq = 0u, blk_eq_tot = 0u;
        if (!emitir_todos_ge && eq_so_far < cota_empate) {
            const uint64_t b_eq = __ballot(is_eq);
            const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt));
            const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
            if (lane == 0u) s_wave_eq[par_fb][wave_s] = w_eq_tot;
            __syncthreads();
            uint32_t off_eq = 0u;
            somar_prefixo_16_dpp(s_wave_eq[par_fb], lane, wave_s, off_eq, blk_eq_tot);
            rank_eq = eq_so_far + off_eq + w_eq_exc;
        }
        const bool entra = is_gt || (is_eq && (eq_so_far < cota_empate) && (rank_eq < cota_empate));
        const uint64_t b_en = __ballot(entra);
        const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt));
        const uint32_t w_en_tot = uint32_t(__popcll(b_en));
        if (lane == 0u) s_wave_tot[par_fb][wave_s] = w_en_tot;
        __syncthreads();
        uint32_t off_en = 0u, blk_en_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot[par_fb], lane, wave_s, off_en, blk_en_tot);
        if (entra) {
            const uint32_t pos = out_so_far + off_en + w_en_exc;
            if (pos < k_top) row_top[pos] = int64_t(g);
        }
        out_so_far += blk_en_tot;
        eq_so_far += blk_eq_tot;
        par_fb ^= 1u;
    }
}

// 4c-2. QSA Radix Top-512 Sharded 2-Estágios Zero-VRAM (`L >= 16`, `k_top <= 512`):
//       Reutiliza `tmp_o_scratch` (`L * 98.304 u32`, 12× acima dos `8.200 u32/q` exigidos) antes da Split-KV Fase 1.
//       Fase 1 (`Grid = (8, L)`, `Block = 512`, `256` CTAs = 84% da MI300X) seleciona o Top-`k_top` de cada fatia de
//       `G_efetivo / 8` grupos em 1 passada HBM3 e grava em L2 (`<= 1,05 MB`); Fase 2 (`Grid = (L)`, `Block = 1024`)
//       reduz os `<= 4.096` candidatos residentes em L2 com paridade 100% 0-ULP bit-exata.
// @llmdoc Onda 2B Flash-Next (`B=4..8` longo `64k–262k`): `0 B` VRAM extra, `<= 80` VGPRs, `0` spill, `0 ds_bpermute`,
//         100% bit-exato para qualquer distribuição (incluindo empates e NaNs) e 100% capturável em HIP Graph.
constexpr uint32_t kFnQsaRadixShards = 8u;
constexpr uint32_t kFnQsaRadixScratchStrideU32 = 8200u;

__global__ __launch_bounds__(512, 1) void kernel_fn_qsa_radix_top512_sharded_fase1(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ pos_por_req,
    uint32_t* __restrict__ scratch_u32,
    int64_t* __restrict__ top_g_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t q = blockIdx.y;
    const uint32_t L = B * T;
    if (s_id >= kFnQsaRadixShards || q >= L || k_top == 0u || k_top > 512u) return;

    const uint32_t req = q / T;
    const uint32_t j_tok = q - req * T;
    const int32_t pos_ini_s = pos_por_req[req];
    const uint32_t pos_ini = (pos_ini_s > 0) ? uint32_t(pos_ini_s) : 0u;
    const uint32_t g_lim_pag = pag_stride << 2;
    const uint32_t g_teto = (g_stride < g_lim_pag) ? g_stride : g_lim_pag;
    const uint32_t G_bruto = (pos_ini_s < 0) ? 0u : ((pos_ini + T) >> 2);
    const uint32_t G = (G_bruto < g_teto) ? G_bruto : g_teto;
    const uint32_t max_g_valido = (pos_ini_s < 0) ? 0u : ((pos_ini + j_tok + 1u) >> 2);
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    const uint32_t tid = threadIdx.x;
    uint32_t* const q_buf = scratch_u32 + uint64_t(q) * kFnQsaRadixScratchStrideU32;
    uint32_t* const out_k = q_buf + uint64_t(s_id) * 512u;
    uint32_t* const out_g = q_buf + 4096u + uint64_t(s_id) * 512u;
    uint32_t* const out_cnt = q_buf + 8192u;

    if (G_efetivo <= k_top) {
        if (s_id == 0u) {
            int64_t* row_top = top_g_out + uint64_t(q) * k_top;
            if (tid < k_top) {
                row_top[tid] = (tid < G_efetivo) ? int64_t(tid) : int64_t(-1);
            }
            if (tid == 0u) out_cnt[0] = 0xffffffffu;
        } else if (tid == 0u) {
            out_cnt[s_id] = 0u;
        }
        return;
    }

    const uint32_t shard_len = ((G_efetivo + 31u) >> 5) << 2;
    const uint32_t g_ini = s_id * shard_len;
    const uint32_t g_fim = (g_ini < G_efetivo) ? ((g_ini + shard_len < G_efetivo) ? (g_ini + shard_len) : G_efetivo) : g_ini;
    const uint32_t n_loc = g_fim - g_ini;
    if (n_loc == 0u) {
        if (tid == 0u) out_cnt[s_id] = 0u;
        return;
    }

    const float* const row_scores = scores_in + uint64_t(q) * g_stride + g_ini;
    if (n_loc <= k_top) {
        if (tid < n_loc) {
            out_k[tid] = uint_float_para_chave_radix_ord(__float_as_uint(row_scores[tid]));
            out_g[tid] = g_ini + tid;
        }
        if (tid == 0u) out_cnt[s_id] = n_loc;
        return;
    }

    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const bool alinhado16 = ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u);

    constexpr uint32_t kRegChunksS = 8u;
    constexpr uint32_t kHistP1Stride = 2056u;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t p1_hist[4][kHistP1Stride];
    uint32_t* const lds_hist = p1_hist[wave_s & 3u];
    __shared__ uint32_t s_wave_tot[16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b0 = (511u - tid) << 2;
        const uint32_t c0 = hist[b0 + 0u];
        const uint32_t c1 = hist[b0 + 1u];
        const uint32_t c2 = hist[b0 + 2u];
        const uint32_t c3 = hist[b0 + 3u];
        const uint32_t soma4 = (c0 + c1) + (c2 + c3);
        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma4, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_w;
        if (tid < 8u) s_wave_tot[8u + tid] = 0u;
        __syncthreads();
        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma4;
        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c3 >= k_alvo) {
                s_alvo_bucket = b0 + 3u;
                s_alvo_antes = exc;
                s_alvo_cnt = c3;
            } else if (exc + c3 + c2 >= k_alvo) {
                s_alvo_bucket = b0 + 2u;
                s_alvo_antes = exc + c3;
                s_alvo_cnt = c2;
            } else if (exc + c3 + c2 + c1 >= k_alvo) {
                s_alvo_bucket = b0 + 1u;
                s_alvo_antes = exc + c3 + c2;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b0;
                s_alvo_antes = exc + c3 + c2 + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    const uint32_t n_full = n_loc >> 11;
    const uint32_t n_chunks = (n_loc + 2047u) >> 11;
    const bool tem_tail = (n_chunks > n_full);
    if (!alinhado16 || n_chunks > kRegChunksS) {
        if (tid == 0u) out_cnt[s_id] = 0xfffffffeu;
        return;
    }

    uint4 rk[kRegChunksS];
    #pragma unroll
    for (uint32_t c = 0u; c < kRegChunksS; ++c) rk[c] = make_uint4(0u, 0u, 0u, 0u);

    const float* base_t = row_scores + tid * 4u;
    #pragma unroll
    for (uint32_t c = 0u; c < kRegChunksS; ++c) {
        if (c < n_full) {
            rk[c] = *reinterpret_cast<const uint4*>(base_t + c * 2048u);
        }
    }
    uint4 rk_tail = make_uint4(0u, 0u, 0u, 0u);
    if (tem_tail) {
        const uint32_t g0 = (n_full << 11) + tid * 4u;
        if (g0 + 3u < n_loc) {
            rk_tail = *reinterpret_cast<const uint4*>(row_scores + g0);
        } else {
            const uint32_t t0 = (g0 + 0u < n_loc) ? __float_as_uint(row_scores[g0 + 0u]) : 0u;
            const uint32_t t1 = (g0 + 1u < n_loc) ? __float_as_uint(row_scores[g0 + 1u]) : 0u;
            const uint32_t t2 = (g0 + 2u < n_loc) ? __float_as_uint(row_scores[g0 + 2u]) : 0u;
            rk_tail = make_uint4(t0, t1, t2, 0u);
        }
    }

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        p1_hist[c][tid] = 0u;
        p1_hist[c][tid + 512u] = 0u;
        p1_hist[c][tid + 1024u] = 0u;
        p1_hist[c][tid + 1536u] = 0u;
    }
    __syncthreads();

    auto conv4_chave = [](uint4 raw) -> uint4 {
        return make_uint4(
            uint_float_para_chave_radix_ord(raw.x),
            uint_float_para_chave_radix_ord(raw.y),
            uint_float_para_chave_radix_ord(raw.z),
            uint_float_para_chave_radix_ord(raw.w)
        );
    };

    #pragma unroll
    for (uint32_t c = 0u; c < kRegChunksS; ++c) {
        if (c < n_full) {
            rk[c] = conv4_chave(rk[c]);
            acumular_hist4_wave(lds_hist, lane, rk[c].x >> 21, rk[c].y >> 21, rk[c].z >> 21, rk[c].w >> 21);
        }
    }
    if (tem_tail) {
        const uint32_t g0 = (n_full << 11) + tid * 4u;
        const uint32_t k0 = (g0 + 0u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.x) : 0u;
        const uint32_t k1 = (g0 + 1u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.y) : 0u;
        const uint32_t k2 = (g0 + 2u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.z) : 0u;
        const uint32_t k3 = (g0 + 3u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.w) : 0u;
        rk_tail = make_uint4(k0, k1, k2, k3);
        acumular_hist1_wave(lds_hist, lane, k0 != 0u, k0 >> 21);
        acumular_hist1_wave(lds_hist, lane, k1 != 0u, k1 >> 21);
        acumular_hist1_wave(lds_hist, lane, k2 != 0u, k2 >> 21);
        acumular_hist1_wave(lds_hist, lane, k3 != 0u, k3 >> 21);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t o = 0u; o < 2048u; o += 512u) {
        hist[tid + o] = p1_hist[0][tid + o] + p1_hist[1][tid + o] + p1_hist[2][tid + o] + p1_hist[3][tid + o];
    }
    __syncthreads();

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    prefixo |= (b1 << 21);
    k_restante -= s_alvo_antes;
    if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

    if (!emitir_todos_ge) {
        const bool p2_1copia = (s_alvo_cnt <= 2048u);
        if (p2_1copia) {
            hist[tid] = 0u; hist[tid + 512u] = 0u; hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                p1_hist[c][tid] = 0u; p1_hist[c][tid + 512u] = 0u;
                p1_hist[c][tid + 1024u] = 0u; p1_hist[c][tid + 1536u] = 0u;
            }
        }
        uint32_t* const p2_dst = p2_1copia ? hist : lds_hist;
        __syncthreads();
        auto p2_chunk = [&](const uint4& kv) {
            const bool m0 = ((kv.x >> 21) == b1);
            const bool m1 = ((kv.y >> 21) == b1);
            const bool m2 = ((kv.z >> 21) == b1);
            const bool m3 = ((kv.w >> 21) == b1);
            if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                acumular_hist1_wave(p2_dst, lane, m0, (kv.x >> 10) & 0x7ffu);
                acumular_hist1_wave(p2_dst, lane, m1, (kv.y >> 10) & 0x7ffu);
                acumular_hist1_wave(p2_dst, lane, m2, (kv.z >> 10) & 0x7ffu);
                acumular_hist1_wave(p2_dst, lane, m3, (kv.w >> 10) & 0x7ffu);
            }
        };
        #pragma unroll
        for (uint32_t c = 0u; c < kRegChunksS; ++c) {
            if (c < n_full) p2_chunk(rk[c]);
        }
        if (tem_tail) p2_chunk(rk_tail);
        __syncthreads();
        if (!p2_1copia) {
            #pragma unroll
            for (uint32_t o = 0u; o < 2048u; o += 512u) {
                hist[tid + o] = p1_hist[0][tid + o] + p1_hist[1][tid + o] + p1_hist[2][tid + o] + p1_hist[3][tid + o];
            }
            __syncthreads();
        }
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        const bool p3_1copia = (s_alvo_cnt <= 2048u);
        if (p3_1copia) {
            hist[tid] = 0u; hist[tid + 512u] = 0u; hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                p1_hist[c][tid] = 0u; p1_hist[c][tid + 512u] = 0u;
            }
            hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        }
        uint32_t* const p3_dst = p3_1copia ? hist : lds_hist;
        __syncthreads();
        auto p3_chunk = [&](const uint4& kv) {
            const bool m0 = ((kv.x & 0xfffffc00u) == prefixo);
            const bool m1 = ((kv.y & 0xfffffc00u) == prefixo);
            const bool m2 = ((kv.z & 0xfffffc00u) == prefixo);
            const bool m3 = ((kv.w & 0xfffffc00u) == prefixo);
            if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                acumular_hist1_wave(p3_dst, lane, m0, kv.x & 0x3ffu);
                acumular_hist1_wave(p3_dst, lane, m1, kv.y & 0x3ffu);
                acumular_hist1_wave(p3_dst, lane, m2, kv.z & 0x3ffu);
                acumular_hist1_wave(p3_dst, lane, m3, kv.w & 0x3ffu);
            }
        };
        #pragma unroll
        for (uint32_t c = 0u; c < kRegChunksS; ++c) {
            if (c < n_full) p3_chunk(rk[c]);
        }
        if (tem_tail) p3_chunk(rk_tail);
        __syncthreads();
        if (!p3_1copia) {
            hist[tid] = p1_hist[0][tid] + p1_hist[1][tid] + p1_hist[2][tid] + p1_hist[3][tid];
            hist[tid + 512u] = p1_hist[0][tid + 512u] + p1_hist[1][tid + 512u] +
                               p1_hist[2][tid + 512u] + p1_hist[3][tid + 512u];
            __syncthreads();
        }
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t* const s_blk_cnt_en = &p1_hist[0][0];
    uint32_t* const s_blk_cnt_eq = &p1_hist[0][64];

    auto escanear_64_exc = [&](uint32_t* arr) {
        __syncthreads();
        const uint32_t n_slots = n_chunks << 3;
        if (tid < 64u) {
            const uint32_t v = (tid < n_slots) ? arr[tid] : 0u;
            const uint32_t sc = varredura_inclusiva_wave64_u32(v, lane);
            arr[tid] = sc - v;
        }
        __syncthreads();
    };

    uint32_t gt_bits = 0u;
    uint32_t eq_bits = 0u;
    auto marcar_chunk_s = [&](uint32_t c_idx, const uint4& kv) {
        uint32_t m_gt = 0u;
        uint32_t m_eq = 0u;
        if (emitir_todos_ge) {
            if (kv.x >= limiar) m_gt |= 1u;
            if (kv.y >= limiar) m_gt |= 2u;
            if (kv.z >= limiar) m_gt |= 4u;
            if (kv.w >= limiar) m_gt |= 8u;
            gt_bits |= (m_gt << (c_idx << 2));
            const uint32_t c_en = uint32_t(__popc(m_gt));
            const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
            if (lane == 63u) s_blk_cnt_en[(c_idx << 3) + wave_s] = w_en;
        } else {
            if (kv.x > limiar) m_gt |= 1u; else if (kv.x == limiar) m_eq |= 1u;
            if (kv.y > limiar) m_gt |= 2u; else if (kv.y == limiar) m_eq |= 2u;
            if (kv.z > limiar) m_gt |= 4u; else if (kv.z == limiar) m_eq |= 4u;
            if (kv.w > limiar) m_gt |= 8u; else if (kv.w == limiar) m_eq |= 8u;
            gt_bits |= (m_gt << (c_idx << 2));
            eq_bits |= (m_eq << (c_idx << 2));
            const uint32_t c_eq = uint32_t(__popc(m_eq));
            const uint32_t w_eq = (__ballot(c_eq > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_eq, lane) : 0u;
            if (lane == 63u) s_blk_cnt_eq[(c_idx << 3) + wave_s] = w_eq;
        }
    };
    #pragma unroll
    for (uint32_t c = 0u; c < kRegChunksS; ++c) {
        if (c < n_full) marcar_chunk_s(c, rk[c]);
    }
    if (tem_tail) marcar_chunk_s(n_full, rk_tail);

    if (!emitir_todos_ge) {
        escanear_64_exc(s_blk_cnt_eq);
        #pragma unroll 1
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t m_en = (gt_bits >> (c << 2)) & 0xfu;
            const uint32_t m_eq = (eq_bits >> (c << 2)) & 0xfu;
            const uint32_t idx = (c << 3) + wave_s;
            const uint32_t off_eq_w = s_blk_cnt_eq[idx];
            if (off_eq_w < cota_empate && __ballot(m_eq != 0u) != 0ull) {
                const uint32_t c_eq = uint32_t(__popc(m_eq));
                const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
                uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if ((m_eq >> e) & 1u) {
                        if (r_eq < cota_empate) m_en |= (1u << e);
                        ++r_eq;
                    }
                }
                gt_bits |= (m_en << (c << 2));
            }
            const uint32_t c_en = uint32_t(__popc(m_en));
            const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
            if (lane == 63u) s_blk_cnt_en[idx] = w_en;
        }
    }

    escanear_64_exc(s_blk_cnt_en);
    if (__ballot(gt_bits != 0u) != 0ull) {
        auto emitir_c = [&](uint32_t c, const uint4& kv) {
            const uint32_t m_en = (gt_bits >> (c << 2)) & 0xfu;
            if (__ballot(m_en != 0u) == 0ull) return;
            const uint32_t c_en = uint32_t(__popc(m_en));
            const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
            const uint32_t idx = (c << 3) + wave_s;
            const uint32_t off_en = s_blk_cnt_en[idx];
            if (m_en != 0u) {
                const uint32_t g0 = g_ini + (c << 11) + tid * 4u;
                const uint32_t karr[4] = {kv.x, kv.y, kv.z, kv.w};
                uint32_t pos = off_en + (scan_en - c_en);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if (((m_en >> e) & 1u) && pos < k_top) {
                        out_k[pos] = karr[e];
                        out_g[pos] = g0 + e;
                        ++pos;
                    }
                }
            }
        };
        #pragma unroll
        for (uint32_t c = 0u; c < kRegChunksS; ++c) {
            if (c < n_full) emitir_c(c, rk[c]);
        }
        if (tem_tail) emitir_c(n_full, rk_tail);
    }
    if (tid == 0u) out_cnt[s_id] = k_top;
}

__global__ __launch_bounds__(1024, 1) void kernel_fn_qsa_radix_top512_sharded_fase2(
    const uint32_t* __restrict__ scratch_u32,
    int64_t* __restrict__ top_g_out,
    uint32_t L,
    uint32_t k_top
) {
    const uint32_t q = blockIdx.x;
    if (q >= L || k_top == 0u || k_top > 512u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;

    const uint32_t* const q_buf = scratch_u32 + uint64_t(q) * kFnQsaRadixScratchStrideU32;
    const uint32_t* const in_k_base = q_buf;
    const uint32_t* const in_g_base = q_buf + 4096u;
    const uint32_t* const in_cnt = q_buf + 8192u;

    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_off[8];
    if (tid < 8u) {
        s_cnt[tid] = in_cnt[tid];
    }
    __syncthreads();
    if (s_cnt[0] == 0xffffffffu) return;

    int64_t* const row_top = top_g_out + uint64_t(q) * k_top;
    bool erro_shard = false;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s_cnt[s] > 512u) erro_shard = true;  // Sentinela `0xfffffffe` de capacidade/alinhamento ou contagem > 512.
    }
    if (erro_shard) {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t idx_c = tid * 4u + e;
            if (idx_c < k_top) row_top[idx_c] = (idx_c == 0u) ? int64_t(-2) : int64_t(-1);
        }
        return;
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < 8u; ++s) {
            s_off[s] = acc;
            acc += s_cnt[s];
        }
    }
    __syncthreads();
    const uint32_t total = s_off[7] + s_cnt[7];

    uint32_t kv[4] = {0u, 0u, 0u, 0u};
    uint32_t gv[4] = {0u, 0u, 0u, 0u};
    if (total == 4096u && (reinterpret_cast<uintptr_t>(in_k_base) & 15u) == 0u) {
        const uint4 ku4 = reinterpret_cast<const uint4*>(in_k_base)[tid];
        const uint4 gu4 = reinterpret_cast<const uint4*>(in_g_base)[tid];
        kv[0] = ku4.x; kv[1] = ku4.y; kv[2] = ku4.z; kv[3] = ku4.w;
        gv[0] = gu4.x; gv[1] = gu4.y; gv[2] = gu4.z; gv[3] = gu4.w;
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t idx_c = tid * 4u + e;
            if (idx_c < total) {
                uint32_t s_hit = 0u;
                #pragma unroll
                for (uint32_t s = 1u; s < 8u; ++s) {
                    if (idx_c >= s_off[s]) s_hit = s;
                }
                const uint32_t loc = idx_c - s_off[s_hit];
                kv[e] = in_k_base[s_hit * 512u + loc];
                gv[e] = in_g_base[s_hit * 512u + loc];
            }
        }
    }

    if (total <= k_top) {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t idx_c = tid * 4u + e;
            if (idx_c < k_top) {
                row_top[idx_c] = (idx_c < total) ? int64_t(gv[e]) : int64_t(-1);
            }
        }
        return;
    }

    constexpr uint32_t kHistP1Stride = 2056u;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t p1_hist[4][kHistP1Stride];
    uint32_t* const lds_hist = p1_hist[wave_s & 3u];
    __shared__ uint32_t s_wave_tot[16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b_lo = (1023u - tid) << 1;
        const uint32_t c0 = hist[b_lo + 0u];
        const uint32_t c1 = hist[b_lo + 1u];
        const uint32_t soma2 = c0 + c1;
        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma2, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_w;
        __syncthreads();
        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma2;
        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c1 >= k_alvo) {
                s_alvo_bucket = b_lo + 1u;
                s_alvo_antes = exc;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b_lo;
                s_alvo_antes = exc + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        p1_hist[c][tid] = 0u;
        p1_hist[c][tid + 1024u] = 0u;
    }
    __syncthreads();

    if (tid * 4u + 3u < total) {
        acumular_hist4_wave(lds_hist, lane, kv[0] >> 21, kv[1] >> 21, kv[2] >> 21, kv[3] >> 21);
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            acumular_hist1_wave(lds_hist, lane, (tid * 4u + e) < total, kv[e] >> 21);
        }
    }
    __syncthreads();
    hist[tid] = p1_hist[0][tid] + p1_hist[1][tid] + p1_hist[2][tid] + p1_hist[3][tid];
    hist[tid + 1024u] = p1_hist[0][tid + 1024u] + p1_hist[1][tid + 1024u] +
                        p1_hist[2][tid + 1024u] + p1_hist[3][tid + 1024u];
    __syncthreads();

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    prefixo |= (b1 << 21);
    k_restante -= s_alvo_antes;
    if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        const bool m0 = (tid * 4u + 0u < total) && ((kv[0] >> 21) == b1);
        const bool m1 = (tid * 4u + 1u < total) && ((kv[1] >> 21) == b1);
        const bool m2 = (tid * 4u + 2u < total) && ((kv[2] >> 21) == b1);
        const bool m3 = (tid * 4u + 3u < total) && ((kv[3] >> 21) == b1);
        if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
            acumular_hist1_wave(hist, lane, m0, (kv[0] >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, m1, (kv[1] >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, m2, (kv[2] >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, m3, (kv[3] >> 10) & 0x7ffu);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        const bool m0 = (tid * 4u + 0u < total) && ((kv[0] & 0xfffffc00u) == prefixo);
        const bool m1 = (tid * 4u + 1u < total) && ((kv[1] & 0xfffffc00u) == prefixo);
        const bool m2 = (tid * 4u + 2u < total) && ((kv[2] & 0xfffffc00u) == prefixo);
        const bool m3 = (tid * 4u + 3u < total) && ((kv[3] & 0xfffffc00u) == prefixo);
        if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
            acumular_hist1_wave(hist, lane, m0, kv[0] & 0x3ffu);
            acumular_hist1_wave(hist, lane, m1, kv[1] & 0x3ffu);
            acumular_hist1_wave(hist, lane, m2, kv[2] & 0x3ffu);
            acumular_hist1_wave(hist, lane, m3, kv[3] & 0x3ffu);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t m_en = 0u;
    uint32_t m_eq = 0u;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        if (tid * 4u + e < total) {
            if (emitir_todos_ge) {
                if (kv[e] >= limiar) m_en |= (1u << e);
            } else {
                if (kv[e] > limiar) m_en |= (1u << e);
                else if (kv[e] == limiar) m_eq |= (1u << e);
            }
        }
    }

    if (!emitir_todos_ge) {
        const uint32_t c_eq = uint32_t(__popc(m_eq));
        const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_eq;
        __syncthreads();
        uint32_t off_eq_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_eq_w, dummy_tot);
        __syncthreads();  // Evita corrida WAR em `s_wave_tot` antes da escrita `s_wave_tot[wave_s] = scan_en`.
        uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            if ((m_eq >> e) & 1u) {
                if (r_eq < cota_empate) m_en |= (1u << e);
                ++r_eq;
            }
        }
    }

    const uint32_t c_en = uint32_t(__popc(m_en));
    const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
    if (lane == 63u) s_wave_tot[wave_s] = scan_en;
    __syncthreads();
    uint32_t off_en_w = 0u, dummy_tot2 = 0u;
    somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_en_w, dummy_tot2);
    if (m_en != 0u) {
        uint32_t pos = off_en_w + (scan_en - c_en);
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            if (((m_en >> e) & 1u) && pos < k_top) {
                row_top[pos] = int64_t(gv[e]);
                ++pos;
            }
        }
    }
}

// @llmdoc Bijeção XCD-8 parametrizada para QSA Split-KV (`NSPLIT in {16, 32, 64}, HKV=2`): agrupa
//         `(hkv, split)` na dimensão externa e `(req, j_tok)` na interna no mesmo XCD (`gfx942` MI300X, 8 XCDs / 4 MiB L2),
//         compartilhando páginas KV CoW entre requisições do lote sem perder localidade intra-`T`.
template <uint32_t NSPLIT>
__device__ __forceinline__ void decodificar_swizzle_xcd8_qsa_nsplit(
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    uint32_t B,
    uint32_t T,
    uint32_t& req_out,
    uint32_t& j_tok_out,
    uint32_t& q_out,
    uint32_t& hkv_out,
    uint32_t& split_out
) {
    static_assert(NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u, "NSPLIT deve ser 16, 32 ou 64");
    static_assert(kQsaHkv == 2u, "kQsaHkv deve ser 2");
    constexpr uint32_t kShiftSplit = (NSPLIT == 64u) ? 6u : ((NSPLIT == 32u) ? 5u : 4u);
    const uint32_t L = B * T;
    const uint32_t total_wg = L * (kQsaHkv * NSPLIT);
    const uint32_t wg_id = ((bz << 1) + by) * NSPLIT + bx;
    const uint32_t lin = swizzle_xcd8_linear(wg_id, total_wg);
    const uint32_t hs = lin / L;
    const uint32_t q = lin - hs * L;
    const uint32_t req = q / T;
    const uint32_t j_tok = q - req * T;
    const uint32_t split = hs & (NSPLIT - 1u);
    const uint32_t hkv = hs >> kShiftSplit;
    req_out = req;
    j_tok_out = j_tok;
    q_out = q;
    hkv_out = hkv;
    split_out = split;
}

// 4d-b. QSA Split-KV Fase 1 Esparsa e Densa Curta FlashDecoding-MFMA `16×16×16` BF16 (`HQ=24, HKV=2, GQA=12:1, D=256`):
//       Grid = (NSPLIT, 2, B * T) adaptativo zero-VRAM (`NSPLIT=64` p/ `L<=8`, `32` p/ `9<=L<=16`, `16` p/ `L>16`,
//       sempre `L * NSPLIT <= 512 = MAX_L * 16`) com swizzle XCD-8 por `(req, hkv, split, j_tok)`, Block = 256.
//       Software pipelining K/V 2-estágios: `v0..v3` antecipados logo após os 4 MFMAs `Q@K^T` (ocultando 100% da
//       latência HBM3 de `v_cache` atrás do Softmax + 2 barreiras) e prefetch `ka_nxt`/`kb_nxt` do tile `blk+1`
//       disparado imediatamente antes dos 4 MFMAs `P@V`!
// @llmdoc Frente P2 QSA longo + Campanha K1 (FlashDecoding-MFMA esparso e denso curto): 100% compatibilidade C ABI v8
//         (`tmp_o`/`tmp_ml` dentro dos `512` slices já alocados, zero VRAM extra), saída antecipada em splits vazios,
//         preservação estrita do contrato D-R32-1 (`pos_ini_s < 0`, grupos inválidos, cauda causal `0..3` tokens,
//         propagação `NaN`/`+Inf` e proteção `-Inf`), `~3,8 KiB` LDS (`0` conflito), `0 ds_bpermute`, `<= 128` VGPRs,
//         `0` spill e `Occ >= 4`.
template <uint32_t NSPLIT = kQsaNSplit, bool kDenso = false>
__global__ __launch_bounds__(256, 4) void kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int64_t* __restrict__ top_g,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ tmp_o,   // [L, 24, NSPLIT, 256] FP32 (sempre L * NSPLIT <= 512)
    float* __restrict__ tmp_ml,  // [L, 24, NSPLIT, 2] FP32 (m em base 2)
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t k_top
) {
    static_assert(NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u, "NSPLIT deve ser 16, 32 ou 64");
    constexpr uint32_t kGqa = 12u;
    const uint32_t L = B * T;
    if (blockIdx.x >= NSPLIT || blockIdx.y >= kQsaHkv || blockIdx.z >= L) return;

    uint32_t req = 0u, j_tok = 0u, q = 0u, hkv = 0u, split = 0u;
    decodificar_swizzle_xcd8_qsa_nsplit<NSPLIT>(blockIdx.x, blockIdx.y, blockIdx.z, B, T, req, j_tok, q, hkv, split);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15
    const uint32_t d_wave = wave << 6;  // 0, 64, 128, 192

    auto gravar_split_vazio = [&]() {
        if (wave == 0u && off16 == 0u) {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t g_head = 4u * grupo + r;
                if (g_head < kGqa) {
                    const uint32_t head = hkv * kGqa + g_head;
                    const uint64_t idx_hs = (uint64_t(q) * kQsaHq + head) * NSPLIT + split;
                    tmp_ml[idx_hs * 2u + 0u] = -INFINITY;
                    tmp_ml[idx_hs * 2u + 1u] = 0.0f;
                }
            }
        }
    };

    const int32_t pos_ini_s = pos_por_req[req];
    if (pos_ini_s < 0) {
        gravar_split_vazio();
        return;
    }

    const uint32_t pos_q = uint32_t(pos_ini_s) + j_tok;
    const uint32_t g_pos = (pos_q + 1u) >> 2;
    const uint32_t g_lim_pag = pag_stride << 2;
    const uint32_t max_g_valido = (g_pos < g_lim_pag) ? g_pos : g_lim_pag;
    const uint32_t tok_lim_pag = pag_stride << 4;
    const uint32_t pos_lim = ((pos_q + 1u) < tok_lim_pag) ? (pos_q + 1u) : tok_lim_pag;
    const uint32_t cauda_ini = max_g_valido << 2;
    const uint32_t cauda_len = (pos_lim > cauda_ini) ? (pos_lim - cauda_ini) : 0u;  // 0..3
    const uint32_t p_log_cauda = max_g_valido >> 2;
    const uint32_t cauda_info = (((1u << cauda_len) - 1u) << 2) | (max_g_valido & 3u);
    const bool tem_cauda = (split == NSPLIT - 1u) && (cauda_len > 0u) && (p_log_cauda < pag_stride);

    uint32_t n_total_grupos = 0u;
    if constexpr (kDenso) {
        (void)k_top;
        (void)top_g;
        n_total_grupos = max_g_valido;
    } else {
        n_total_grupos = k_top;
    }
    const uint32_t it_ini = (n_total_grupos * split) / NSPLIT;
    const uint32_t it_fim = (n_total_grupos * (split + 1u)) / NSPLIT;
    const uint32_t n_itens = (it_fim > it_ini) ? (it_fim - it_ini) : 0u;
    const uint32_t n_blocos_top = (n_itens + 3u) >> 2;
    const uint32_t n_blocos_total = n_blocos_top + (tem_cauda ? 1u : 0u);
    if (n_blocos_total == 0u) {
        gravar_split_vazio();
        return;
    }

    auto u32x2_para_bf16x4 = [](uint32_t lo, uint32_t hi) -> BF16x4 {
        return __builtin_bit_cast(BF16x4, uint64_t(lo) | (uint64_t(hi) << 32));
    };

    // 1. Carrega Q[q, hkv*12 + off16, d_wave : d_wave + 64] 100% em VGPRs (8 VGPRs/lane, 0 LDS).
    BF16x4 q_frag[4];
    if (off16 < kGqa) {
        const uint16_t* q_row =
            q_rope + (uint64_t(q) * kQsaHq + uint64_t(hkv) * kGqa + off16) * 256u + d_wave + uint64_t(grupo) * 8u;
        const uint4 rq0 = *reinterpret_cast<const uint4*>(q_row + 0u);
        const uint4 rq1 = *reinterpret_cast<const uint4*>(q_row + 32u);
        q_frag[0] = u32x2_para_bf16x4(rq0.x, rq0.y);
        q_frag[1] = u32x2_para_bf16x4(rq0.z, rq0.w);
        q_frag[2] = u32x2_para_bf16x4(rq1.x, rq1.y);
        q_frag[3] = u32x2_para_bf16x4(rq1.z, rq1.w);
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) q_frag[i] = BF16x4{0, 0, 0, 0};
    }

    F32x4 o_acc[4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) o_acc[dt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    // LDS cooperativa total: 3.072 + 576 + 64 + 48 + 48 = 3.808 B (< 4 KiB, 0 conflito de banco!).
    __shared__ float lds_s[4][12][16];
    __shared__ uint64_t lds_p64[4][18];  // +2 u64 padding -> bancos {0, 4, 8, 12} na escrita, 1-way na leitura!
    alignas(16) __shared__ float lds_rs[16];
    __shared__ float lds_m_fin[12];
    __shared__ float lds_l_fin[12];

    const uint32_t h_soft = wave * 4u + grupo;  // 0..15 -> waves 0..2 cuidam das 12 cabeças GQA!
    float m_head = -INFINITY;
    float l_head = 0.0f;

    const int64_t* const pags_req = paginas_por_req + uint64_t(req) * pag_stride;
    const int64_t* const top_q_ini = (!kDenso && k_top > 0u) ? (top_g + uint64_t(q) * k_top + it_ini) : nullptr;
    const uint16_t* const k_cache_hkv = k_cache + uint64_t(hkv) * 256u;
    const uint16_t* const v_cache_hkv = v_cache + uint64_t(hkv) * 256u;
    const uint32_t grp_k = off16 >> 2;
    const uint32_t tk_k = off16 & 3u;

    auto selecionar_slot4 = [](uint32_t idx, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) -> uint64_t {
        const uint64_t s01 = (idx & 1u) ? a1 : a0;
        const uint64_t s23 = (idx & 1u) ? a3 : a2;
        return (idx & 2u) ? s23 : s01;
    };

    auto carregar_k_tile = [&](uint32_t valid_mask,
                               uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                               uint4& ka_out, uint4& kb_out) {
        ka_out = make_uint4(0u, 0u, 0u, 0u);
        kb_out = make_uint4(0u, 0u, 0u, 0u);
        if (valid_mask != 0u) {
            const bool k_val = ((valid_mask >> off16) & 1u) != 0u;
            if (valid_mask == 0xffffu || k_val) {
                const uint64_t slot_k = selecionar_slot4(grp_k, s0, s1, s2, s3) + tk_k;
                const uint16_t* k_ptr = k_cache_hkv + (slot_k << 9) + d_wave + uint64_t(grupo) * 8u;
                ka_out = *reinterpret_cast<const uint4*>(k_ptr + 0u);
                kb_out = *reinterpret_cast<const uint4*>(k_ptr + 32u);
            }
        }
    };

    auto sanitizar_gid = [&](int64_t g_raw) -> int32_t {
        return (g_raw >= 0 && uint64_t(g_raw) < uint64_t(max_g_valido) && (uint64_t(g_raw) >> 2) < uint64_t(pag_stride))
                   ? int32_t(g_raw)
                   : -1;
    };

    auto carregar_gids_blk = [&](uint32_t b_idx, int32_t& gid0, int32_t& gid1, int32_t& gid2, int32_t& gid3) {
        if (b_idx < n_blocos_top) {
            const uint32_t it0 = b_idx << 2;
            if constexpr (kDenso) {
                gid0 = (it0 + 0u < n_itens) ? int32_t(it_ini + it0 + 0u) : -1;
                gid1 = (it0 + 1u < n_itens) ? int32_t(it_ini + it0 + 1u) : -1;
                gid2 = (it0 + 2u < n_itens) ? int32_t(it_ini + it0 + 2u) : -1;
                gid3 = (it0 + 3u < n_itens) ? int32_t(it_ini + it0 + 3u) : -1;
            } else {
                if (it0 + 3u < n_itens) {
                    gid0 = sanitizar_gid(top_q_ini[it0 + 0u]);
                    gid1 = sanitizar_gid(top_q_ini[it0 + 1u]);
                    gid2 = sanitizar_gid(top_q_ini[it0 + 2u]);
                    gid3 = sanitizar_gid(top_q_ini[it0 + 3u]);
                } else {
                    gid0 = (it0 + 0u < n_itens) ? sanitizar_gid(top_q_ini[it0 + 0u]) : -1;
                    gid1 = (it0 + 1u < n_itens) ? sanitizar_gid(top_q_ini[it0 + 1u]) : -1;
                    gid2 = (it0 + 2u < n_itens) ? sanitizar_gid(top_q_ini[it0 + 2u]) : -1;
                    gid3 = -1;
                }
            }
        } else {
            gid0 = -1;
            gid1 = -1;
            gid2 = -1;
            gid3 = -1;
        }
    };

    auto iniciar_paginas_blk = [&](uint32_t b_idx,
                                   int32_t gid0, int32_t gid1, int32_t gid2, int32_t gid3,
                                   uint64_t& pf0, uint64_t& pf1, uint64_t& pf2, uint64_t& pf3,
                                   uint32_t& nxt_offs, uint32_t& nxt_valid) {
        if (b_idx < n_blocos_top) {
            const bool v0 = (gid0 >= 0);
            const bool v1 = (gid1 >= 0);
            const bool v2 = (gid2 >= 0);
            const bool v3 = (gid3 >= 0);
            pf0 = v0 ? uint64_t(pags_req[uint32_t(gid0) >> 2]) : 0ull;
            pf1 = v1 ? uint64_t(pags_req[uint32_t(gid1) >> 2]) : 0ull;
            pf2 = v2 ? uint64_t(pags_req[uint32_t(gid2) >> 2]) : 0ull;
            pf3 = v3 ? uint64_t(pags_req[uint32_t(gid3) >> 2]) : 0ull;
            nxt_offs = (uint32_t(gid0) & 3u) |
                       ((uint32_t(gid1) & 3u) << 2) |
                       ((uint32_t(gid2) & 3u) << 4) |
                       ((uint32_t(gid3) & 3u) << 6);
            nxt_valid = (v0 ? 0x000fu : 0u) | (v1 ? 0x00f0u : 0u) | (v2 ? 0x0f00u : 0u) | (v3 ? 0xf000u : 0u);
        } else {
            pf0 = uint64_t(pags_req[p_log_cauda]);
            pf1 = 0ull;
            pf2 = 0ull;
            pf3 = 0ull;
            nxt_offs = cauda_info & 3u;
            nxt_valid = cauda_info >> 2;
        }
    };

    auto finalizar_slots_blk = [](uint64_t pf0, uint64_t pf1, uint64_t pf2, uint64_t pf3,
                                  uint32_t offs, uint32_t valid,
                                  uint64_t& gs0, uint64_t& gs1, uint64_t& gs2, uint64_t& gs3) {
        gs0 = (valid & 0x000fu) ? ((pf0 << 4) + ((uint64_t(offs) & 3u) << 2)) : 0ull;
        gs1 = (valid & 0x00f0u) ? ((pf1 << 4) + ((uint64_t(offs >> 2) & 3u) << 2)) : 0ull;
        gs2 = (valid & 0x0f00u) ? ((pf2 << 4) + ((uint64_t(offs >> 4) & 3u) << 2)) : 0ull;
        gs3 = (valid & 0xf000u) ? ((pf3 << 4) + ((uint64_t(offs >> 6) & 3u) << 2)) : 0ull;
    };

    int32_t gid0 = -1, gid1 = -1, gid2 = -1, gid3 = -1;
    uint64_t g_slot0 = 0ull, g_slot1 = 0ull, g_slot2 = 0ull, g_slot3 = 0ull;
    uint32_t grp_valid = 0u;
    uint4 ka_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 kb_cur = make_uint4(0u, 0u, 0u, 0u);
    if (n_blocos_total > 0u) {
        carregar_gids_blk(0u, gid0, gid1, gid2, gid3);
        uint32_t nxt_offs = 0u;
        iniciar_paginas_blk(0u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, grp_valid);
        if (n_blocos_total > 1u) {
            carregar_gids_blk(1u, gid0, gid1, gid2, gid3);
        }
        finalizar_slots_blk(g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, grp_valid, g_slot0, g_slot1, g_slot2, g_slot3);
        carregar_k_tile(grp_valid, g_slot0, g_slot1, g_slot2, g_slot3, ka_cur, kb_cur);
    }

    #pragma unroll 1
    for (uint32_t blk = 0u; blk < n_blocos_total; ++blk) {
        const uint32_t grp_valid_cur = grp_valid;
        const bool tem_prox_blk = (blk + 1u) < n_blocos_total;

        uint32_t nxt_offs = 0u, nxt_valid = 0u;

        if (grp_valid_cur != 0u) {
            // Fase A: Q @ K^T (4 MFMAs 16x16x16 BF16 sobre `ka_cur`/`kb_cur` pré-carregados).
            const bool k_valido = ((grp_valid_cur >> off16) & 1u) != 0u;
            F32x4 s_acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[0], u32x2_para_bf16x4(ka_cur.x, ka_cur.y), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[1], u32x2_para_bf16x4(ka_cur.z, ka_cur.w), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[2], u32x2_para_bf16x4(kb_cur.x, kb_cur.y), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[3], u32x2_para_bf16x4(kb_cur.z, kb_cur.w), s_acc, 0, 0, 0);

            // Pipeline Estágio V: dispara loads de `v0..v3` logo após Q@K^T (antes de `lds_s` e barreira #1)
            // para esconder 100% da latência HBM3 de `v_cache` atrás do Softmax + 2 barreiras!
            const uint64_t slot_v = selecionar_slot4(grupo, g_slot0, g_slot1, g_slot2, g_slot3);
            const uint16_t* vp0 = v_cache_hkv + (slot_v << 9) + d_wave + uint64_t(off16) * 4u;
            uint2 v0, v1, v2, v3;
            if (grp_valid_cur == 0xffffu) {
                v0 = *reinterpret_cast<const uint2*>(vp0 + 0u);
                v1 = *reinterpret_cast<const uint2*>(vp0 + 512u);
                v2 = *reinterpret_cast<const uint2*>(vp0 + 1024u);
                v3 = *reinterpret_cast<const uint2*>(vp0 + 1536u);
            } else {
                const uint32_t vm = (grp_valid_cur >> (grupo << 2)) & 0xfu;
                v0 = (vm & 1u) ? *reinterpret_cast<const uint2*>(vp0 + 0u) : make_uint2(0u, 0u);
                v1 = (vm & 2u) ? *reinterpret_cast<const uint2*>(vp0 + 512u) : make_uint2(0u, 0u);
                v2 = (vm & 4u) ? *reinterpret_cast<const uint2*>(vp0 + 1024u) : make_uint2(0u, 0u);
                v3 = (vm & 8u) ? *reinterpret_cast<const uint2*>(vp0 + 1536u) : make_uint2(0u, 0u);
            }
            // `g_slot0..g_slot3` do bloco atual já foram consumidos: reutiliza os mesmos 8 SGPRs para prefetch `blk+1`!
            if (tem_prox_blk) {
                iniciar_paginas_blk(blk + 1u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid);
            }

            if (grupo < 3u) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    lds_s[wave][4u * grupo + r][off16] = s_acc[r];
                }
            }
            __syncthreads();

            // Fase B: Softmax online 16-tokens D-R32-1 em waves 0..2 (`h_soft < 12`, 100% uniforme por wave!).
            if (wave < 3u) {
                const float s_tot =
                    (lds_s[0][h_soft][off16] + lds_s[1][h_soft][off16]) +
                    (lds_s[2][h_soft][off16] + lds_s[3][h_soft][off16]);
                const float dot = k_valido ? (s_tot * kQsaEscalaLog2e) : -INFINITY;
                const float m_blk = reduzir_max_subwave16_prop_nan(dot);
                const float m_prev = m_head;
                const float m_raw = fmax_propagar_nan_f32(m_prev, m_blk);
                const bool eh_invalido = isnan(m_raw) || (isinf(m_blk) && m_blk > 0.0f);
                const float m_new = eh_invalido ? NAN : m_raw;
                const float r_sc = eh_invalido ? NAN : ((m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new));
                const float p = eh_invalido ? NAN : ((k_valido && dot > -INFINITY) ? exp2f(dot - m_new) : 0.0f);
                const float l_blk = reduzir_soma_subwave16(p);
                m_head = m_new;
                l_head = eh_invalido ? NAN : fmaf(l_head, r_sc, l_blk);

                const uint32_t p0 = uint32_t(f32_para_bf16_rne(p));
                const uint32_t p1 = dpp_mover_u32<kDppXor1>(p0);
                const uint32_t par = p0 | (p1 << 16);
                const uint32_t par_hi = dpp_mover_u32<kDppXor2>(par);
                if ((off16 & 3u) == 0u) {
                    lds_p64[off16 >> 2][h_soft] = uint64_t(par) | (uint64_t(par_hi) << 32);
                }
                if (off16 == 0u) {
                    lds_rs[h_soft] = r_sc;
                }
            } else {
                if ((off16 & 3u) == 0u) {
                    lds_p64[off16 >> 2][h_soft] = 0ull;
                }
                if (off16 == 0u) {
                    lds_rs[h_soft] = 1.0f;
                }
            }
            __syncthreads();

            // Fase C: Rescale condicional de O + Prefetch K(`blk+1`) + P @ V (4 MFMAs 16x16x16 BF16).
            const BF16x4 a_p = __builtin_bit_cast(BF16x4, lds_p64[grupo][off16]);
            const float4 rs4 = *reinterpret_cast<const float4*>(&lds_rs[4u * grupo]);
            const bool prec_lane =
                (grupo < 3u) &&
                ((rs4.x != 1.0f) || (rs4.y != 1.0f) || (rs4.z != 1.0f) || (rs4.w != 1.0f));
            if (__ballot(prec_lane) != 0ull) {
                #pragma unroll
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    o_acc[dt][0] *= rs4.x;
                    o_acc[dt][1] *= rs4.y;
                    o_acc[dt][2] *= rs4.z;
                    o_acc[dt][3] *= rs4.w;
                }
            }

            // Pipeline Estágio K(`blk+1`): finaliza slots e dispara `ka_nxt`/`kb_nxt` imediatamente antes de P@V!
            uint4 ka_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 kb_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (tem_prox_blk) {
                finalizar_slots_blk(g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3);
                grp_valid = nxt_valid;
                if (blk + 2u < n_blocos_total) {
                    carregar_gids_blk(blk + 2u, gid0, gid1, gid2, gid3);
                }
                carregar_k_tile(nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3, ka_nxt, kb_nxt);
            }

            auto mfma_v_dw = [&](uint32_t dt_base, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
                const uint32_t p01_0 = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
                const uint32_t p23_0 = __builtin_amdgcn_perm(w3, w2, 0x05040100u);
                const BF16x4 bv0 = u32x2_para_bf16x4(p01_0, p23_0);
                o_acc[dt_base + 0u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv0, o_acc[dt_base + 0u], 0, 0, 0);

                const uint32_t p01_1 = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
                const uint32_t p23_1 = __builtin_amdgcn_perm(w3, w2, 0x07060302u);
                const BF16x4 bv1 = u32x2_para_bf16x4(p01_1, p23_1);
                o_acc[dt_base + 1u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv1, o_acc[dt_base + 1u], 0, 0, 0);
            };

            mfma_v_dw(0u, v0.x, v1.x, v2.x, v3.x);
            mfma_v_dw(2u, v0.y, v1.y, v2.y, v3.y);

            ka_cur = ka_nxt;
            kb_cur = kb_nxt;
        } else if (tem_prox_blk) {
            iniciar_paginas_blk(blk + 1u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid);
            finalizar_slots_blk(g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3);
            grp_valid = nxt_valid;
            if (blk + 2u < n_blocos_total) {
                carregar_gids_blk(blk + 2u, gid0, gid1, gid2, gid3);
            }
            carregar_k_tile(nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3, ka_cur, kb_cur);
        }
    }

    if (wave < 3u && off16 == 0u) {
        lds_m_fin[h_soft] = m_head;
        lds_l_fin[h_soft] = l_head;
    }
    __syncthreads();

    if (grupo < 3u) {
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t g_head = 4u * grupo + r;
            const uint32_t head = hkv * kGqa + g_head;
            const uint64_t idx_hs = (uint64_t(q) * kQsaHq + head) * NSPLIT + split;
            const float l_fin = lds_l_fin[g_head];
            if (isnan(l_fin) || l_fin > 0.0f) {
                *reinterpret_cast<float4*>(tmp_o + idx_hs * 256u + d_wave + uint64_t(off16) * 4u) =
                    make_float4(o_acc[0][r], o_acc[1][r], o_acc[2][r], o_acc[3][r]);
            }
            if (wave == 0u && off16 == 0u) {
                tmp_ml[idx_hs * 2u + 0u] = lds_m_fin[g_head];
                tmp_ml[idx_hs * 2u + 1u] = l_fin;
            }
        }
    }
}

// 4e. QSA Split-KV Fase 2: 1 única wave64 (`Grid = (24, L)`, `Block = 64`, `0 LDS`, `0 barreira`, `float4` em `tmp_o`,
//     `uint2` em `qkv`/`gated_out`, `0 ds_bpermute`, D-R32-1 100% preservado, parametrizado em `NSPLIT in {16, 32, 64}`).
// @llmdoc Frente P2 QSA longo + Ciclo 8A: suporta `NSPLIT=64` (`L<=8`), `NSPLIT=32` (`9<=L<=16`) e `NSPLIT=16` (`L>16`/denso)
//         com reduções DPP wave16/32/64 (`0 ds_bpermute`, `0 LDS`, `0 __syncthreads()`), `float4` em `tmp_o` e contrato D-R32-1.
template <uint32_t NSPLIT = kQsaNSplit>
__global__ __launch_bounds__(64, 8) void kernel_fn_qsa_splitkv_combinar_gate_bf16(
    const float* __restrict__ tmp_o,
    const float* __restrict__ tmp_ml,
    const uint16_t* __restrict__ qkv,  // gate está em `qkv[q, 0:6144]`
    uint16_t* __restrict__ gated_out,  // [L, 6144] BF16
    uint32_t L
) {
    static_assert(NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u, "NSPLIT deve ser 16, 32 ou 64");
    const uint32_t head = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (head >= kQsaHq || q >= L) return;
    const uint32_t lane = threadIdx.x;  // 0..63
    const uint32_t d0 = lane << 2;      // 0, 4, ..., 252

    const uint64_t base_hs = (uint64_t(q) * kQsaHq + head) * NSPLIT;
    const uint2 gate_u2 = *reinterpret_cast<const uint2*>(
        qkv + uint64_t(q) * kQsaQkv + uint64_t(head) * 256u + d0
    );

    constexpr uint64_t kMaskNSplit = (NSPLIT == 64u) ? ~0ULL : ((1ULL << NSPLIT) - 1ULL);
    const bool eh_s = (NSPLIT == 64u) ? true : (lane < NSPLIT);
    float ms = -INFINITY;
    float ls = 0.0f;
    if (eh_s) {
        const float2 ml = *reinterpret_cast<const float2*>(tmp_ml + (base_hs + lane) * 2u);
        ms = ml.x;
        ls = ml.y;
    }
    const bool split_nan = eh_s && (isnan(ms) || isnan(ls));
    const bool ativo = (eh_s && ls > 0.0f);
    const bool algum_nan = (__ballot(split_nan) & kMaskNSplit) != 0ULL;

    float m_glob = -INFINITY;
    if constexpr (NSPLIT == 16u) {
        const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);
        m_glob = ler_lane_f32(m_sw16, 0);
    } else if constexpr (NSPLIT == 32u) {
        const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);
        m_glob = fmax_propagar_nan_f32(ler_lane_f32(m_sw16, 0), ler_lane_f32(m_sw16, 16));
    } else {
        m_glob = reduzir_max_wave64(ativo ? ms : -INFINITY);
    }

    const float w = ativo ? exp2f(ms - m_glob) : 0.0f;
    const bool algum_w_nan = (__ballot(ativo && isnan(w)) & kMaskNSplit) != 0ULL;
    const uint64_t mask_at = __ballot(ativo) & kMaskNSplit;

    float l_tot = 0.0f;
    if constexpr (NSPLIT == 16u) {
        const float l_sw16 = reduzir_soma_subwave16(ativo ? (w * ls) : 0.0f);
        l_tot = ler_lane_f32(l_sw16, 0);
    } else if constexpr (NSPLIT == 32u) {
        const float l_sw16 = reduzir_soma_subwave16(ativo ? (w * ls) : 0.0f);
        l_tot = ler_lane_f32(l_sw16, 0) + ler_lane_f32(l_sw16, 16);
    } else {
        l_tot = reduzir_soma_wave64(ativo ? (w * ls) : 0.0f);
    }

    const bool tem_nan = algum_nan || algum_w_nan || isnan(m_glob) || isnan(l_tot) || (l_tot == 0.0f);
    const float inv_l = tem_nan ? NAN : (1.0f / l_tot);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (!tem_nan) {
        const float* base_o = tmp_o + base_hs * 256u + d0;
        const bool todos_ativos =
            (NSPLIT == 16u) ? (mask_at == 0xffffULL) : ((NSPLIT == 32u) ? (mask_at == 0xffffffffULL) : (mask_at == ~0ULL));
        if (todos_ativos) {
            #pragma unroll 4
            for (uint32_t s = 0u; s < NSPLIT; s += 4u) {
                const float4 v0 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 0u) * 256u);
                const float4 v1 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 1u) * 256u);
                const float4 v2 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 2u) * 256u);
                const float4 v3 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 3u) * 256u);
                const float w0 = ler_lane_f32(w, int(s + 0u));
                const float w1 = ler_lane_f32(w, int(s + 1u));
                const float w2 = ler_lane_f32(w, int(s + 2u));
                const float w3 = ler_lane_f32(w, int(s + 3u));
                o0 = fmaf(w0, v0.x, o0); o1 = fmaf(w0, v0.y, o1); o2 = fmaf(w0, v0.z, o2); o3 = fmaf(w0, v0.w, o3);
                o0 = fmaf(w1, v1.x, o0); o1 = fmaf(w1, v1.y, o1); o2 = fmaf(w1, v1.z, o2); o3 = fmaf(w1, v1.w, o3);
                o0 = fmaf(w2, v2.x, o0); o1 = fmaf(w2, v2.y, o1); o2 = fmaf(w2, v2.z, o2); o3 = fmaf(w2, v2.w, o3);
                o0 = fmaf(w3, v3.x, o0); o1 = fmaf(w3, v3.y, o1); o2 = fmaf(w3, v3.z, o2); o3 = fmaf(w3, v3.w, o3);
            }
        } else {
            uint64_t bits = mask_at;
            while (bits != 0ULL) {
                const uint32_t s = uint32_t(__builtin_ctzll(bits));
                bits &= (bits - 1ULL);
                const float ws = ler_lane_f32(w, int(s));
                const float4 vs = *reinterpret_cast<const float4*>(base_o + uint64_t(s) * 256u);
                o0 = fmaf(ws, vs.x, o0);
                o1 = fmaf(ws, vs.y, o1);
                o2 = fmaf(ws, vs.z, o2);
                o3 = fmaf(ws, vs.w, o3);
            }
        }
    }

    auto aplicar_gate = [&](float o_val, uint16_t g_bf) -> uint16_t {
        const float a_bf = bf16_para_f32(f32_para_bf16_rne(o_val * inv_l));
        const float g_raw = bf16_para_f32(g_bf);
        const float sig = 1.0f / (1.0f + expf(-g_raw));
        return f32_para_bf16_rne(a_bf * sig);
    };
    const uint16_t r0 = aplicar_gate(o0, uint16_t(gate_u2.x));
    const uint16_t r1 = aplicar_gate(o1, uint16_t(gate_u2.x >> 16));
    const uint16_t r2 = aplicar_gate(o2, uint16_t(gate_u2.y));
    const uint16_t r3 = aplicar_gate(o3, uint16_t(gate_u2.y >> 16));
    *reinterpret_cast<uint2*>(gated_out + (uint64_t(q) * kQsaHq + head) * 256u + d0) =
        make_uint2(uint32_t(r0) | (uint32_t(r1) << 16), uint32_t(r2) | (uint32_t(r3) << 16));
}

// 4f. QSA Curto 1-Pass Denso + Gate (`T6-Flash`: `eh_longo < 0`, `pos <= 512 / <= 2048`):
//     Elimina 100% do tráfego HBM3 de `tmp_o`/`tmp_ml` e o 2º lançamento `kernel_fn_qsa_splitkv_combinar_gate_bf16`
//     (`-12` lançamentos/passo no target + `-3` no draft MTP3!), mantendo ordem aritmética **0-ULP bit-idêntica**
//     a `kernel_fn_qsa_splitkv_fase1_batched` + `kernel_fn_qsa_splitkv_combinar_gate_bf16<16u>` e contrato D-R32-1!
//     - `Grid = (24, L)` (`96` CTAs em `T=4`, `192` em `T=8`, `384` em `L=16`, `768` em `L=32`),
//       com `swizzle_xcd8_linear` agrupando `(req, hkv)` por XCD para máximo reuso de `k_cache`/`v_cache` em L2!
//     - `Block = 512` (`8` waves64 = `16` sub-waves32 = `16` splits intra-CTA em `lds_o[16][256]` `16 KiB` +
//       `lds_m[16]` + `lds_l[16]` = `16.512 B <= 32 KiB`, `Occ = 2` -> 2× mais waves em voo vs `fase1_batched`!).
//     - 1 única `__syncthreads()` alcançada por todas as 16 sub-waves (inclusive splits inativos, sem `return` prévio),
//       seguida por Wave 0 (`64` lanes, `d0 = lane * 4`) reduzindo `16` splits via DPP (`0 ds_bpermute`) + gate direto!
// @llmdoc Onda 2 B=1 (`T6-Flash`) QSA denso 1-pass: 1 único lançamento por camada QSA em contexto curto (`<= 2048`),
//         `0` escritas/leituras de `tmp_o`/`tmp_ml`, `16,1 KiB` LDS (`Occ=2`), `0 ds_bpermute`, `<= 128` VGPRs, 0 spill,
//         0-ULP bit-idêntico ao Split-KV denso + preservação estrita D-R32-1 (`NaN`/`+Inf`/`-Inf`/`pos_ini < 0`).
__global__ __launch_bounds__(512, 2) void kernel_fn_qsa_curto_1pass_gate_batched_bf16(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    const uint16_t* __restrict__ qkv,        // gate está em `qkv[q, 0:6144]`
    uint16_t* __restrict__ gated_out,        // [L, 6144] BF16
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T
) {
    const uint32_t L = B * T;
    if (blockIdx.x >= kQsaHq || blockIdx.y >= L) return;

    const uint32_t wg_id = blockIdx.y * kQsaHq + blockIdx.x;
    const uint32_t swz = swizzle_xcd8_linear(wg_id, kQsaHq * L);
    const uint32_t per_rhkv = T * 12u;
    const uint32_t rhkv = swz / per_rhkv;
    const uint32_t rem = swz - rhkv * per_rhkv;
    const uint32_t req = rhkv >> 1;
    const uint32_t hkv = rhkv & 1u;
    const uint32_t j_tok = rem / 12u;
    const uint32_t g = rem - j_tok * 12u;
    const uint32_t q = req * T + j_tok;
    const uint32_t head = hkv * 12u + g;

    const uint32_t tid = threadIdx.x;  // 0..511
    const uint32_t split = tid >> 5;   // 0..15 -> 16 splits intra-CTA em sub-waves32
    const uint32_t l32 = tid & 31u;    // 0..31 -> 8 dims contíguas (`uint4`)
    const uint32_t d_base = l32 << 3;

    __shared__ float lds_o[kQsaNSplit][256];  // 16.384 B
    __shared__ float lds_m[kQsaNSplit];       //     64 B
    __shared__ float lds_l[kQsaNSplit];       //     64 B -> 16.512 B <= 32 KiB (`Occ=2`)

    const int32_t pos_ini_s = pos_por_req[req];
    const uint32_t pos_ini = (pos_ini_s > 0) ? uint32_t(pos_ini_s) : 0u;
    const uint32_t pos_q = pos_ini + j_tok;
    const uint32_t max_toks_pag = pag_stride << 4;
    const uint32_t total_toks_bruto = (pos_ini_s < 0) ? 0u : (pos_q + 1u);
    const uint32_t total_toks = (total_toks_bruto < max_toks_pag) ? total_toks_bruto : max_toks_pag;
    const uint32_t n_splits_ativos =
        (total_toks < 16u) ? 1u
        : ((total_toks < 32u) ? 2u
           : ((total_toks < 64u) ? 4u : ((total_toks < 128u) ? 8u : kQsaNSplit)));

    uint32_t tok_ini = 0u;
    uint32_t tok_fim = 0u;
    bool split_valido = false;
    if (split < n_splits_ativos) {
        tok_ini = (total_toks * split) / n_splits_ativos;
        tok_fim = (total_toks * (split + 1u)) / n_splits_ativos;
        split_valido = (tok_ini < tok_fim);
    }

    if (!split_valido) {
        if (l32 == 0u) {
            lds_m[split] = -INFINITY;
            lds_l[split] = 0.0f;
        }
    } else {
        float q_reg[8];
        float o_reg[8];
        const uint4 rq = *reinterpret_cast<const uint4*>(
            q_rope + (uint64_t(q) * kQsaHq + head) * 256u + d_base
        );
        const uint32_t aq[4] = {rq.x, rq.y, rq.z, rq.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            q_reg[2u * j + 0u] = bf16_para_f32(uint16_t(aq[j])) * kQsaEscalaLog2e;
            q_reg[2u * j + 1u] = bf16_para_f32(uint16_t(aq[j] >> 16)) * kQsaEscalaLog2e;
            o_reg[2u * j + 0u] = 0.0f;
            o_reg[2u * j + 1u] = 0.0f;
        }
        float m_reg = -INFINITY;
        float l_reg = 0.0f;

        const int64_t* pags_req = paginas_por_req + uint64_t(req) * pag_stride;
        const uint64_t off_hkv = uint64_t(hkv) * 256u + d_base;

        auto acumular_par_kv = [&](uint4 rk, uint4 rv) {
            const uint32_t ak[4] = {rk.x, rk.y, rk.z, rk.w};
            const uint32_t av[4] = {rv.x, rv.y, rv.z, rv.w};
            float kf[8], vf[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                kf[2u * j + 0u] = bf16_para_f32(uint16_t(ak[j]));
                kf[2u * j + 1u] = bf16_para_f32(uint16_t(ak[j] >> 16));
                vf[2u * j + 0u] = bf16_para_f32(uint16_t(av[j]));
                vf[2u * j + 1u] = bf16_para_f32(uint16_t(av[j] >> 16));
            }
            float dot = q_reg[0] * kf[0];
            #pragma unroll
            for (uint32_t d = 1u; d < 8u; ++d) {
                dot = fmaf(q_reg[d], kf[d], dot);
            }
            dot = reduzir_soma_subwave32(dot);

            const float m_prev = m_reg;
            const float m_raw = fmax_propagar_nan_f32(m_prev, dot);
            const bool eh_invalido = isnan(m_raw) || (isinf(dot) && dot > 0.0f);
            const float m_new = eh_invalido ? NAN : m_raw;
            const float r_sc = eh_invalido ? NAN : ((m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new));
            const float p = eh_invalido ? NAN : ((dot == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(dot - m_new));
            m_reg = m_new;
            l_reg = fmaf(l_reg, r_sc, p);

            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                o_reg[d] = fmaf(o_reg[d], r_sc, p * vf[d]);
            }
        };

        uint32_t p_log_cache = tok_ini >> 4;
        if (p_log_cache < pag_stride) {
            uint64_t p_fis_cache = uint64_t(pags_req[p_log_cache]) << 4;
            uint64_t slot_cur = p_fis_cache + (tok_ini & 15u);
            uint4 rk_cur = *reinterpret_cast<const uint4*>(k_cache + slot_cur * 512u + off_hkv);
            uint4 rv_cur = *reinterpret_cast<const uint4*>(v_cache + slot_cur * 512u + off_hkv);
            for (uint32_t tok = tok_ini; tok < tok_fim; ++tok) {
                uint4 rk_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 rv_nxt = make_uint4(0u, 0u, 0u, 0u);
                bool tem_nxt = false;
                const uint32_t tok_n = tok + 1u;
                if (tok_n < tok_fim) {
                    const uint32_t p_log_n = tok_n >> 4;
                    if (p_log_n < pag_stride) {
                        if (p_log_n != p_log_cache) {
                            p_log_cache = p_log_n;
                            p_fis_cache = uint64_t(pags_req[p_log_n]) << 4;
                        }
                        const uint64_t slot_n = p_fis_cache + (tok_n & 15u);
                        rk_nxt = *reinterpret_cast<const uint4*>(k_cache + slot_n * 512u + off_hkv);
                        rv_nxt = *reinterpret_cast<const uint4*>(v_cache + slot_n * 512u + off_hkv);
                        tem_nxt = true;
                    }
                }
                acumular_par_kv(rk_cur, rv_cur);
                if (!tem_nxt) break;
                rk_cur = rk_nxt;
                rv_cur = rv_nxt;
            }
        }

        if (isnan(l_reg) || l_reg > 0.0f) {
            *reinterpret_cast<float4*>(&lds_o[split][d_base + 0u]) =
                make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
            *reinterpret_cast<float4*>(&lds_o[split][d_base + 4u]) =
                make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
        }
        if (l32 == 0u) {
            lds_m[split] = m_reg;
            lds_l[split] = l_reg;
        }
    }
    __syncthreads();  // Barreira única: todos os 16 splits intra-CTA prontos em LDS!

    if (tid < 64u) {
        const uint32_t lane = tid;
        const uint32_t d0 = lane << 2;  // 0, 4, ..., 252
        const uint2 gate_u2 = *reinterpret_cast<const uint2*>(
            qkv + uint64_t(q) * kQsaQkv + uint64_t(head) * 256u + d0
        );

        constexpr uint64_t kMask16 = 0xffffULL;
        const bool eh_s = (lane < kQsaNSplit);
        const float ms = eh_s ? lds_m[lane] : -INFINITY;
        const float ls = eh_s ? lds_l[lane] : 0.0f;
        const bool split_nan = eh_s && (isnan(ms) || isnan(ls));
        const bool ativo = (eh_s && ls > 0.0f);
        const bool algum_nan = (__ballot(split_nan) & kMask16) != 0ULL;

        const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);
        const float m_glob = ler_lane_f32(m_sw16, 0);

        const float w = ativo ? exp2f(ms - m_glob) : 0.0f;
        const bool algum_w_nan = (__ballot(ativo && isnan(w)) & kMask16) != 0ULL;
        const uint64_t mask_at = __ballot(ativo) & kMask16;

        const float l_sw16 = reduzir_soma_subwave16(ativo ? (w * ls) : 0.0f);
        const float l_tot = ler_lane_f32(l_sw16, 0);

        const bool tem_nan = algum_nan || algum_w_nan || isnan(m_glob) || isnan(l_tot) || (l_tot == 0.0f);
        const float inv_l = tem_nan ? NAN : (1.0f / l_tot);

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (!tem_nan) {
            if (mask_at == kMask16) {
                #pragma unroll 4
                for (uint32_t s = 0u; s < kQsaNSplit; s += 4u) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&lds_o[s + 0u][d0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&lds_o[s + 1u][d0]);
                    const float4 v2 = *reinterpret_cast<const float4*>(&lds_o[s + 2u][d0]);
                    const float4 v3 = *reinterpret_cast<const float4*>(&lds_o[s + 3u][d0]);
                    const float w0 = ler_lane_f32(w, int(s + 0u));
                    const float w1 = ler_lane_f32(w, int(s + 1u));
                    const float w2 = ler_lane_f32(w, int(s + 2u));
                    const float w3 = ler_lane_f32(w, int(s + 3u));
                    o0 = fmaf(w0, v0.x, o0); o1 = fmaf(w0, v0.y, o1); o2 = fmaf(w0, v0.z, o2); o3 = fmaf(w0, v0.w, o3);
                    o0 = fmaf(w1, v1.x, o0); o1 = fmaf(w1, v1.y, o1); o2 = fmaf(w1, v1.z, o2); o3 = fmaf(w1, v1.w, o3);
                    o0 = fmaf(w2, v2.x, o0); o1 = fmaf(w2, v2.y, o1); o2 = fmaf(w2, v2.z, o2); o3 = fmaf(w2, v2.w, o3);
                    o0 = fmaf(w3, v3.x, o0); o1 = fmaf(w3, v3.y, o1); o2 = fmaf(w3, v3.z, o2); o3 = fmaf(w3, v3.w, o3);
                }
            } else {
                uint64_t bits = mask_at;
                while (bits != 0ULL) {
                    const uint32_t s = uint32_t(__builtin_ctzll(bits));
                    bits &= (bits - 1ULL);
                    const float ws = ler_lane_f32(w, int(s));
                    const float4 vs = *reinterpret_cast<const float4*>(&lds_o[s][d0]);
                    o0 = fmaf(ws, vs.x, o0);
                    o1 = fmaf(ws, vs.y, o1);
                    o2 = fmaf(ws, vs.z, o2);
                    o3 = fmaf(ws, vs.w, o3);
                }
            }
        }

        auto aplicar_gate = [&](float o_val, uint16_t g_bf) -> uint16_t {
            const float a_bf = bf16_para_f32(f32_para_bf16_rne(o_val * inv_l));
            const float g_raw = bf16_para_f32(g_bf);
            const float sig = 1.0f / (1.0f + expf(-g_raw));
            return f32_para_bf16_rne(a_bf * sig);
        };
        const uint16_t r0 = aplicar_gate(o0, uint16_t(gate_u2.x));
        const uint16_t r1 = aplicar_gate(o1, uint16_t(gate_u2.x >> 16));
        const uint16_t r2 = aplicar_gate(o2, uint16_t(gate_u2.y));
        const uint16_t r3 = aplicar_gate(o3, uint16_t(gate_u2.y >> 16));
        *reinterpret_cast<uint2*>(gated_out + (uint64_t(q) * kQsaHq + head) * 256u + d0) =
            make_uint2(uint32_t(r0) | (uint32_t(r1) << 16), uint32_t(r2) | (uint32_t(r3) << 16));
    }
}

// =================================================================================================
// 5. MoE DECODE 100% GPU (`E=512, topk=10, H=2560, I=640, MAX_R_DEC=320`)
// =================================================================================================

// 5a. Roteador Top-10 + Softmax FP32 10× paralelo + Agrupamento por expert em 1 CTA:
//     - `L <= 4`:   `TPG = 64, BLOCK_DIM = 256`  (4 waves, `Occ = 4`, 2 barreiras, 0 `atomicOr`, fast-path `c == 1`);
//     - `5..8`:     `TPG = 32, BLOCK_DIM = 256`  (4 waves, `Occ = 4`, 2 barreiras, 0 `atomicOr`, fast-path `c == 1`);
//     - `9..16`:    `TPG = 64, BLOCK_DIM = 1024` (16 waves = até 16 tokens paralelos, `chaves[8]` `uint32_t`);
//     - `17..32`:   `TPG = 32, BLOCK_DIM = 1024` (16 waves = até 32 tokens paralelos, `chaves[16]` `uint32_t`).
//     Usa chave `uint32_t` (`v_max_u32` 1 ciclo + metade dos shuffles) e softmax paralelo em lanes `0..9`.
template <uint32_t TPG, bool GRAVAR_MASK = true, uint32_t L_CAP_LDS = kMaxLDec>
__device__ __forceinline__ void moe_rotear_fase1_tpg(
    const uint16_t* __restrict__ proj_gate,
    uint32_t* __restrict__ lds_tok_mask,
    int32_t (&lds_top_e)[L_CAP_LDS][12],
    float (&lds_top_w)[L_CAP_LDS][kMoeTopK],
    uint32_t tid,
    uint32_t L,
    uint32_t stride_proj
) {
    static_assert(TPG == 64u || TPG == 32u, "TPG deve ser 64 ou 32");
    constexpr uint32_t ELEMS = kMoeExperts / TPG;  // 8 (TPG=64) ou 16 (TPG=32)
    constexpr uint32_t SHIFT = (TPG == 64u) ? 6u : 5u;
    constexpr uint32_t MASK_L = TPG - 1u;

    const uint32_t sg = tid >> SHIFT;
    const uint32_t lg = tid & MASK_L;
    if (sg >= L) return;

    const uint16_t* row = proj_gate + uint64_t(sg) * stride_proj;
    // Ciclo 6B (vencedor puro): pré-carrega todos os `ELEMS` (`8` ou `16`) `uint16_t` em 1 rajada antes da conversão branchless.
    uint16_t brutos[ELEMS];
    #pragma unroll
    for (uint32_t j = 0u; j < ELEMS; ++j) {
        const uint32_t eid = (j << SHIFT) | lg;
        brutos[j] = row[eid];
    }
    uint32_t chaves[ELEMS];
    #pragma unroll
    for (uint32_t j = 0u; j < ELEMS; ++j) {
        const uint32_t eid = (j << SHIFT) | lg;
        chaves[j] = chave_ord_topk_bf16(brutos[j], eid);
    }

    uint32_t minha_chave = 0u;
    uint32_t chave_top0 = 0u;

    // Onda 5B (0-ULP bit-exato, provado -21.1 us/passo em silício): mantém (t1, t2) locais por lane
    // e só re-varre `ELEMS` quando a lane vencedora esgota `t2` (evita 10 varreduras completas!).
    uint32_t t1 = 0u, t2 = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < ELEMS; ++j) {
        const uint32_t c = chaves[j];
        const bool g1 = (c > t1);
        t2 = g1 ? t1 : ((c > t2) ? c : t2);
        t1 = g1 ? c : t1;
    }

    // Loop Top-10 100% ALU+DPP sem tráfego LDS (`lds_top_e`, `atomicOr` e decode FP32 saem em paralelo fora!).
    #pragma unroll 1
    for (uint32_t k = 0u; k < kMoeTopK; ++k) {
        const uint32_t bc = reduzir_max_u32_dpp<TPG>(t1);
        if (k == 0u) {
            chave_top0 = bc;
        }
        if (lg == k) {
            minha_chave = bc;
        }
        if (k + 1u < kMoeTopK) {
            const bool ganhei = (t1 == bc);
            if (ganhei) {
                t1 = t2;
                t2 = 0u;
            }
            const bool precisa = ganhei && (t1 == 0u);
            if (__any(precisa)) {
                if (precisa) {
                    uint32_t n1 = 0u, n2 = 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < ELEMS; ++j) {
                        const uint32_t c = (chaves[j] < bc) ? chaves[j] : 0u;
                        const bool g1 = (c > n1);
                        n2 = g1 ? n1 : ((c > n2) ? c : n2);
                        n1 = g1 ? c : n1;
                    }
                    t1 = n1;
                    t2 = n2;
                }
            }
        }
    }

    // Grava `lds_top_e` e `atomicOr` em 1 único passo paralelo nas lanes `0..9` (em vez de 10 passos seriais no loop!).
    if (lg < kMoeTopK) {
        const uint32_t meu_e = 0xffffu - (minha_chave & 0xffffu);
        lds_top_e[sg][lg] = int32_t(meu_e);
        if constexpr (GRAVAR_MASK) {
            atomicOr(&lds_tok_mask[meu_e], 1u << sg);
        } else {
            (void)lds_tok_mask;
        }
    }

    // Decodifica 1 única vez fora do laço Top-10 e executa softmax FP32 10× paralelo via DPP (`0 ds_bpermute`).
    const float max_top0 = chave_topk_bf16_para_f32(chave_top0);
    const float meu_top_v = chave_topk_bf16_para_f32(minha_chave);
    const float ex = (lg < kMoeTopK) ? expf(meu_top_v - max_top0) : 0.0f;
    const float soma = reduzir_soma_subwave16(ex);
    if (lg < kMoeTopK) {
        lds_top_w[sg][lg] = ex * (1.0f / soma);
    }
}

template <uint32_t TPG, uint32_t BLOCK_DIM>
__device__ __forceinline__ void moe_rotear_cta0_corpo(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    uint32_t tid,
    uint32_t L,
    uint32_t stride_proj
) {
    static_assert(BLOCK_DIM == 256u || BLOCK_DIM == 512u || BLOCK_DIM == 1024u, "BLOCK_DIM deve ser 256, 512 ou 1024");
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    constexpr uint32_t L_CAP_LDS = (BLOCK_DIM == 256u) ? 4u : ((BLOCK_DIM == 512u) ? 8u : kMaxLDec);
    constexpr uint32_t N_WAVES_SCAN = (BLOCK_DIM == 256u) ? 4u : 8u;

    __shared__ uint32_t lds_tok_mask[kMoeExperts];
    __shared__ int32_t lds_m0[kMoeExperts];
    __shared__ alignas(16) int32_t lds_top_e[L_CAP_LDS][12];
    __shared__ float lds_top_w[L_CAP_LDS][kMoeTopK];
    __shared__ int32_t lds_wave_c[N_WAVES_SCAN];
    __shared__ int32_t lds_wave_t[N_WAVES_SCAN];

    if constexpr (BLOCK_DIM == 256u) {
        lds_tok_mask[tid] = 0u;
        lds_tok_mask[tid + 256u] = 0u;
    } else {
        if (tid < kMoeExperts) {
            lds_tok_mask[tid] = 0u;
        }
    }
    __syncthreads();

    moe_rotear_fase1_tpg<TPG, true, L_CAP_LDS>(
        proj_gate, lds_tok_mask, lds_top_e, lds_top_w, tid, L, stride_proj
    );
    __syncthreads();

    if constexpr (BLOCK_DIM == 256u) {
        // `L <= 4`, `Block = 256` (`Occ = 4`): 2 experts/thread lendo `lds_tok_mask` (2 leituras LDS vs 80!) +
        // scatter O(1) 100% paralelo em `L * 10 <= 40` threads (elimina varredura `for(t)` e loop serial `while(msk)`!).
        const uint32_t e0 = tid << 1;
        const uint32_t e1 = e0 + 1u;
        const int32_t c0 = int32_t(__popc(lds_tok_mask[e0]));
        const int32_t c1 = int32_t(__popc(lds_tok_mask[e1]));
        const int32_t nb0 = (c0 > 0) ? 1 : 0;
        const int32_t nb1 = (c1 > 0) ? 1 : 0;
        const int32_t c_tot = c0 + c1;
        const int32_t nb_tot = nb0 + nb1;

        const int32_t sc = varredura_inclusiva_wave64_i32(c_tot, lane);
        const int32_t st = varredura_inclusiva_wave64_i32(nb_tot, lane);
        if (lane == 63u) {
            lds_wave_c[wave] = sc;
            lds_wave_t[wave] = st;
        }
        __syncthreads();

        int32_t off_c = 0, off_t = 0;
        if (wave >= 1u) { off_c += lds_wave_c[0]; off_t += lds_wave_t[0]; }
        if (wave >= 2u) { off_c += lds_wave_c[1]; off_t += lds_wave_t[1]; }
        if (wave >= 3u) { off_c += lds_wave_c[2]; off_t += lds_wave_t[2]; }

        const int32_t m0_0 = (sc + off_c) - c_tot;
        const int32_t tidx_0 = (st + off_t) - nb_tot;
        const int32_t m0_1 = m0_0 + c0;
        const int32_t tidx_1 = tidx_0 + nb0;

        lds_m0[e0] = m0_0;
        lds_m0[e1] = m0_1;

        if (tid == 255u) {
            *n_tarefas_out = tidx_1 + nb1;
        }
        if (c0 > 0) {
            tarefas_e_out[tidx_0] = int32_t(e0);
            tarefas_m0_out[tidx_0] = m0_0;
            tarefas_cnt_out[tidx_0] = c0;
        }
        if (c1 > 0) {
            tarefas_e_out[tidx_1] = int32_t(e1);
            tarefas_m0_out[tidx_1] = m0_1;
            tarefas_cnt_out[tidx_1] = c1;
        }
        __syncthreads();

        const uint32_t total_rotas = L * kMoeTopK;
        if (tid < total_rotas) {
            const uint32_t t = tid / kMoeTopK;
            const uint32_t k = tid - t * kMoeTopK;
            const uint32_t eid = uint32_t(lds_top_e[t][k]);
            const uint32_t mask_e = lds_tok_mask[eid];
            const uint32_t rank = uint32_t(__popc(mask_e & ((1u << t) - 1u)));
            const int32_t pos = lds_m0[eid] + int32_t(rank);
            tok_ord_out[pos] = int64_t(t);
            w_ord_out[pos] = lds_top_w[t][k];
        }
    } else {
        uint32_t mask = 0u;
        int32_t c = 0;
        int32_t n_blks = 0;
        int32_t sc = 0;
        int32_t st = 0;

        if (tid < kMoeExperts) {
            mask = lds_tok_mask[tid];
            c = int32_t(__popc(mask));
            n_blks = (BLOCK_DIM == 512u) ? ((c > 0) ? 1 : 0) : ((c + 15) >> 4);

            sc = varredura_inclusiva_wave64_i32(c, lane);
            st = varredura_inclusiva_wave64_i32(n_blks, lane);
            if (lane == 63u) {
                lds_wave_c[wave] = sc;
                lds_wave_t[wave] = st;
            }
        }
        __syncthreads();

        if (tid < kMoeExperts) {
            int32_t off_c = 0, off_t = 0;
            #pragma unroll
            for (uint32_t w = 0u; w < 7u; ++w) {
                if (wave > w) {
                    off_c += lds_wave_c[w];
                    off_t += lds_wave_t[w];
                }
            }

            const int32_t m0 = (sc + off_c) - c;
            const int32_t tidx = (st + off_t) - n_blks;
            lds_m0[tid] = m0;

            if (tid == (kMoeExperts - 1u)) {
                *n_tarefas_out = tidx + n_blks;
            }

            if (c > 0) {
                if constexpr (BLOCK_DIM == 512u) {
                    tarefas_e_out[tidx] = int32_t(tid);
                    tarefas_m0_out[tidx] = m0;
                    tarefas_cnt_out[tidx] = c;
                } else {
                    for (int32_t b = 0; b < n_blks; ++b) {
                        const int32_t rem = c - b * 16;
                        tarefas_e_out[tidx + b] = int32_t(tid);
                        tarefas_m0_out[tidx + b] = m0 + b * 16;
                        tarefas_cnt_out[tidx + b] = (rem < 16) ? rem : 16;
                    }
                }
            }
        }
        __syncthreads();

        // Scatter O(1) 100% paralelo nas `L * 10 <= 320` threads (`__popc(mask_e & ((1u << t) - 1u))`).
        const uint32_t total_rotas = L * kMoeTopK;
        if (tid < total_rotas) {
            const uint32_t t = tid / kMoeTopK;
            const uint32_t k = tid - t * kMoeTopK;
            const uint32_t eid = uint32_t(lds_top_e[t][k]);
            const uint32_t mask_e = lds_tok_mask[eid];
            const uint32_t rank = uint32_t(__popc(mask_e & ((1u << t) - 1u)));
            const int32_t pos = lds_m0[eid] + int32_t(rank);
            tok_ord_out[pos] = int64_t(t);
            w_ord_out[pos] = lds_top_w[t][k];
        }
    }
}

template <uint32_t TPG, uint32_t BLOCK_DIM>
__global__ __launch_bounds__(BLOCK_DIM, (BLOCK_DIM == 256u) ? 4 : ((BLOCK_DIM == 512u) ? 2 : 1)) void kernel_fn_moe_rotear_agrupar(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    uint32_t L,
    uint32_t stride_proj
) {
    moe_rotear_cta0_corpo<TPG, BLOCK_DIM>(
        proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
        threadIdx.x, L, stride_proj
    );
}

// 5b. Fusão `shared_silu_mul [I=640]` + `quant_a 1×128 FP8 E4M3FNUZ [K=2560]` em 1 único launch!
//     Grid = (6 * L), Block = 256 (`__launch_bounds__(256, 4)`, 0 LDS, Occ=4, 0 spill):
//     - `bid < L`: `sh_act_out[bid, 0..639] = bf16(silu(gate) * up)`;
//     - `bid >= L`: 5 CTAs/token × 4 waves = 20 blocos K=128 (20 × 128 = 2560 exato).
__global__ __launch_bounds__(256, 4) void kernel_fn_moe_shared_silu_e_quant_a_bf16(
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ sh_act_out,
    const uint16_t* __restrict__ mixed_bf16,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out,
    uint32_t L,
    uint32_t stride_shgu
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (bid < L) {
        const uint16_t* row = sh_gu + uint64_t(bid) * stride_shgu;
        uint16_t* dst = sh_act_out + uint64_t(bid) * kMoeInter;
        for (uint32_t d = tid; d < kMoeInter; d += 256u) {
            const float g = bf16_para_f32(row[d]);
            const float u = bf16_para_f32(row[kMoeInter + d]);
            const float s = g * (1.0f / (1.0f + expf(-g)));
            dst[d] = f32_para_bf16_rne(s * u);
        }
        return;
    }

    const uint32_t idx = bid - L;
    const uint32_t tok = idx / 5u;
    if (tok >= L) return;
    const uint32_t grp5 = idx - tok * 5u;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t kb = grp5 * 4u + wave;  // 0..19 (20 blocos de 128 = 2560)

    const uint16_t* src = mixed_bf16 + uint64_t(tok) * kOculto + uint64_t(kb) * 128u;
    const float x0 = bf16_para_f32(src[lane]);
    const float x1 = bf16_para_f32(src[lane + 64u]);

    uint8_t* dst = a_fp8_out + uint64_t(tok) * kOculto + uint64_t(kb) * 128u;
    quantizar_par_fp8_fnuz_1x128(
        x0, x1, lane, &sa_out[uint64_t(tok) * 20u + kb], &dst[lane], &dst[lane + 64u]
    );
}

// 5a+5b. Macro-Kernel MoE FUSED (`rotear_agrupar` no CTA 0 || `shared_silu_mul + quant_a` nos CTAs 1..6*L em paralelo!):
//        Em `L <= 8` (`Block=256, Occ=4`), 0 waves desperdiçadas nos CTAs `1..6*L`, apenas 2 barreiras e fast-path `c == 1`.
//        Em `9 <= L <= 32` (`Block=1024`), chave `uint32_t` (`v_max_u32`) + softmax 10× paralelo em lanes `0..9`.
template <uint32_t TPG, uint32_t BLOCK_DIM>
__global__ __launch_bounds__(BLOCK_DIM, (BLOCK_DIM == 256u) ? 4 : ((BLOCK_DIM == 512u) ? 2 : 1)) void kernel_fn_moe_rotear_silu_quant_a(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ sh_act_out,
    const uint16_t* __restrict__ mixed_bf16,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out,
    uint32_t L,
    uint32_t stride_proj,
    uint32_t stride_shgu
) {
    static_assert(BLOCK_DIM == 256u || BLOCK_DIM == 512u || BLOCK_DIM == 1024u, "BLOCK_DIM deve ser 256, 512 ou 1024");
    const uint32_t tid = threadIdx.x;

    if (blockIdx.x == 0u) {
        moe_rotear_cta0_corpo<TPG, BLOCK_DIM>(
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            tid, L, stride_proj
        );
        return;
    }

    // CTAs `1..6*L`: executam `shared_silu_mul` + `quant_a 1×128 FP8` em paralelo nas outras CUs!
    if (tid >= 256u) return;
    const uint32_t bid = blockIdx.x - 1u;
    if (bid < L) {
        const uint16_t* row = sh_gu + uint64_t(bid) * stride_shgu;
        uint16_t* dst = sh_act_out + uint64_t(bid) * kMoeInter;
        for (uint32_t d = tid; d < kMoeInter; d += 256u) {
            const float g = bf16_para_f32(row[d]);
            const float u = bf16_para_f32(row[kMoeInter + d]);
            const float s = g * (1.0f / (1.0f + expf(-g)));
            dst[d] = f32_para_bf16_rne(s * u);
        }
        return;
    }

    const uint32_t idx = bid - L;
    const uint32_t tok = idx / 5u;
    if (tok >= L) return;
    const uint32_t grp5 = idx - tok * 5u;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t kb = grp5 * 4u + wave;

    const uint16_t* src = mixed_bf16 + uint64_t(tok) * kOculto + uint64_t(kb) * 128u;
    const float x0 = bf16_para_f32(src[lane]);
    const float x1 = bf16_para_f32(src[lane + 64u]);

    uint8_t* dst = a_fp8_out + uint64_t(tok) * kOculto + uint64_t(kb) * 128u;
    quantizar_par_fp8_fnuz_1x128(
        x0, x1, lane, &sa_out[uint64_t(tok) * 20u + kb], &dst[lane], &dst[lane + 64u]
    );
}

// 5c. MoE Decode Gate+Up+SiLU+Quant FP8 indireto Split-K=2 (`L > 16`, `Block = 256`, `Occ = 4`, 16 KiB LDS, 0 spill!).
//     Opera diretamente sobre `w13_weight [512, 1280, 2560]` (`shuffle16x16`) e `w13_weight_scale [512, 10, 20]`.
//     Grid = (5, max_blocos) -> 5 blocos de 128 colunas (= 640).
__global__ __launch_bounds__(256, 4) void kernel_fn_moe_decode_gate_up_fp8(
    const uint8_t* __restrict__ mixed_fp8,
    const float* __restrict__ s_mixed,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    uint8_t* __restrict__ inter_fp8,
    float* __restrict__ s_inter
) {
    const int32_t tid_bloco = int32_t(blockIdx.y);
    if (tid_bloco >= *n_tarefas_ptr) return;

    const uint32_t g_i = blockIdx.x;  // 0..4
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;  // 1..16

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;     // 0..3
    const uint32_t w_n = wave >> 1;     // 0..1 -> 64 colunas (4 tiles N de 16)
    const uint32_t w_k = wave & 1u;     // 0..1 -> Split-K=2 (10 blocos K de 128 cada)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    constexpr uint32_t K = 2560u;
    constexpr uint32_t N_W13 = 1280u;
    constexpr uint32_t NK = 20u;
    constexpr uint32_t NI = 5u;
    constexpr uint32_t K_BLKS = 80u;    // 2560 / 32

    const bool ra_ok = (off16 < cnt_blk);
    const uint32_t ra_tok = ra_ok ? uint32_t(tok_ord[m0_blk + off16]) : 0u;

    uint32_t sa_tok[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t row_loc = 4u * grupo + reg;
        sa_tok[reg] = (row_loc < cnt_blk) ? uint32_t(tok_ord[m0_blk + row_loc]) : 0u;
    }

    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;
    const uint32_t nb_g_base = g_i * 8u + w_n * 4u;
    const uint32_t nb_u_base = 40u + nb_g_base;
    const uint8_t* w13_lane = w13_e + uint64_t(sub) * 512u + uint64_t(half16) * 256u + uint64_t(off16) * 16u;
    constexpr uint64_t kStrideNbW13 = uint64_t(K_BLKS) * 512u;

    F32x4 acc_g[4];
    F32x4 acc_u[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto carregar_bloco_w13_u4_nt = [&](uint32_t nb, uint32_t kb_i, uint4 (&dst)[2]) {
        const uint8_t* base = w13_lane + uint64_t(nb) * kStrideNbW13 + uint64_t(kb_i) * 2048u;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(base + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(base + 1024u));
    };

    uint4 fg[2];
    uint4 fu[2];
    const uint32_t kb_ini = w_k * 10u;
    carregar_bloco_w13_u4_nt(nb_g_base, kb_ini, fg);

    #pragma unroll 1
    for (uint32_t it = 0u; it < 10u; ++it) {
        const uint32_t kb_idx = kb_ini + it;
        const uint32_t kb = kb_idx * 128u;
        long long fa[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t col = kb + p * 32u + grupo * 8u;
            fa[p] = ra_ok ? *reinterpret_cast<const long long*>(mixed_fp8 + uint64_t(ra_tok) * K + col) : 0LL;
        }
        const float sw_g = sw_g_ptr[kb_idx];
        const float sw_u = sw_u_ptr[kb_idx];
        float sg[4];
        float su[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t row_loc = 4u * grupo + reg;
            const float sa_r = (row_loc < cnt_blk) ? s_mixed[uint64_t(sa_tok[reg]) * NK + kb_idx] : 0.0f;
            sg[reg] = sa_r * sw_g;
            su[reg] = sa_r * sw_u;
        }

        // Ping-pong Gate/Up 128-bit `carregar_u4_nt` (2× menos VMEM, 1024 B/wave coalescidos) + `ds_swizzle` 0 LDS.
        #pragma unroll
        for (uint32_t tn = 0u; tn < 4u; ++tn) {
            carregar_bloco_w13_u4_nt(nb_u_base + tn, kb_idx, fu);

            F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fg[0], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pg, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fg[1], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pg, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g[tn][reg] = fmaf(pg[reg], sg[reg], acc_g[tn][reg]);
            }

            if (tn + 1u < 4u) {
                carregar_bloco_w13_u4_nt(nb_g_base + tn + 1u, kb_idx, fg);
            } else if (it + 1u < 10u) {
                carregar_bloco_w13_u4_nt(nb_g_base, kb_ini + it + 1u, fg);
            }

            F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            desempacotar_par_w_fp8_swiz(fu[0], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pu, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fu[1], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pu, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_u[tn][reg] = fmaf(pu[reg], su[reg], acc_u[tn][reg]);
            }
        }
    }

    __shared__ float lds_g[2][8][128];
    __shared__ float lds_u[2][8][128];

    const uint32_t n_metades = (cnt_blk > 8u) ? 2u : 1u;
    for (uint32_t metade = 0u; metade < n_metades; ++metade) {
        const uint32_t r_base = metade * 8u;
        const uint32_t n_linhas = (cnt_blk - r_base < 8u) ? (cnt_blk - r_base) : 8u;
        const bool esta_metade = (grupo >= metade * 2u) && (grupo < metade * 2u + 2u);
        if (esta_metade) {
            const uint32_t g_loc = grupo - metade * 2u;
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t col_loc = w_n * 64u + tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t r_loc = g_loc * 4u + reg;
                    if (r_loc < n_linhas) {
                        lds_g[w_k][r_loc][col_loc] = acc_g[tn][reg];
                        lds_u[w_k][r_loc][col_loc] = acc_u[tn][reg];
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t r_loc = wave; r_loc < n_linhas; r_loc += 4u) {
            const uint32_t c0 = lane;
            const uint32_t c1 = lane + 64u;
            const float g0 = lds_g[0][r_loc][c0] + lds_g[1][r_loc][c0];
            const float u0 = lds_u[0][r_loc][c0] + lds_u[1][r_loc][c0];
            const float g1 = lds_g[0][r_loc][c1] + lds_g[1][r_loc][c1];
            const float u1 = lds_u[0][r_loc][c1] + lds_u[1][r_loc][c1];
            const float x0 = (g0 * (1.0f / (1.0f + expf(-g0)))) * u0;
            const float x1 = (g1 * (1.0f / (1.0f + expf(-g1)))) * u1;

            const uint32_t row_glob = m0_blk + r_base + r_loc;
            uint8_t* dst = inter_fp8 + uint64_t(row_glob) * kMoeInter + uint64_t(g_i) * 128u;
            quantizar_par_fp8_fnuz_1x128(
                x0, x1, lane, &s_inter[uint64_t(row_glob) * NI + g_i], &dst[c0], &dst[c1]
            );
        }
        if (metade + 1u < n_metades) __syncthreads();
    }
}

// 5d. MoE Decode Gate+Up+SiLU+Quant FP8 indireto Split-K=4 (`L <= 32`: B=4/B=8 com padrão `MAX_L=8`, `Block = 512`,
//     16 KiB LDS, `Occ=2`, 0 spill!). 2×Split-N × 4×Split-K (8 waves/CTA, 5 iterações K por wave, redução exata em
//     `lds_g/lds_u[4][4][128]`).
// @llmdoc Salto v14 (Wave 7A): `swizzle_xcd8_linear(wg_id, total_ativos)` sobre `total_ativos = min(*n_tarefas_ptr,
//         gridDim.y) * NI` garante balanceamento uniforme nos 8 XCDs (0 XCD ocioso quando `n_ativos < gridDim.y`) e
//         reagrupa as 5 fatias N do mesmo expert no mesmo XCD (5× reuso L2 de `mixed_fp8`/`s_mixed`/`tok_ord`),
//         `readfirstlane` em `wave` (escalas `sw_g`/`sw_u` em SMEM `s_load_dword` e bases `w13` em SGPR sem
//         `v_mad_u64_u32`), prefetch NT `fg` disparado antes de `tok_ord` (elimina 5 `vmcnt(0)` seriais no prólogo),
//         bloco único `if (ra_ok)` + fast-path `row_base + 3 < cnt_blk` (reduz `saveexec`), escrita LDS linear sem
//         branches por `reg`, leitura `float2` (`2*lane`, 0 bank conflict vs `ds_read2st64_b32`) e
//         `global_store_short` coalescido em `inter_fp8` (100% lossless, `0 ds_bpermute`, `<= 128 VGPRs`, 0 spill).
__global__ __launch_bounds__(512, 2) void kernel_fn_moe_decode_gate_up_sk4_fp8(
    const uint8_t* __restrict__ mixed_fp8,
    const float* __restrict__ s_mixed,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    uint8_t* __restrict__ inter_fp8,
    float* __restrict__ s_inter
) {
    constexpr uint32_t K = 2560u;
    constexpr uint32_t N_W13 = 1280u;
    constexpr uint32_t NK = 20u;
    constexpr uint32_t NI = 5u;
    constexpr uint32_t K_BLKS = 80u;
    constexpr uint64_t kStrideNbW13 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * NI;
    const uint32_t wg_id = blockIdx.y * NI + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / NI;

    const uint32_t g_i = swz_id - tid_bloco * NI;  // 0..4
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..7 (SGPR!)
    const uint32_t w_n = wave >> 2;                                   // 0..1 -> 64 colunas (SGPR!)
    const uint32_t w_k = wave & 3u;                                   // 0..3 -> Split-K=4 (5 blocos K de 128, SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;

    const uint32_t kb_ini = w_k * 5u;
    const uint32_t nb_g_base = g_i * 8u + w_n * 4u;
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const uint8_t* w13_g_base = w13_e + uint64_t(nb_g_base) * kStrideNbW13 + uint64_t(kb_ini) * 2048u;
    const uint8_t* w13_u_base = w13_g_base + uint64_t(40u) * kStrideNbW13;
    const uint32_t off_w13_lane = sub * 512u + half16 * 256u + off16 * 16u;

    auto carregar_bloco_w13_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 1024u));
    };

    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;

    // Carrega `tok_ord` (L2) ANTES do prefetch NT de `w13` (`fg`):
    // elimina `s_waitcnt vmcnt(0)` no prólogo travado em HBM3 antes de emitir `fa`/`sa`!
    const bool ra_ok = (off16 < cnt_blk);
    const int64_t* tok_base = tok_ord + m0_blk;
    uint32_t ra_tok = 0u;
    if (ra_ok) ra_tok = uint32_t(tok_base[off16]);

    const uint32_t row_base = 4u * grupo;
    const bool grp_cheio = (row_base + 3u < cnt_blk);
    uint32_t sa_tok[4] = {0u, 0u, 0u, 0u};
    if (grp_cheio) {
        sa_tok[0] = uint32_t(tok_base[row_base + 0u]);
        sa_tok[1] = uint32_t(tok_base[row_base + 1u]);
        sa_tok[2] = uint32_t(tok_base[row_base + 2u]);
        sa_tok[3] = uint32_t(tok_base[row_base + 3u]);
    } else if (row_base < cnt_blk) {
        sa_tok[0] = uint32_t(tok_base[row_base + 0u]);
        if (row_base + 1u < cnt_blk) sa_tok[1] = uint32_t(tok_base[row_base + 1u]);
        if (row_base + 2u < cnt_blk) sa_tok[2] = uint32_t(tok_base[row_base + 2u]);
    }

    const uint32_t ra_off_a = ra_tok * K + grupo * 8u;
    uint32_t sa_off[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_off[reg] = sa_tok[reg] * NK;
    }

    auto carregar_sa_it = [&](uint32_t kb_i, float (&dst)[4]) {
        const float* s_mixed_k = s_mixed + kb_i;
        dst[0] = 0.0f;
        dst[1] = 0.0f;
        dst[2] = 0.0f;
        dst[3] = 0.0f;
        if (grp_cheio) {
            dst[0] = s_mixed_k[sa_off[0]];
            dst[1] = s_mixed_k[sa_off[1]];
            dst[2] = s_mixed_k[sa_off[2]];
            dst[3] = s_mixed_k[sa_off[3]];
        } else if (row_base < cnt_blk) {
            dst[0] = s_mixed_k[sa_off[0]];
            if (row_base + 1u < cnt_blk) dst[1] = s_mixed_k[sa_off[1]];
            if (row_base + 2u < cnt_blk) dst[2] = s_mixed_k[sa_off[2]];
        }
    };

    // Ciclo 2 (Alavanca 2): L2-before-NT em TODAS as 5 iterações `it = 0..4` com double-buffer `fa_nxt` + escalas SMEM diretas!
    float sa_r[4];
    carregar_sa_it(kb_ini, sa_r);
    long long fa[4] = {0LL, 0LL, 0LL, 0LL};
    if (ra_ok) {
        const uint8_t* a_ptr0 = mixed_fp8 + uint64_t(kb_ini) * 128u + ra_off_a;
        fa[0] = *reinterpret_cast<const long long*>(a_ptr0 + 0u);
        fa[1] = *reinterpret_cast<const long long*>(a_ptr0 + 32u);
        fa[2] = *reinterpret_cast<const long long*>(a_ptr0 + 64u);
        fa[3] = *reinterpret_cast<const long long*>(a_ptr0 + 96u);
    }

    asm volatile("" ::: "memory");
    uint4 fg[2];
    uint4 fu[2];
    carregar_bloco_w13_u4_nt(w13_g_base, fg);

    F32x4 acc_g[4];
    F32x4 acc_u[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint8_t* w13_g_it = w13_g_base;
    const uint8_t* w13_u_it = w13_u_base;

    #pragma unroll 1
    for (uint32_t it = 0u; it < 5u; ++it) {
        const uint32_t kb_idx = kb_ini + it;
        const float sw_g = sw_g_ptr[kb_idx];
        const float sw_u = sw_u_ptr[kb_idx];
        float sg[4];
        float su[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            sg[reg] = sa_r[reg] * sw_g;
            su[reg] = sa_r[reg] * sw_u;
        }

        long long fa_nxt[4] = {0LL, 0LL, 0LL, 0LL};

        // Ping-pong Gate/Up 128-bit `carregar_u4_nt` + `ds_swizzle` (`0 ds_bpermute`, `<= 128 VGPRs`, `0` spill).
        #pragma unroll
        for (uint32_t tn = 0u; tn < 4u; ++tn) {
            carregar_bloco_w13_u4_nt(w13_u_it + uint64_t(tn) * kStrideNbW13, fu);

            F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fg[0], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pg, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fg[1], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pg, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g[tn][reg] = fmaf(pg[reg], sg[reg], acc_g[tn][reg]);
            }

            if (tn + 1u < 4u) {
                carregar_bloco_w13_u4_nt(w13_g_it + uint64_t(tn + 1u) * kStrideNbW13, fg);
            } else if (it + 1u < 5u) {
                // Dispara `sa_r` e `fa_nxt` (L2!) ANTES de `fg` NT de `it+1` e sobrepõe 100% às 4 MFMAs de `fu[3]`!
                carregar_sa_it(kb_idx + 1u, sa_r);
                if (ra_ok) {
                    const uint8_t* a_ptr = mixed_fp8 + uint64_t(kb_idx + 1u) * 128u + ra_off_a;
                    fa_nxt[0] = *reinterpret_cast<const long long*>(a_ptr + 0u);
                    fa_nxt[1] = *reinterpret_cast<const long long*>(a_ptr + 32u);
                    fa_nxt[2] = *reinterpret_cast<const long long*>(a_ptr + 64u);
                    fa_nxt[3] = *reinterpret_cast<const long long*>(a_ptr + 96u);
                }
                asm volatile("" ::: "memory");
                carregar_bloco_w13_u4_nt(w13_g_it + 2048u, fg);
            }

            F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            desempacotar_par_w_fp8_swiz(fu[0], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pu, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fu[1], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pu, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_u[tn][reg] = fmaf(pu[reg], su[reg], acc_u[tn][reg]);
            }
        }
        if (it + 1u < 5u) {
            fa[0] = fa_nxt[0];
            fa[1] = fa_nxt[1];
            fa[2] = fa_nxt[2];
            fa[3] = fa_nxt[3];
        }
        w13_g_it += 2048u;
        w13_u_it += 2048u;
    }

    __shared__ alignas(16) float lds_g[4][4][128];
    __shared__ alignas(16) float lds_u[4][4][128];

    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t col_loc = w_n * 64u + tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_g[w_k][reg][col_loc] = acc_g[tn][reg];
                    lds_u[w_k][reg][col_loc] = acc_u[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave < n_linhas) {
            const uint32_t r_loc = wave;
            const float2 g_s0 = reinterpret_cast<const float2*>(lds_g[0][r_loc])[lane];
            const float2 g_s1 = reinterpret_cast<const float2*>(lds_g[1][r_loc])[lane];
            const float2 g_s2 = reinterpret_cast<const float2*>(lds_g[2][r_loc])[lane];
            const float2 g_s3 = reinterpret_cast<const float2*>(lds_g[3][r_loc])[lane];
            const float2 u_s0 = reinterpret_cast<const float2*>(lds_u[0][r_loc])[lane];
            const float2 u_s1 = reinterpret_cast<const float2*>(lds_u[1][r_loc])[lane];
            const float2 u_s2 = reinterpret_cast<const float2*>(lds_u[2][r_loc])[lane];
            const float2 u_s3 = reinterpret_cast<const float2*>(lds_u[3][r_loc])[lane];

            const float g0 = (g_s0.x + g_s1.x) + (g_s2.x + g_s3.x);
            const float g1 = (g_s0.y + g_s1.y) + (g_s2.y + g_s3.y);
            const float u0 = (u_s0.x + u_s1.x) + (u_s2.x + u_s3.x);
            const float u1 = (u_s0.y + u_s1.y) + (u_s2.y + u_s3.y);
            const float x0 = (g0 * (1.0f / (1.0f + expf(-g0)))) * u0;
            const float x1 = (g1 * (1.0f / (1.0f + expf(-g1)))) * u1;

            const uint32_t row_glob = m0_blk + r_base + r_loc;
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(
                inter_fp8 + uint64_t(row_glob) * kMoeInter + uint64_t(g_i) * 128u
            );
            quantizar_par_fp8_fnuz_1x128_u16(
                x0, x1, lane, &s_inter[uint64_t(row_glob) * NI + g_i], &dst_u16[lane]
            );
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5d-sk8. MoE Decode Gate+Up+SiLU+Quant FP8 indireto 16-waves balanceado 4×Split-N × 4×Split-K (`L <= 4`, `max_blocos <= 40`):
//         Block = 1024 (16 waves/CTA = 4 waves/SIMD), 2 tiles N (32 cols) × 5 blocos K contíguos exatos por wave (`20/4 = 5.0`
//         vs `2..3` desbalanceado -> -16,7% caminho crítico!), 16 KiB LDS (metade!) e redução 4-way determinística, 0 spill!
__global__ __launch_bounds__(1024, 1) void kernel_fn_moe_decode_gate_up_sk8_fp8(
    const uint8_t* __restrict__ mixed_fp8,
    const float* __restrict__ s_mixed,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    uint8_t* __restrict__ inter_fp8,
    float* __restrict__ s_inter
) {
    constexpr uint32_t K = 2560u;
    constexpr uint32_t N_W13 = 1280u;
    constexpr uint32_t NK = 20u;
    constexpr uint32_t NI = 5u;
    constexpr uint32_t K_BLKS = 80u;
    constexpr uint64_t kStrideNbW13 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * NI;
    const uint32_t wg_id = blockIdx.y * NI + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / NI;
    const uint32_t g_i = swz_id - tid_bloco * NI;  // 0..4

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t w_n = wave >> 2;                                                  // 0..3 -> 32 cols (SGPR!)
    const uint32_t w_k = wave & 3u;                                                  // 0..3 -> Split-K=4 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;

    const uint32_t kb_ini = w_k * 5u;
    const uint32_t nb_g_base = g_i * 8u + w_n * 2u;
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const uint8_t* w13_g_base = w13_e + uint64_t(nb_g_base) * kStrideNbW13 + uint64_t(kb_ini) * 2048u;
    const uint8_t* w13_u_base = w13_g_base + uint64_t(40u) * kStrideNbW13;
    const uint32_t off_w13_lane = sub * 512u + half16 * 256u + off16 * 16u;

    auto carregar_bloco_w13_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 1024u));
    };

    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;

    const bool ra_ok = (off16 < cnt_blk);
    const int64_t* tok_base = tok_ord + m0_blk;
    const uint32_t ra_tok = uint32_t(tok_base[ra_ok ? off16 : 0u]);

    const uint32_t row_base = 4u * grupo;
    uint32_t sa_tok[4];
    uint32_t row_ok_mask = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t rl = row_base + reg;
        const bool ok = (rl < cnt_blk);
        if (ok) row_ok_mask |= (1u << reg);
        sa_tok[reg] = uint32_t(tok_base[ok ? rl : 0u]);
    }
    const uint32_t ra_off_a = ra_tok * K + grupo * 8u;
    uint32_t sa_off[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_off[reg] = sa_tok[reg] * NK;
    }

    auto carregar_sa_it = [&](uint32_t kb_i, float (&dst)[4]) {
        const float* s_mixed_k = s_mixed + kb_i;
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const float v = s_mixed_k[sa_off[reg]];
            dst[reg] = ((row_ok_mask & (1u << reg)) != 0u) ? v : 0.0f;
        }
    };

    // L2-before-NT: dispara `sa_r` e `fa_cur` (L2) ANTES do prefetch NT de `w13` (`fg`)!
    float sa_r[4];
    carregar_sa_it(kb_ini, sa_r);
    long long fa_cur[4];
    {
        const uint8_t* a_row_ptr = mixed_fp8 + uint64_t(kb_ini) * 128u + ra_off_a;
        fa_cur[0] = ra_ok ? *reinterpret_cast<const long long*>(a_row_ptr + 0u) : 0LL;
        fa_cur[1] = ra_ok ? *reinterpret_cast<const long long*>(a_row_ptr + 32u) : 0LL;
        fa_cur[2] = ra_ok ? *reinterpret_cast<const long long*>(a_row_ptr + 64u) : 0LL;
        fa_cur[3] = ra_ok ? *reinterpret_cast<const long long*>(a_row_ptr + 96u) : 0LL;
    }
    asm volatile("" ::: "memory");

    uint4 fg[2];
    uint4 fu[2];
    carregar_bloco_w13_u4_nt(w13_g_base, fg);

    F32x4 acc_g[2];
    F32x4 acc_u[2];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 2u; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint8_t* w13_g_it = w13_g_base;
    const uint8_t* w13_u_it = w13_u_base;

    #pragma unroll 1
    for (uint32_t it = 0u; it < 5u; ++it) {
        const uint32_t kb_idx = kb_ini + it;
        const float sw_g = sw_g_ptr[kb_idx];
        const float sw_u = sw_u_ptr[kb_idx];
        float sg[4];
        float su[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            sg[reg] = sa_r[reg] * sw_g;
            su[reg] = sa_r[reg] * sw_u;
        }
        long long fa_nxt[4] = {0LL, 0LL, 0LL, 0LL};

        #pragma unroll
        for (uint32_t tn = 0u; tn < 2u; ++tn) {
            carregar_bloco_w13_u4_nt(w13_u_it + uint64_t(tn) * kStrideNbW13, fu);

            F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fg[0], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[0], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[1], wb1, pg, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fg[1], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[2], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[3], wb1, pg, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g[tn][reg] = fmaf(pg[reg], sg[reg], acc_g[tn][reg]);
            }

            if (tn == 0u) {
                carregar_bloco_w13_u4_nt(w13_g_it + kStrideNbW13, fg);
            } else if (it + 1u < 5u) {
                carregar_sa_it(kb_idx + 1u, sa_r);
                if (ra_ok) {
                    const uint8_t* a_nxt = mixed_fp8 + uint64_t(kb_idx + 1u) * 128u + ra_off_a;
                    fa_nxt[0] = *reinterpret_cast<const long long*>(a_nxt + 0u);
                    fa_nxt[1] = *reinterpret_cast<const long long*>(a_nxt + 32u);
                    fa_nxt[2] = *reinterpret_cast<const long long*>(a_nxt + 64u);
                    fa_nxt[3] = *reinterpret_cast<const long long*>(a_nxt + 96u);
                }
                asm volatile("" ::: "memory");
                carregar_bloco_w13_u4_nt(w13_g_it + 2048u, fg);
            }

            F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            desempacotar_par_w_fp8_swiz(fu[0], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[0], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[1], wb1, pu, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fu[1], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[2], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa_cur[3], wb1, pu, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_u[tn][reg] = fmaf(pu[reg], su[reg], acc_u[tn][reg]);
            }
        }
        if (it + 1u < 5u) {
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) fa_cur[p] = fa_nxt[p];
        }
        w13_g_it += 2048u;
        w13_u_it += 2048u;
    }

    __shared__ alignas(16) float lds_g[4][4][128];
    __shared__ alignas(16) float lds_u[4][4][128];

    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 2u; ++tn) {
                const uint32_t col_loc = w_n * 32u + tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_g[w_k][reg][col_loc] = acc_g[tn][reg];
                    lds_u[w_k][reg][col_loc] = acc_u[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave < n_linhas) {
            const uint32_t r_loc = wave;
            const float2 g_s0 = reinterpret_cast<const float2*>(lds_g[0][r_loc])[lane];
            const float2 g_s1 = reinterpret_cast<const float2*>(lds_g[1][r_loc])[lane];
            const float2 g_s2 = reinterpret_cast<const float2*>(lds_g[2][r_loc])[lane];
            const float2 g_s3 = reinterpret_cast<const float2*>(lds_g[3][r_loc])[lane];
            const float2 u_s0 = reinterpret_cast<const float2*>(lds_u[0][r_loc])[lane];
            const float2 u_s1 = reinterpret_cast<const float2*>(lds_u[1][r_loc])[lane];
            const float2 u_s2 = reinterpret_cast<const float2*>(lds_u[2][r_loc])[lane];
            const float2 u_s3 = reinterpret_cast<const float2*>(lds_u[3][r_loc])[lane];

            const float g0 = (g_s0.x + g_s1.x) + (g_s2.x + g_s3.x);
            const float g1 = (g_s0.y + g_s1.y) + (g_s2.y + g_s3.y);
            const float u0 = (u_s0.x + u_s1.x) + (u_s2.x + u_s3.x);
            const float u1 = (u_s0.y + u_s1.y) + (u_s2.y + u_s3.y);
            const float x0 = (g0 * (1.0f / (1.0f + expf(-g0)))) * u0;
            const float x1 = (g1 * (1.0f / (1.0f + expf(-g1)))) * u1;

            const uint32_t row_glob = m0_blk + r_base + r_loc;
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(
                inter_fp8 + uint64_t(row_glob) * kMoeInter + uint64_t(g_i) * 128u
            );
            quantizar_par_fp8_fnuz_1x128_u16(
                x0, x1, lane, &s_inter[uint64_t(row_glob) * NI + g_i], &dst_u16[lane]
            );
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5d-ter. MoE Decode Gate+Up+SiLU FP8 Split-N=40 × Split-K=5 gravando `inter_f32 [R, 640]` (FP32 residente em L2):
//         Grid = (40, max_blocos) -> 40 tiles N de 16 cols (= 640); com 10 experts ativos -> 400..1600 CTAs (100% das 304 CUs!).
//         Block = 320 (5 waves64 -> Split-K=5, 4 grupos K=128 = 512 elementos/wave, 16 MFMAs gate + 16 MFMAs up),
//         `carregar_u4_nt` 128-bit + `ds_swizzle_b32(0x401F)`, guarda `ra_ok ? load : 0` poupando banda L2 em linhas inativas,
//         2.560 B LDS (`Occ=4`), 1 única barreira `__syncthreads()` em `L <= 4`, 0 spill.
// @llmdoc Salto v10 (ABI v3): funde `gate_up` com saída FP32 para consumo direto por `down_scatter_n64_f32_fp8`,
//         eliminando 100% da quantização separada em `L <= 4` (`FLASH_MOE_SN40_SK5=1`). Nota numérica: redução FP32
//         Split-K=5 (`((p0+p1)+(p2+p3))+p4`) tem ordem associativa distinta de `sk8`/`sk4`/`sk2`.
__global__ __launch_bounds__(320, 4) void kernel_fn_moe_decode_gate_up_sn40_sk5_fp8(
    const uint8_t* __restrict__ mixed_fp8,
    const float* __restrict__ s_mixed,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ inter_f32
) {
    constexpr uint32_t K = 2560u;
    constexpr uint32_t I_MOE = 640u;
    constexpr uint32_t N_W13 = 1280u;
    constexpr uint32_t NK = 20u;
    constexpr uint32_t NI = 5u;
    constexpr uint32_t N_SUB = 40u;
    constexpr uint32_t K_BLKS = 80u;    // 2560 / 32
    constexpr uint64_t kStrideNbW13 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * N_SUB;
    const uint32_t wg_id = blockIdx.y * N_SUB + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / N_SUB;
    const uint32_t sub_n = swz_id - tid_bloco * N_SUB;  // 0..39 -> 40 × 16 = 640

    const uint32_t g_i = sub_n >> 3;    // 0..4 -> bloco de escala 128
    const uint32_t col_glob_base = sub_n * 16u;
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;
    const uint32_t r_lim = (cnt_blk <= 16u) ? cnt_blk : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;

    const uint32_t kb_ini = wave_s * 4u;  // 0, 4, 8, 12, 16 (SGPR!)
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;
    const uint8_t* w13_g_base = w13_e + uint64_t(sub_n) * kStrideNbW13 + uint64_t(kb_ini) * 2048u;
    const uint8_t* w13_u_base = w13_g_base + uint64_t(40u) * kStrideNbW13;
    const uint32_t off_w13_lane = sub * 512u + half16 * 256u + off16 * 16u;

    auto carregar_bloco_w13_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 1024u));
    };

    // Prólogo 100% branchless (Ciclo 6B vencedor puro, `r_lim >= 1`): elimina `saveexec` e `s_waitcnt vmcnt(0)` nas fronteiras `it -> it+1`!
    const bool ra_ok = (off16 < r_lim);
    const int64_t* tok_base = tok_ord + m0_blk;
    const uint32_t ra_tok = uint32_t(tok_base[ra_ok ? off16 : 0u]);

    const uint32_t row_base = 4u * grupo;
    uint32_t sa_tok[4];
    uint32_t row_ok_mask = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t rl = row_base + reg;
        const bool ok = (rl < r_lim);
        if (ok) row_ok_mask |= (1u << reg);
        sa_tok[reg] = uint32_t(tok_base[ok ? rl : 0u]);
    }

    // Carrega `sw_g`/`sw_u` em `2× float4` SMEM (`s_load_dwordx4`) e `sa_v[4]` em `float4` L2 1 única vez no prólogo
    // (`NK = 20 = 5 × 4` e `kb_ini = wave_s * 4` -> sempre alinhado a 16 B!), 100% branchless!
    const float4 sw_g_v = *reinterpret_cast<const float4*>(sw_g_ptr + kb_ini);
    const float4 sw_u_v = *reinterpret_cast<const float4*>(sw_u_ptr + kb_ini);
    const float sw_g_arr[4] = {
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.x))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.y))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.z))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.w)))
    };
    const float sw_u_arr[4] = {
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.x))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.y))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.z))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.w)))
    };

    const float* s_mixed_w = s_mixed + kb_ini;
    float4 sa_v[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_v[reg] = *reinterpret_cast<const float4*>(s_mixed_w + sa_tok[reg] * NK);
    }

    const uint32_t ra_off_a = ra_tok * K + grupo * 8u;
    long long fa_nxt[4];
    {
        const uint8_t* a_ptr0 = mixed_fp8 + uint64_t(kb_ini) * 128u + ra_off_a;
        fa_nxt[0] = *reinterpret_cast<const long long*>(a_ptr0 + 0u);
        fa_nxt[1] = *reinterpret_cast<const long long*>(a_ptr0 + 32u);
        fa_nxt[2] = *reinterpret_cast<const long long*>(a_ptr0 + 64u);
        fa_nxt[3] = *reinterpret_cast<const long long*>(a_ptr0 + 96u);
    }

    asm volatile("" ::: "memory");
    uint4 fg[2];
    uint4 fu[2];
    carregar_bloco_w13_u4_nt(w13_g_base, fg);

    F32x4 acc_g = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_u = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        carregar_bloco_w13_u4_nt(w13_u_base + uint64_t(it) * 2048u, fu);
        __builtin_amdgcn_sched_barrier(0);

        const float sw_g = sw_g_arr[it];
        const float sw_u = sw_u_arr[it];
        float sg[4];
        float su[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const float sa_it = (it == 0u) ? sa_v[reg].x : ((it == 1u) ? sa_v[reg].y : ((it == 2u) ? sa_v[reg].z : sa_v[reg].w));
            const bool ok = (row_ok_mask & (1u << reg)) != 0u;
            sg[reg] = ok ? (sa_it * sw_g) : 0.0f;
            su[reg] = ok ? (sa_it * sw_u) : 0.0f;
        }
        long long fa[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            fa[p] = ra_ok ? fa_nxt[p] : 0LL;
        }

        F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        long long wb0, wb1;
        desempacotar_par_w_fp8_swiz(fg[0], sub, wb0, wb1);
        pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pg, 0, 0, 0);
        desempacotar_par_w_fp8_swiz(fg[1], sub, wb0, wb1);
        pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pg, 0, 0, 0);
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc_g[reg] = fmaf(pg[reg], sg[reg], acc_g[reg]);
        }

        if (it + 1u < 4u) {
            const uint8_t* a_ptr = mixed_fp8 + uint64_t(kb_ini + it + 1u) * 128u + ra_off_a;
            fa_nxt[0] = *reinterpret_cast<const long long*>(a_ptr + 0u);
            fa_nxt[1] = *reinterpret_cast<const long long*>(a_ptr + 32u);
            fa_nxt[2] = *reinterpret_cast<const long long*>(a_ptr + 64u);
            fa_nxt[3] = *reinterpret_cast<const long long*>(a_ptr + 96u);
            asm volatile("" ::: "memory");
            carregar_bloco_w13_u4_nt(w13_g_base + uint64_t(it + 1u) * 2048u, fg);
        }
        __builtin_amdgcn_sched_barrier(0);

        F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        desempacotar_par_w_fp8_swiz(fu[0], sub, wb0, wb1);
        pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pu, 0, 0, 0);
        desempacotar_par_w_fp8_swiz(fu[1], sub, wb0, wb1);
        pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pu, 0, 0, 0);
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc_u[reg] = fmaf(pu[reg], su[reg], acc_u[reg]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    // Redução Split-K=5 em 2.560 B LDS (`5 × 4 × 16 × 2 × 4 B` -> `Occ=4`, escrita linear sem branches por `reg`).
    __shared__ float lds_g[5][4][16];
    __shared__ float lds_u[5][4][16];

    const uint32_t n_grupos_r = (r_lim + 3u) >> 2;
    #pragma unroll 1
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (r_lim - r_base < 4u) ? (r_lim - r_base) : 4u;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds_g[wave_s][reg][off16] = acc_g[reg];
                lds_u[wave_s][reg][off16] = acc_u[reg];
            }
        }
        __syncthreads();

        if (tid < n_linhas * 16u) {
            const uint32_t r_loc = tid >> 4;
            const uint32_t c_loc = tid & 15u;
            const float gv =
                ((lds_g[0][r_loc][c_loc] + lds_g[1][r_loc][c_loc]) +
                 (lds_g[2][r_loc][c_loc] + lds_g[3][r_loc][c_loc])) + lds_g[4][r_loc][c_loc];
            const float uv =
                ((lds_u[0][r_loc][c_loc] + lds_u[1][r_loc][c_loc]) +
                 (lds_u[2][r_loc][c_loc] + lds_u[3][r_loc][c_loc])) + lds_u[4][r_loc][c_loc];
            const float xv = (gv * (1.0f / (1.0f + expf(-gv)))) * uv;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            inter_f32[uint64_t(row_glob) * I_MOE + col_glob_base + c_loc] = xv;
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5d-quater. MoE Decode Gate+Up+SiLU FP8 Split-N=20 × Split-K=5 gravando `inter_f32 [R, 640]` (FP32 residente em L2):
//            Grid = (20, max_blocos) -> 20 tiles N de 32 cols (= 640); com ~70..140 experts ativos em B=4/B=8 gera
//            1.400..2.800 CTAs (4× menor tail effect que `sk4` Grid.x=5 e 2× menos CTAs fantasma que `sn40`!).
//            Block = 320 (5 waves64 -> Split-K=5, 4 grupos K=128/wave, `Occ=4` = 20 waves/CU vs 16 waves/CU em `sk4`!),
//            2 tiles N (`32` cols) por CTA -> 4× reuso de `fa` (`mixed_fp8`) por tile, `sa_tok` empacotado em 1 `uint32_t`
//            (poupa 3 VGPRs), ping-pong 4-estágios `carregar_u4_nt` (`fg0->fu0->fg1->fu1->fg0_nxt`), 5.120 B LDS, 0 spill.
// @llmdoc Salto v13 (Wave 6A, ABI v5): disponível para `9 <= L <= 32` quando o host configura
//         `FLASH_MOE_F32_LOTE_MAX_L > 8` (o padrão do host é `FLASH_MOE_F32_LOTE_MAX_L=8`, usando
//         `sn40_sk5 + down_scatter_n64_f32` em `L <= 8` e `gate_up_sk4_fp8 + down_scatter_fp8` em `L > 8`),
//         mantendo afinidade XCD `Grid.x = 20` 1:1 com `down_scatter_n128_f32_fp8` sobre `inter_f32` (`<= 819 KiB` em L2).
//         Redução Split-K=5 (`((0+1)+(2+3))+4`) bit-a-bit idêntica a `kernel_fn_moe_decode_gate_up_sn40_sk5_fp8`.
__global__ __launch_bounds__(320, 4) void kernel_fn_moe_decode_gate_up_sn20_sk5_fp8(
    const uint8_t* __restrict__ mixed_fp8,
    const float* __restrict__ s_mixed,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ inter_f32
) {
    constexpr uint32_t K = 2560u;
    constexpr uint32_t I_MOE = 640u;
    constexpr uint32_t N_W13 = 1280u;
    constexpr uint32_t NK = 20u;
    constexpr uint32_t NI = 5u;
    constexpr uint32_t N_SUB2 = 20u;
    constexpr uint32_t K_BLKS = 80u;     // 2560 / 32
    constexpr uint64_t kStrideNbW13 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * N_SUB2;
    const uint32_t wg_id = blockIdx.y * N_SUB2 + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / N_SUB2;
    const uint32_t sub_n2 = swz_id - tid_bloco * N_SUB2;  // 0..19 -> 20 × 32 = 640

    const uint32_t g_i = sub_n2 >> 2;    // 0..4 -> bloco de escala 128 (4 × 32 = 128)
    const uint32_t col_glob_base = sub_n2 * 32u;
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;
    const uint32_t r_lim = (cnt_blk <= 16u) ? cnt_blk : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;

    const uint32_t kb_ini = wave_s * 4u;  // 0, 4, 8, 12, 16 (SGPR!)
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;
    const uint32_t nb_g0 = sub_n2 * 2u;
    const uint8_t* w13_g0_base = w13_e + uint64_t(nb_g0) * kStrideNbW13 + uint64_t(kb_ini) * 2048u;
    const uint8_t* w13_u0_base = w13_g0_base + uint64_t(40u) * kStrideNbW13;
    const uint32_t off_w13_lane = sub * 512u + half16 * 256u + off16 * 16u;

    auto carregar_bloco_w13_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 1024u));
    };

    const bool ra_ok = (off16 < r_lim);
    const int64_t* tok_base = tok_ord + m0_blk;
    const uint32_t ra_tok = uint32_t(tok_base[ra_ok ? off16 : 0u]);

    const uint32_t row_base = 4u * grupo;
    // Empacota os 4 índices `tok_ord` (`0..31`) em 1 único `uint32_t` (`sa_tok_pack`), economizando 3 VGPRs (`Occ=4`!).
    uint32_t sa_tok_pack = 0u;
    uint32_t row_ok_mask = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t rl = row_base + reg;
        const bool ok = (rl < r_lim);
        if (ok) row_ok_mask |= (1u << reg);
        const uint32_t tk = ok ? (uint32_t(tok_base[rl]) & 0xffu) : 0u;
        sa_tok_pack |= (tk << (reg * 8u));
    }

    const float4 sw_g_v = *reinterpret_cast<const float4*>(sw_g_ptr + kb_ini);
    const float4 sw_u_v = *reinterpret_cast<const float4*>(sw_u_ptr + kb_ini);
    const float sw_g_arr[4] = {
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.x))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.y))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.z))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_g_v.w)))
    };
    const float sw_u_arr[4] = {
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.x))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.y))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.z))),
        __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sw_u_v.w)))
    };

    const float* s_mixed_w = s_mixed + kb_ini;
    float sa_nxt[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t tk = (sa_tok_pack >> (reg * 8u)) & 0xffu;
        sa_nxt[reg] = s_mixed_w[tk * NK];
    }

    const uint32_t ra_off_a = ra_tok * K + grupo * 8u;
    long long fa_nxt[4];
    {
        const uint8_t* a_ptr0 = mixed_fp8 + uint64_t(kb_ini) * 128u + ra_off_a;
        fa_nxt[0] = *reinterpret_cast<const long long*>(a_ptr0 + 0u);
        fa_nxt[1] = *reinterpret_cast<const long long*>(a_ptr0 + 32u);
        fa_nxt[2] = *reinterpret_cast<const long long*>(a_ptr0 + 64u);
        fa_nxt[3] = *reinterpret_cast<const long long*>(a_ptr0 + 96u);
    }
    asm volatile("" ::: "memory");

    uint4 fg[2];
    uint4 fu[2];
    carregar_bloco_w13_u4_nt(w13_g0_base, fg);

    F32x4 acc_g0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_g1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_u0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_u1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint8_t* g0_it = w13_g0_base + uint64_t(it) * 2048u;
        const uint8_t* u0_it = w13_u0_base + uint64_t(it) * 2048u;
        carregar_bloco_w13_u4_nt(u0_it, fu);

        const float sw_g = sw_g_arr[it];
        const float sw_u = sw_u_arr[it];
        float sg[4];
        float su[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const float sa_it = sa_nxt[reg];
            const bool ok = (row_ok_mask & (1u << reg)) != 0u;
            sg[reg] = ok ? (sa_it * sw_g) : 0.0f;
            su[reg] = ok ? (sa_it * sw_u) : 0.0f;
        }
        long long fa[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            fa[p] = ra_ok ? fa_nxt[p] : 0LL;
        }

        // Estágio 1: consome `fg` (`nb_g0`) enquanto `fu` (`nb_u0`) está em voo.
        {
            F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fg[0], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pg, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fg[1], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pg, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g0[reg] = fmaf(pg[reg], sg[reg], acc_g0[reg]);
            }
        }

        // Estágio 2: dispara `fg` (`nb_g1`) e consome `fu` (`nb_u0`).
        carregar_bloco_w13_u4_nt(g0_it + kStrideNbW13, fg);
        {
            F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fu[0], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pu, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fu[1], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pu, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_u0[reg] = fmaf(pu[reg], su[reg], acc_u0[reg]);
            }
        }

        // Estágio 3: dispara `fu` (`nb_u1`) e consome `fg` (`nb_g1`).
        carregar_bloco_w13_u4_nt(u0_it + kStrideNbW13, fu);
        {
            F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fg[0], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pg, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fg[1], sub, wb0, wb1);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pg, 0, 0, 0);
            pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pg, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g1[reg] = fmaf(pg[reg], sg[reg], acc_g1[reg]);
            }
        }

        // Estágio 4: L2-before-NT de `sa_nxt`+`fa_nxt` + prefetch `fg` (`nb_g0, it+1`) sobreposto a `fu` (`nb_u1`).
        if (it + 1u < 4u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                const uint32_t tk = (sa_tok_pack >> (reg * 8u)) & 0xffu;
                sa_nxt[reg] = s_mixed_w[tk * NK + (it + 1u)];
            }
            const uint8_t* a_ptr = mixed_fp8 + uint64_t(kb_ini + it + 1u) * 128u + ra_off_a;
            fa_nxt[0] = *reinterpret_cast<const long long*>(a_ptr + 0u);
            fa_nxt[1] = *reinterpret_cast<const long long*>(a_ptr + 32u);
            fa_nxt[2] = *reinterpret_cast<const long long*>(a_ptr + 64u);
            fa_nxt[3] = *reinterpret_cast<const long long*>(a_ptr + 96u);
            asm volatile("" ::: "memory");
            carregar_bloco_w13_u4_nt(g0_it + 2048u, fg);
        }
        {
            F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            long long wb0, wb1;
            desempacotar_par_w_fp8_swiz(fu[0], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, pu, 0, 0, 0);
            desempacotar_par_w_fp8_swiz(fu[1], sub, wb0, wb1);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, pu, 0, 0, 0);
            pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, pu, 0, 0, 0);
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_u1[reg] = fmaf(pu[reg], su[reg], acc_u1[reg]);
            }
        }
    }

    // Redução Split-K=5 em 5.120 B LDS (`5 × 4 × 32 × 2 × 4 B` -> `Occ=4`, escrita linear sem branches por `reg`).
    __shared__ float lds_g[5][4][32];
    __shared__ float lds_u[5][4][32];

    const uint32_t n_grupos_r = (r_lim + 3u) >> 2;
    #pragma unroll 1
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (r_lim - r_base < 4u) ? (r_lim - r_base) : 4u;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds_g[wave_s][reg][off16] = acc_g0[reg];
                lds_g[wave_s][reg][16u + off16] = acc_g1[reg];
                lds_u[wave_s][reg][off16] = acc_u0[reg];
                lds_u[wave_s][reg][16u + off16] = acc_u1[reg];
            }
        }
        __syncthreads();

        if (tid < n_linhas * 32u) {
            const uint32_t r_loc = tid >> 5;
            const uint32_t c_loc = tid & 31u;
            const float gv =
                ((lds_g[0][r_loc][c_loc] + lds_g[1][r_loc][c_loc]) +
                 (lds_g[2][r_loc][c_loc] + lds_g[3][r_loc][c_loc])) + lds_g[4][r_loc][c_loc];
            const float uv =
                ((lds_u[0][r_loc][c_loc] + lds_u[1][r_loc][c_loc]) +
                 (lds_u[2][r_loc][c_loc] + lds_u[3][r_loc][c_loc])) + lds_u[4][r_loc][c_loc];
            const float xv = (gv * (1.0f / (1.0f + expf(-gv)))) * uv;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            inter_f32[uint64_t(row_glob) * I_MOE + col_glob_base + c_loc] = xv;
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5e-0. MoE Decode Down FP8 Split-K×5 `N_BLK = 64` com quantização 1×128 FP8 E4M3FNUZ fundida no prólogo sobre
//       `inter_f32 [R, 640]` residente em L2 (elimina 100% da quantização separada em `L <= 4`!).
//       Grid = (40, max_blocos), Block = 320 (5 waves64 == 5 grupos K=128 `w_k = 0..4`).
//       Cada wave dispara o prefetch HBM3 128-bit NT de `w2` (`tn = 0`), lê seus 128 floats de `inter_f32`,
//       quantiza 1×128 via `quantizar_par_fp8_fnuz_1x128` (DPP + `fmax_propagar_nan_f32`, 0 `ds_bpermute`) na fatia
//       privativa `lds[wave].q` (stride 136 B -> 0 bank conflict em `ds_read_b64`, 11.200 B total em union por wave
//       com `lds[wave].out`, mantendo `Occ=4` e 0 `__syncthreads()` extra) e executa MFMA FP8 + redução fixa `0..4`.
// @llmdoc Salto v10 (ABI v3): funde quantização 1×128 FP8 E4M3FNUZ dentro de `down_scatter_n64_fp8`, com propagação NaN
//         idêntica a `quantizar_par_fp8_fnuz_1x128`, `<= 128 VGPRs`, 0 spill, 0 `ds_bpermute` e 0 `__syncthreads()` extra.
__global__ __launch_bounds__(320, 4) void kernel_fn_moe_decode_down_scatter_n64_f32_fp8(
    const float* __restrict__ inter_f32,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 640u;
    constexpr uint32_t N_W2 = 2560u;
    constexpr uint32_t NK = 5u;
    constexpr uint32_t NH = 20u;
    constexpr uint32_t NH64 = 40u;
    constexpr uint32_t K_BLKS = 20u;    // 640 / 32

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * NH64;
    const uint32_t wg_id = blockIdx.y * NH64 + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / NH64;
    const uint32_t g_h = swz_id - tid_bloco * NH64;  // 0..39 -> 40 × 64 = 2560

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;
    const uint32_t r_lim = (cnt_blk <= 16u) ? cnt_blk : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint32_t kb_idx = wave_s;
    const uint32_t nb_base = g_h * 4u;
    const uint8_t* w2_base = w2_e + uint64_t(nb_base) * (uint64_t(K_BLKS) * 512u) + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = sub * 512u + half16 * 256u + off16 * 16u;
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;

    auto carregar_w2_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w2_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w2_lane + 1024u));
    };

    // 1) Prólogo L2-before-NT por wave: quantiza `0 .. r_lim-2` puro L2 (0 iterações quando `r_lim == 1`!),
    //    lê `x0_ult/x1_ult` da última linha `r_lim-1` (L2), dispara `w2[tn=0]` e `w2[tn=1]` NT via `ptr_para_sgpr_u8`
    //    (`0 v_add_co_u32`, 2× MLP HBM3!) e oculta a quantização + `fa[0..3]` + `sw_sa` atrás da latência HBM3 de `w2`!
    struct alignas(16) WaveLdsDownF32 {
        union {
            struct {
                alignas(16) uint8_t a[16][136];
                float sa[16];
            } q;
            float out[4][64];
        };
    };
    __shared__ WaveLdsDownF32 lds[5];

    const uint32_t kb = kb_idx * 128u;
    const uint32_t r_ult = r_lim - 1u;
    #pragma unroll 1
    for (uint32_t r = 0u; r < r_ult; ++r) {
        const float* src = inter_f32 + uint64_t(m0_blk + r) * K + kb;
        const float x0 = src[lane];
        const float x1 = src[lane + 64u];
        quantizar_par_fp8_fnuz_1x128(
            x0, x1, lane,
            &lds[wave_s].q.sa[r],
            &lds[wave_s].q.a[r][lane],
            &lds[wave_s].q.a[r][lane + 64u]
        );
    }
    const float* src_ult = inter_f32 + uint64_t(m0_blk + r_ult) * K + kb;
    const float x0_ult = src_ult[lane];
    const float x1_ult = src_ult[lane + 64u];
    const float sw = s2_e[uint64_t(g_h >> 1) * NK + kb_idx];  // s_load_dword (SMEM!)
    asm volatile("" ::: "memory");

    uint4 fw_buf[2][2];
    carregar_w2_u4_nt(w2_base + 0u * kStrideNbW2, fw_buf[0]);
    carregar_w2_u4_nt(w2_base + 1u * kStrideNbW2, fw_buf[1]);
    __builtin_amdgcn_sched_barrier(0);

    quantizar_par_fp8_fnuz_1x128(
        x0_ult, x1_ult, lane,
        &lds[wave_s].q.sa[r_ult],
        &lds[wave_s].q.a[r_ult][lane],
        &lds[wave_s].q.a[r_ult][lane + 64u]
    );
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const bool ra_ok = (off16 < r_lim);
    const uint32_t ra_loc = ra_ok ? off16 : 0u;
    const uint8_t* a_lds_ptr = &lds[wave_s].q.a[ra_loc][grupo * 8u];
    long long fa[4];
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const long long raw_fa = *reinterpret_cast<const long long*>(a_lds_ptr + p * 32u);
        fa[p] = ra_ok ? raw_fa : 0LL;
    }
    float sw_sa[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t row_loc = 4u * grupo + reg;
        const bool row_ok = (row_loc < r_lim);
        const uint32_t s_loc = row_ok ? row_loc : 0u;
        const float raw_sa = lds[wave_s].q.sa[s_loc];
        sw_sa[reg] = (row_ok ? raw_sa : 0.0f) * sw;
    }

    // 3) Núcleo MFMA FP8 16×16×32 com pipeline depth-2 (`w2[0,1]` já em voo -> consome `tn`, recarrega `tn+2` via `ptr_para_sgpr_u8`).
    F32x4 acc[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t cur = tn & 1u;
        F32x4 p0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        long long wb0, wb1;
        desempacotar_par_w_fp8_swiz(fw_buf[cur][0], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, p0, 0, 0, 0);
        desempacotar_par_w_fp8_swiz(fw_buf[cur][1], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, p0, 0, 0, 0);
        if (tn + 2u < 4u) {
            carregar_w2_u4_nt(w2_base + uint64_t(tn + 2u) * kStrideNbW2, fw_buf[cur]);
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] = p0[reg] * sw_sa[reg];
        }
    }

    // Garante encerramento das leituras LDS de `lds[wave_s].q` antes do reuso intra-wave de `lds[wave_s].out`.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    // 4) Epílogo Split-K×5 determinístico (`((0+1)+(2+3))+4`) em `parcial_rotas[row_glob, n]` (escrita linear sem branches por `reg`).
    const uint32_t n0 = g_h * 64u;
    const uint32_t n_grupos_r = (r_lim + 3u) >> 2;

    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (r_lim - r_base < 4u) ? (r_lim - r_base) : 4u;
        const float w_tok = (wave_s < n_linhas) ? w_ord[m0_blk + r_base + wave_s] : 0.0f;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds[wave_s].out[reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            const float v0 = ((lds[0].out[r_loc][lane] + lds[1].out[r_loc][lane]) +
                              (lds[2].out[r_loc][lane] + lds[3].out[r_loc][lane])) + lds[4].out[r_loc][lane];
            parcial_rotas[uint64_t(row_glob) * N_W2 + n0 + lane] = v0 * w_tok;
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5e-0b. MoE Decode Down FP8 Split-K×5 `N_BLK = 128` com quantização 1×128 FP8 E4M3FNUZ fundida no prólogo sobre
//        `inter_f32 [R, 640]` residente em L2 local do XCD (par exato de `sn20_sk5`, disponível para `FLASH_MOE_F32_LOTE_MAX_L > 8`).
//        Grid = (20, max_blocos), Block = 320 (5 waves64 == 5 grupos K=128 `w_k = 0..4`), 0 K-loop, 0 `atomicAdd`.
//        Union privativa por wave `WaveLdsDownN128F32` (`q: 2.240 B` vs `out[4][128]: 2.048 B` -> mesmos `11.200 B` LDS
//        que `n64_f32`, mantendo `Occ=4 = 20 waves/CU` com 2× menos re-quantizações L2 e 2× menos CTAs fantasma!).
// @llmdoc Salto v13 (Wave 6A, ABI v5): funde quantização 1×128 FP8 E4M3FNUZ sobre `inter_f32` em `N_BLK = 128`
//         (padrão do host: `FLASH_MOE_F32_LOTE_MAX_L=8` -> `sn40_sk5 + down_scatter_n64_f32` em `L <= 8`; este kernel e
//         `sn20_sk5` ficam disponíveis para `FLASH_MOE_F32_LOTE_MAX_L > 8`), escondendo o prólogo atrás do prefetch HBM3
//         128-bit NT `w2[tn=0]`, com propagação NaN idêntica a `quantizar_par_fp8_fnuz_1x128`, redução determinística
//         `((0+1)+(2+3))+4`, `<= 128 VGPRs`, 0 spill, 0 `ds_bpermute`.
__global__ __launch_bounds__(320, 4) void kernel_fn_moe_decode_down_scatter_n128_f32_fp8(
    const float* __restrict__ inter_f32,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 640u;
    constexpr uint32_t N_W2 = 2560u;
    constexpr uint32_t NK = 5u;
    constexpr uint32_t NH = 20u;
    constexpr uint32_t K_BLKS = 20u;  // 640 / 32
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * NH;
    const uint32_t wg_id = blockIdx.y * NH + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / NH;
    const uint32_t g_h = swz_id - tid_bloco * NH;  // 0..19 -> 20 × 128 = 2560

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;
    const uint32_t r_lim = (cnt_blk <= 16u) ? cnt_blk : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint32_t kb_idx = wave_s;
    const uint8_t* w2_base = w2_e + uint64_t(g_h * 8u) * kStrideNbW2 + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = sub * 512u + half16 * 256u + off16 * 16u;

    auto carregar_w2_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w2_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w2_lane + 1024u));
    };

    // Prólogo L2-before-NT em union privativa por wave (`11.200 B <= 16 KiB` -> `Occ=4`!).
    struct alignas(16) WaveLdsDownN128F32 {
        union {
            struct {
                alignas(16) uint8_t a[16][136];
                float sa[16];
            } q;
            alignas(16) float out[4][128];
        };
    };
    __shared__ WaveLdsDownN128F32 lds[5];

    const uint32_t kb = kb_idx * 128u;
    const uint32_t r_ult = r_lim - 1u;
    #pragma unroll 1
    for (uint32_t r = 0u; r < r_ult; ++r) {
        const float* src = inter_f32 + uint64_t(m0_blk + r) * K + kb;
        const float x0 = src[lane];
        const float x1 = src[lane + 64u];
        quantizar_par_fp8_fnuz_1x128(
            x0, x1, lane,
            &lds[wave_s].q.sa[r],
            &lds[wave_s].q.a[r][lane],
            &lds[wave_s].q.a[r][lane + 64u]
        );
    }
    const float* src_ult = inter_f32 + uint64_t(m0_blk + r_ult) * K + kb;
    const float x0_ult = src_ult[lane];
    const float x1_ult = src_ult[lane + 64u];
    const float sw = s2_e[uint64_t(g_h) * NK + kb_idx];  // s_load_dword (SMEM!)
    asm volatile("" ::: "memory");

    uint4 fw_buf[2][2];
    carregar_w2_u4_nt(w2_base + 0u * kStrideNbW2, fw_buf[0]);
    carregar_w2_u4_nt(w2_base + 1u * kStrideNbW2, fw_buf[1]);
    __builtin_amdgcn_sched_barrier(0);

    quantizar_par_fp8_fnuz_1x128(
        x0_ult, x1_ult, lane,
        &lds[wave_s].q.sa[r_ult],
        &lds[wave_s].q.a[r_ult][lane],
        &lds[wave_s].q.a[r_ult][lane + 64u]
    );
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const bool ra_ok = (off16 < r_lim);
    const uint32_t ra_loc = ra_ok ? off16 : 0u;
    const uint8_t* a_lds_ptr = &lds[wave_s].q.a[ra_loc][grupo * 8u];
    long long fa[4];
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const long long raw_fa = *reinterpret_cast<const long long*>(a_lds_ptr + p * 32u);
        fa[p] = ra_ok ? raw_fa : 0LL;
    }
    float sw_sa[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t row_loc = 4u * grupo + reg;
        const bool row_ok = (row_loc < r_lim);
        const uint32_t s_loc = row_ok ? row_loc : 0u;
        const float raw_sa = lds[wave_s].q.sa[s_loc];
        sw_sa[reg] = (row_ok ? raw_sa : 0.0f) * sw;
    }

    // Núcleo MFMA FP8 16×16×32 sobre 8 tiles N (`128` cols) com pipeline depth-2 via `ptr_para_sgpr_u8`.
    F32x4 acc[8];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
        const uint32_t cur = tn & 1u;
        F32x4 p0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        long long wb0, wb1;
        desempacotar_par_w_fp8_swiz(fw_buf[cur][0], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, p0, 0, 0, 0);
        desempacotar_par_w_fp8_swiz(fw_buf[cur][1], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, p0, 0, 0, 0);
        if (tn + 2u < 8u) {
            carregar_w2_u4_nt(w2_base + uint64_t(tn + 2u) * kStrideNbW2, fw_buf[cur]);
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] = p0[reg] * sw_sa[reg];
        }
    }

    // Garante encerramento das leituras LDS de `lds[wave_s].q` antes do reuso intra-wave de `lds[wave_s].out`.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    // Epílogo Split-K×5 determinístico (`((0+1)+(2+3))+4`) com leitura `float2` LDS e `global_store_dwordx2` coalescido!
    const uint32_t n0 = g_h * 128u;
    const uint32_t n_grupos_r = (r_lim + 3u) >> 2;

    #pragma unroll 1
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (r_lim - r_base < 4u) ? (r_lim - r_base) : 4u;
        const float w_tok = (wave_s < n_linhas) ? w_ord[m0_blk + r_base + wave_s] : 0.0f;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 8u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds[wave_s].out[reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            const float2 s0 = reinterpret_cast<const float2*>(lds[0].out[r_loc])[lane];
            const float2 s1 = reinterpret_cast<const float2*>(lds[1].out[r_loc])[lane];
            const float2 s2 = reinterpret_cast<const float2*>(lds[2].out[r_loc])[lane];
            const float2 s3 = reinterpret_cast<const float2*>(lds[3].out[r_loc])[lane];
            const float2 s4 = reinterpret_cast<const float2*>(lds[4].out[r_loc])[lane];
            const float v0 = ((s0.x + s1.x) + (s2.x + s3.x)) + s4.x;
            const float v1 = ((s0.y + s1.y) + (s2.y + s3.y)) + s4.y;
            float2* dst_f2 = reinterpret_cast<float2*>(parcial_rotas + uint64_t(row_glob) * N_W2 + n0);
            dst_f2[lane] = make_float2(v0 * w_tok, v1 * w_tok);
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5e-a. MoE Decode Down FP8 Split-K×5 `N_BLK = 64` para `max_blocos <= 40` (`B = 1`: 2× CTAs nas 304 CUs, 5 KiB LDS, ~60 VGPRs!).
//       Grid = (40, max_blocos), Block = 320 (5 waves = 5 blocos K=128), 0 K-loop, 0 `atomicAdd`, 0 spill.
__global__ __launch_bounds__(320, 4) void kernel_fn_moe_decode_down_scatter_n64_fp8(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ s_inter,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 640u;
    constexpr uint32_t N_W2 = 2560u;
    constexpr uint32_t NK = 5u;
    constexpr uint32_t NH = 20u;
    constexpr uint32_t NH64 = 40u;
    constexpr uint32_t K_BLKS = 20u;    // 640 / 32
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * NH64;
    const uint32_t wg_id = blockIdx.y * NH64 + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / NH64;
    const uint32_t g_h = swz_id - tid_bloco * NH64;  // 0..39 -> 40 × 64 = 2560

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;

    const uint32_t kb_idx = wave_s;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint8_t* w2_base = w2_e + uint64_t(g_h * 4u) * kStrideNbW2 + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = sub * 512u + half16 * 256u + off16 * 16u;

    auto carregar_w2_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w2_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w2_lane + 1024u));
    };

    // L2-before-NT: dispara `fa` e `s_inter` (L2) ANTES do prefetch depth-2 de `w2` NT!
    const bool ra_ok = (off16 < cnt_blk);
    const uint8_t* inter_k = inter_fp8 + uint64_t(m0_blk) * K + uint64_t(kb_idx) * 128u;
    long long fa[4] = {0LL, 0LL, 0LL, 0LL};
    if (ra_ok) {
        const uint8_t* a_ptr = inter_k + (off16 * K + grupo * 8u);
        fa[0] = *reinterpret_cast<const long long*>(a_ptr + 0u);
        fa[1] = *reinterpret_cast<const long long*>(a_ptr + 32u);
        fa[2] = *reinterpret_cast<const long long*>(a_ptr + 64u);
        fa[3] = *reinterpret_cast<const long long*>(a_ptr + 96u);
    }
    const float sw = s2_e[uint64_t(g_h >> 1) * NK + kb_idx];
    const float* s_inter_k = s_inter + uint64_t(m0_blk) * NK + kb_idx;
    const uint32_t row_base = 4u * grupo;
    float sa_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row_base + 3u < cnt_blk) {
        sa_r[0] = s_inter_k[(row_base + 0u) * NK];
        sa_r[1] = s_inter_k[(row_base + 1u) * NK];
        sa_r[2] = s_inter_k[(row_base + 2u) * NK];
        sa_r[3] = s_inter_k[(row_base + 3u) * NK];
    } else if (row_base < cnt_blk) {
        sa_r[0] = s_inter_k[(row_base + 0u) * NK];
        if (row_base + 1u < cnt_blk) sa_r[1] = s_inter_k[(row_base + 1u) * NK];
        if (row_base + 2u < cnt_blk) sa_r[2] = s_inter_k[(row_base + 2u) * NK];
    }
    asm volatile("" ::: "memory");

    uint4 fw_buf[2][2];
    carregar_w2_u4_nt(w2_base + 0u * kStrideNbW2, fw_buf[0]);
    carregar_w2_u4_nt(w2_base + 1u * kStrideNbW2, fw_buf[1]);

    float sw_sa[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sw_sa[reg] = sa_r[reg] * sw;
    }

    F32x4 acc[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t cur = tn & 1u;
        F32x4 p0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        long long wb0, wb1;
        desempacotar_par_w_fp8_swiz(fw_buf[cur][0], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, p0, 0, 0, 0);
        desempacotar_par_w_fp8_swiz(fw_buf[cur][1], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, p0, 0, 0, 0);
        if (tn + 2u < 4u) {
            carregar_w2_u4_nt(w2_base + uint64_t(tn + 2u) * kStrideNbW2, fw_buf[cur]);
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] = p0[reg] * sw_sa[reg];
        }
    }

    __shared__ float lds_out[5][4][64];
    const uint32_t n0 = g_h * 64u;
    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;

    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        const float w_tok = (wave_s < n_linhas) ? w_ord[m0_blk + r_base + wave_s] : 0.0f;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_out[wave_s][reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            const float v0 = ((lds_out[0][r_loc][lane] + lds_out[1][r_loc][lane]) +
                              (lds_out[2][r_loc][lane] + lds_out[3][r_loc][lane])) + lds_out[4][r_loc][lane];
            parcial_rotas[uint64_t(row_glob) * N_W2 + n0 + lane] = v0 * w_tok;
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5e. MoE Decode Down FP8 Split-K×5 determinístico (`K=640`, `N=2560`, ZERO K-loop e ZERO `atomicAdd`!).
//     Grid = (20, max_blocos), Block = 320 (5 waves64 -> `wave = 0..4 == kb_idx` exato!).
//     Reduz as 5 waves em `lds_out[5][4][128]` = 10.240 B LDS (`<= 16 KiB`), `__launch_bounds__(320, 4)`, Occ=4, 0 spill!
// @llmdoc Salto v14 (Wave 7A): `swizzle_xcd8_linear(wg_id, total_ativos)` sobre `total_ativos = min(*n_tarefas_ptr,
//         gridDim.y) * NH` garante balanceamento uniforme nos 8 XCDs (0 XCD ocioso quando `n_ativos < gridDim.y`) e
//         reagrupa as 20 fatias N do mesmo expert no mesmo XCD (até 20× reuso L2 de `inter_fp8`/`s_inter`/`w_ord`),
//         `readfirstlane` em `wave` (`sw` e `w_tok` via SMEM `s_load_dword`, bases `w2` em SGPR sem `v_add_co/v_addc_co`
//         no laço), bloco único `if (ra_ok)` + fast-path `row_base + 3 < cnt_blk` (elimina 6 `saveexec` e 4
//         `v_mad_u64_u32`), escrita LDS linear sem branches por `reg`, leitura `float2` (`2*lane`, 0 bank conflict vs
//         `ds_read2st64_b32`) e `global_store_dwordx2` coalescido (100% lossless).
__global__ __launch_bounds__(320, 4) void kernel_fn_moe_decode_down_scatter_fp8(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ s_inter,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 640u;
    constexpr uint32_t N_W2 = 2560u;
    constexpr uint32_t NK = 5u;
    constexpr uint32_t NH = 20u;
    constexpr uint32_t K_BLKS = 20u;    // 640 / 32
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar_i32 = *n_tarefas_ptr;
    const uint32_t n_tar_raw = (n_tar_i32 > 0) ? uint32_t(n_tar_i32) : 0u;
    const uint32_t n_ativos = (n_tar_raw < gridDim.y) ? n_tar_raw : gridDim.y;
    const uint32_t total_ativos = n_ativos * NH;
    const uint32_t wg_id = blockIdx.y * NH + blockIdx.x;
    if (wg_id >= total_ativos) return;
    const uint32_t swz_id = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = swz_id / NH;

    const uint32_t g_h = swz_id - tid_bloco * NH;  // 0..19
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);  // 1..16

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..4 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t sub = grupo & 1u;
    const uint32_t half16 = grupo >> 1;

    const uint32_t kb_idx = wave;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint8_t* w2_base = w2_e + uint64_t(g_h * 8u) * kStrideNbW2 + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = sub * 512u + half16 * 256u + off16 * 16u;

    // L2-before-NT + redução de pressão VGPR (`65 -> <= 64 VGPRs` -> +50% ocupação CDNA3: 3 CTAs/CU = 15 waves/CU!):
    // carrega `fa` (L2) ANTES de `w2[tn=0]` NT, executa as 32 MFMAs sem manter `sa_r[4]` vivo no pico e aplica
    // `sw_sa[reg] = sa_r[reg] * sw` logo após o laço MFMA (aritmética FP32 100% bit-a-bit idêntica!).
    const bool ra_ok = (off16 < cnt_blk);
    const uint8_t* inter_k = inter_fp8 + uint64_t(m0_blk) * K + uint64_t(kb_idx) * 128u;
    long long fa[4] = {0LL, 0LL, 0LL, 0LL};
    if (ra_ok) {
        const uint8_t* a_ptr = inter_k + (off16 * K + grupo * 8u);
        fa[0] = *reinterpret_cast<const long long*>(a_ptr + 0u);
        fa[1] = *reinterpret_cast<const long long*>(a_ptr + 32u);
        fa[2] = *reinterpret_cast<const long long*>(a_ptr + 64u);
        fa[3] = *reinterpret_cast<const long long*>(a_ptr + 96u);
    }
    const float sw = s2_e[uint64_t(g_h) * NK + kb_idx];  // s_load_dword (SMEM!)
    asm volatile("" ::: "memory");

    uint4 fw_buf[2][2];
    {
        const PtrGlobalConst<uint8_t> b0_s = ptr_para_sgpr_u8(w2_base);
        fw_buf[0][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b0_s + off_w2_lane + 0u));
        fw_buf[0][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b0_s + off_w2_lane + 1024u));
    }

    const float* s_inter_k = s_inter + uint64_t(m0_blk) * NK + kb_idx;
    const uint32_t row_base = 4u * grupo;
    float sa_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    F32x4 acc[8];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
        const uint32_t cur = tn & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (tn + 1u < 8u) {
            const PtrGlobalConst<uint8_t> bn_s = ptr_para_sgpr_u8(w2_base + uint64_t(tn + 1u) * kStrideNbW2);
            fw_buf[nxt][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(bn_s + off_w2_lane + 0u));
            fw_buf[nxt][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(bn_s + off_w2_lane + 1024u));
        } else {
            // Oculta os 4 loads L2 de `s_inter` atrás das últimas 4 MFMAs (`tn = 7`, sem mais prefetch `w2`!),
            // preservando `<= 64 VGPRs` (3 CTAs/CU = 15 waves/CU) e aritmética FP32 100% bit-a-bit idêntica!
            if (row_base + 3u < cnt_blk) {
                sa_r[0] = s_inter_k[(row_base + 0u) * NK];
                sa_r[1] = s_inter_k[(row_base + 1u) * NK];
                sa_r[2] = s_inter_k[(row_base + 2u) * NK];
                sa_r[3] = s_inter_k[(row_base + 3u) * NK];
            } else if (row_base < cnt_blk) {
                sa_r[0] = s_inter_k[(row_base + 0u) * NK];
                if (row_base + 1u < cnt_blk) sa_r[1] = s_inter_k[(row_base + 1u) * NK];
                if (row_base + 2u < cnt_blk) sa_r[2] = s_inter_k[(row_base + 2u) * NK];
            }
        }
        F32x4 p0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        long long wb0, wb1;
        desempacotar_par_w_fp8_swiz(fw_buf[cur][0], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[0], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[1], wb1, p0, 0, 0, 0);
        desempacotar_par_w_fp8_swiz(fw_buf[cur][1], sub, wb0, wb1);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[2], wb0, p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[3], wb1, p0, 0, 0, 0);
        acc[tn] = p0;
    }

    float sw_sa[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sw_sa[reg] = sa_r[reg] * sw;
    }
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] *= sw_sa[reg];
        }
    }

    __shared__ alignas(16) float lds_out[5][4][128];
    const uint32_t n0 = g_h * 128u;
    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;

    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        const float w_tok = (wave < n_linhas) ? w_ord[m0_blk + r_base + wave] : 0.0f;  // s_load_dword!
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 8u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_out[wave][reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave < n_linhas) {
            const uint32_t r_loc = wave;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            const float2 s0 = reinterpret_cast<const float2*>(lds_out[0][r_loc])[lane];
            const float2 s1 = reinterpret_cast<const float2*>(lds_out[1][r_loc])[lane];
            const float2 s2 = reinterpret_cast<const float2*>(lds_out[2][r_loc])[lane];
            const float2 s3 = reinterpret_cast<const float2*>(lds_out[3][r_loc])[lane];
            const float2 s4 = reinterpret_cast<const float2*>(lds_out[4][r_loc])[lane];
            const float v0 = ((s0.x + s1.x) + (s2.x + s3.x)) + s4.x;
            const float v1 = ((s0.y + s1.y) + (s2.y + s3.y)) + s4.y;
            float2* dst_f2 = reinterpret_cast<float2*>(parcial_rotas + uint64_t(row_glob) * N_W2 + n0);
            dst_f2[lane] = make_float2(v0 * w_tok, v1 * w_tok);
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 5f-a. Epílogo MoE 4-em-1 MFMA Split-K=5 sem K-loop para `1 <= L <= 16` (`L_MAX = 8` ou `16`):
//       Grid = 320 (`N_BLK = 8`, 100% das 304 CUs!), Block = 320 (5 waves = 5 fatias exatas de `K = 640`, 0 K-loop!).
//       Salto v15 (Wave 8B): `swizzle_xcd8_linear(blockIdx.x, 320u)` (0 false-sharing L2 cross-XCD em `x_hc`),
//       `carregar_u4_nt` em `w_sh_dn`, `wave_s` em SGPR, prefetch `w_sh_dn`/`sh_act` ANTES de `lds_tok`/`lds_sg`/`lds_alpha`
//       e paralelização de `lds_alpha` (`L * 4` threads na wave 0) + `lds_sg` (wave 1), 0 `atomicAdd`, 0 spill.
template <uint32_t L_MAX>
__global__ __launch_bounds__(320, 2) void kernel_fn_moe_shared_down_reduce_hc_injetar_sk5_bf16(
    const uint16_t* __restrict__ sh_act,
    const uint16_t* __restrict__ w_sh_dn,
    const uint16_t* __restrict__ proj_gate,
    const int64_t* __restrict__ tok_ord,
    const float* __restrict__ parcial_rotas,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t stride_proj,
    uint32_t R,
    uint32_t L
) {
    static_assert(L_MAX == 8u || L_MAX == 16u, "L_MAX deve ser 8 ou 16");
    constexpr uint32_t U64_STRIDE = 33u;  // 128 BF16 = 32 u64 + 1 pad

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, 320u);
    const uint32_t c0 = bid_sw * 8u;
    if (c0 >= kOculto) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..4 == fatia K=128 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint8_t lds_tok[L_MAX * kMoeTopK];
    __shared__ uint16_t lds_rows[L_MAX][kMoeTopK];
    __shared__ uint8_t lds_n_rotas[L_MAX];
    __shared__ float lds_sg[L_MAX];
    __shared__ float lds_alpha[L_MAX][4];
    __shared__ union {
        struct {
            uint64_t act[5][L_MAX][U64_STRIDE];
            uint64_t w[5][8][U64_STRIDE];
        } tiles;
        float red[5][L_MAX][8];
    } lds;

    // 1. Dispara cargas NT de `w_sh_dn` + `sh_act` ANTES de `tok_ord`/`lds_sg`/`lds_alpha` para esconder HBM3!
    const uint32_t k_base = wave_s * 128u;
    const uint32_t row_sub = lane >> 4;  // 0..3
    const uint32_t col_u4 = lane & 15u;  // 0..15 (16 * 8 = 128 BF16)

    uint4 reg_w[2];
    #pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        const uint32_t r_loc = ri * 4u + row_sub;
        reg_w[ri] = carregar_u4_nt(
            reinterpret_cast<const uint4*>(w_sh_dn + uint64_t(c0 + r_loc) * kMoeInter + k_base) + col_u4
        );
    }
    uint4 reg_a[L_MAX >> 2];
    #pragma unroll
    for (uint32_t li = 0u; li < (L_MAX >> 2); ++li) {
        const uint32_t l = li * 4u + row_sub;
        const uint32_t l_safe = (l < L) ? l : 0u;
        reg_a[li] = reinterpret_cast<const uint4*>(sh_act + uint64_t(l_safe) * kMoeInter + k_base)[col_u4];
    }

    if (tid < R) {
        lds_tok[tid] = uint8_t(tok_ord[tid]);
    }
    if (wave_s == 0u && lane < L * 4u) {
        const uint32_t l_a = lane >> 2;
        const uint32_t r_a = lane & 3u;
        const float rv = bf16_para_f32(
            f32_para_bf16_rne(bf16_para_f32(raw_inject[uint64_t(l_a) * 4u + r_a]) * 0.25f)
        );
        lds_alpha[l_a][r_a] = 2.0f / (1.0f + expf(-rv));
    } else if (wave_s == 1u && lane < L) {
        const float sg_raw = bf16_para_f32(proj_gate[uint64_t(lane) * stride_proj + kMoeExperts]);
        lds_sg[lane] = 1.0f / (1.0f + expf(-sg_raw));
    }

    #pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        const uint32_t r_loc = ri * 4u + row_sub;
        lds.tiles.w[wave_s][r_loc][col_u4 * 2u + 0u] = uint64_t(reg_w[ri].x) | (uint64_t(reg_w[ri].y) << 32);
        lds.tiles.w[wave_s][r_loc][col_u4 * 2u + 1u] = uint64_t(reg_w[ri].z) | (uint64_t(reg_w[ri].w) << 32);
    }
    #pragma unroll
    for (uint32_t li = 0u; li < (L_MAX >> 2); ++li) {
        const uint32_t l = li * 4u + row_sub;
        lds.tiles.act[wave_s][l][col_u4 * 2u + 0u] = uint64_t(reg_a[li].x) | (uint64_t(reg_a[li].y) << 32);
        lds.tiles.act[wave_s][l][col_u4 * 2u + 1u] = uint64_t(reg_a[li].z) | (uint64_t(reg_a[li].w) << 32);
    }
    __syncthreads();

    // 2. Busca paralela `__ballot` das 10 rotas em ordem crescente (16 threads/token -> 3..10 iterações!).
    if (tid < L_MAX * 16u) {
        const uint32_t tok_loc = tid >> 4;
        const uint32_t sub = tid & 15u;
        const uint32_t sub_shift = lane & 48u;
        const bool tok_ativo = (tok_loc < L);
        uint32_t cnt = 0u;
        for (uint32_t base = 0u; base < R; base += 16u) {
            const uint32_t r_idx = base + sub;
            const bool hit = tok_ativo && (r_idx < R) && (uint32_t(lds_tok[r_idx]) == tok_loc);
            const uint32_t b = uint32_t((__ballot(hit) >> sub_shift) & 0xffffULL);
            if (hit) {
                const uint32_t pos = cnt + uint32_t(__popc(b & ((1u << sub) - 1u)));
                if (pos < kMoeTopK) lds_rows[tok_loc][pos] = uint16_t(r_idx);
            }
            cnt += uint32_t(__popc(b));
        }
        if (tok_ativo && sub == 0u) {
            lds_n_rotas[tok_loc] = uint8_t((cnt < kMoeTopK) ? cnt : kMoeTopK);
        }
    }

    // 3. 8 MFMAs/wave sobre a fatia `K_TILE = 128` da própria wave (0 K-loop!).
    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mk = 0u; mk < 8u; ++mk) {
        const uint32_t col_u64 = (mk << 2) + grupo;
        const BF16x4 b_w = (off16 < 8u)
            ? __builtin_bit_cast(BF16x4, lds.tiles.w[wave_s][off16][col_u64])
            : BF16x4{0, 0, 0, 0};
        const BF16x4 a_x = (off16 < L_MAX)
            ? __builtin_bit_cast(BF16x4, lds.tiles.act[wave_s][off16][col_u64])
            : BF16x4{0, 0, 0, 0};
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
    }
    __syncthreads();

    if (off16 < 8u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (grupo << 2) + reg;
            if (l < L_MAX) {
                lds.red[wave_s][l][off16] = acc[reg];
            }
        }
    }
    __syncthreads();

    // 4. Redução Split-K=5 + prefetch 10× de `parcial_rotas` + prefetch 4× e injeção HC em `x_hc`.
    if (tid < L * 8u) {
        const uint32_t l = tid >> 3;
        const uint32_t c_loc = tid & 7u;
        const uint32_t c = c0 + c_loc;

        const float sh_tot =
            ((lds.red[0][l][c_loc] + lds.red[1][l][c_loc]) +
             (lds.red[2][l][c_loc] + lds.red[3][l][c_loc])) + lds.red[4][l][c_loc];
        const float sh_bf = bf16_para_f32(f32_para_bf16_rne(sh_tot));
        float tot = sh_bf * lds_sg[l];

        const uint32_t n_rotas = uint32_t(lds_n_rotas[l]);
        if (n_rotas == kMoeTopK) {
            float pr[kMoeTopK];
            #pragma unroll
            for (uint32_t k = 0u; k < kMoeTopK; ++k) {
                pr[k] = parcial_rotas[uint64_t(lds_rows[l][k]) * kOculto + c];
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kMoeTopK; ++k) {
                tot += pr[k];
            }
        } else {
            for (uint32_t k = 0u; k < n_rotas; ++k) {
                tot += parcial_rotas[uint64_t(lds_rows[l][k]) * kOculto + c];
            }
        }

        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l) * kHcLarg + c;
        uint16_t x_raw[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_raw[r] = x_tok[uint64_t(r) * kOculto];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * kOculto] = f32_para_bf16_rne(
                fmaf(out_bf, lds_alpha[l][r], bf16_para_f32(x_raw[r]))
            );
        }
    }
}

// 5f-b. Epílogo MoE 4-em-1 MFMA Split-L (`dim3(160, 2)` = 320 CTAs -> 100% das 304 CUs!) para `17 <= L <= 32` (`B=8`):
//       Cada CTA processa 16 colunas × até 16 tokens disjuntos (`x_hc[l]` sem data race!), `Block = 256`, `K_TILE = 320`
//       (`2` iters, `~21,2 KiB` LDS -> `Occ = 3` = 912 slots >= 320 CTAs!).
//       Salto v15 (Wave 8B):
//       - `swizzle_xcd8_linear(wg_id, 320u)` com `c_blk = swz >> 1; y_blk = swz & 1u;` reagrupa as 2 metades L
//         do mesmo `c0` no MESMO XCD (2× reuso L2 intra-XCD de `w_sh_dn`, corta 50% HBM3 de `w_sh_dn`!) e elimina
//         4× false-sharing L2 cross-XCD em `x_hc` e `parcial_rotas`;
//       - Prefetch `kt = 0` (`w_sh_dn` + `sh_act` clamped branchless) disparado NO TOPO antes de `lds_tok`, `lds_sg`
//         e `lds_alpha` (eliminando o `vmcnt(0)` de `tok_ord` que travava o prefetch!);
//       - `lds_alpha` (wave 0, `l_cnt * 4` threads) e `lds_sg` (wave 1, `l_cnt` threads) em PARALELO (5× menor latência
//         de `expf`+fdiv no prólogo!), `wave_s` SGPR e escrita incondicional em `lds.red`.
// @llmdoc Onda 4C Epílogo MoE Split-L `B=8` (`Block=512, Occ=2` = 608 slots >= 320 CTAs, 1 onda):
//         swizzle XCD-8 2× reuso L2 `w_sh_dn`, loads L2+`expf()` paralelos, `__ballot` full-wave64 (5 iters vs 20),
//         `K_TILE=320` com 8 waves Split-K (`3/2` MFMAs/wave, `-1,23 µs/chamada × 50 = -61,6 µs/passo`, 100% lossless).
__global__ __launch_bounds__(512, 2) void kernel_fn_moe_shared_down_reduce_hc_injetar_splitl_bf16(
    const uint16_t* __restrict__ sh_act,
    const uint16_t* __restrict__ w_sh_dn,
    const uint16_t* __restrict__ proj_gate,
    const int64_t* __restrict__ tok_ord,
    const float* __restrict__ parcial_rotas,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t stride_proj,
    uint32_t R,
    uint32_t L
) {
    constexpr uint32_t K_TILE = 320u;
    constexpr uint32_t U64_STRIDE = 80u;

    const uint32_t wg_id = blockIdx.x + gridDim.x * blockIdx.y;
    const uint32_t swz = swizzle_xcd8_linear(wg_id, 320u);
    const uint32_t c0 = (swz >> 1) * 16u;
    const uint32_t l_ini = (swz & 1u) * 16u;
    if (c0 >= kOculto || l_ini >= L) return;
    const uint32_t l_cnt = (L - l_ini < 16u) ? (L - l_ini) : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint8_t lds_tok[kMaxRDec];
    __shared__ uint16_t lds_rows[16][kMoeTopK];
    __shared__ uint8_t lds_n_rotas[16];
    __shared__ float lds_sg[16];
    __shared__ float lds_alpha[16][4];
    __shared__ union {
        struct {
            uint64_t act[16][U64_STRIDE];
            uint64_t w[16][U64_STRIDE];
        } tiles;  // 20.480 B + ~1 KiB = 21,5 KiB -> 2 CTAs/CU = 43 KiB <= 64 KiB (`Occ=2`!)
        float red[8][16][16];
    } lds;

    const uint32_t tok_sub = tid >> 5;   // 0..15
    const uint32_t col_u4 = tid & 31u;   // 0..31
    const bool tem_u4_1 = (col_u4 < 8u);
    const uint32_t col_u4_1 = tem_u4_1 ? (32u + col_u4) : 32u;
    const uint32_t l_safe = (tok_sub < l_cnt) ? (l_ini + tok_sub) : l_ini;

    const uint32_t tok_safe = (tid < R) ? tid : 0u;
    const int64_t tok_raw = tok_ord[tok_safe];
    const bool calc_sg = (tid < l_cnt);
    const bool calc_alpha = (tid >= 16u && tid < 16u + l_cnt * 4u);
    const uint16_t sg_bf = proj_gate[uint64_t(calc_sg ? (l_ini + tid) : l_ini) * stride_proj + kMoeExperts];
    const uint32_t alpha_idx = calc_alpha ? (tid - 16u) : 0u;
    const uint16_t raw_bf = raw_inject[uint64_t(l_ini + (alpha_idx >> 2)) * 4u + (alpha_idx & 3u)];

    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(sh_act + uint64_t(l_safe) * kMoeInter);
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(w_sh_dn + uint64_t(c0 + tok_sub) * kMoeInter);
    uint4 reg_a0 = a_ptr0[col_u4];
    uint4 reg_a1 = a_ptr0[col_u4_1];
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");
    uint4 reg_w0 = w_ptr0[col_u4];
    uint4 reg_w1 = w_ptr0[col_u4_1];
    __builtin_amdgcn_sched_barrier(0);

    if (tid < R) lds_tok[tid] = uint8_t(tok_raw);
    if (calc_sg) lds_sg[tid] = 1.0f / (1.0f + expf(-bf16_para_f32(sg_bf)));
    if (calc_alpha) {
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_bf) * 0.25f));
        lds_alpha[alpha_idx >> 2][alpha_idx & 3u] = 2.0f / (1.0f + expf(-rv));
    }

    lds.tiles.act[tok_sub][(col_u4 * 2u + 0u) ^ tok_sub] = uint64_t(reg_a0.x) | (uint64_t(reg_a0.y) << 32);
    lds.tiles.act[tok_sub][(col_u4 * 2u + 1u) ^ tok_sub] = uint64_t(reg_a0.z) | (uint64_t(reg_a0.w) << 32);
    lds.tiles.w[tok_sub][(col_u4 * 2u + 0u) ^ tok_sub] = uint64_t(reg_w0.x) | (uint64_t(reg_w0.y) << 32);
    lds.tiles.w[tok_sub][(col_u4 * 2u + 1u) ^ tok_sub] = uint64_t(reg_w0.z) | (uint64_t(reg_w0.w) << 32);
    if (tem_u4_1) {
        lds.tiles.act[tok_sub][((col_u4 + 32u) * 2u + 0u) ^ tok_sub] = uint64_t(reg_a1.x) | (uint64_t(reg_a1.y) << 32);
        lds.tiles.act[tok_sub][((col_u4 + 32u) * 2u + 1u) ^ tok_sub] = uint64_t(reg_a1.z) | (uint64_t(reg_a1.w) << 32);
        lds.tiles.w[tok_sub][((col_u4 + 32u) * 2u + 0u) ^ tok_sub] = uint64_t(reg_w1.x) | (uint64_t(reg_w1.y) << 32);
        lds.tiles.w[tok_sub][((col_u4 + 32u) * 2u + 1u) ^ tok_sub] = uint64_t(reg_w1.z) | (uint64_t(reg_w1.w) << 32);
    }
    __syncthreads();

    const uint4* a_ptr1 = a_ptr0 + (K_TILE >> 3);
    const uint4* w_ptr1 = w_ptr0 + (K_TILE >> 3);
    reg_a0 = a_ptr1[col_u4];
    reg_a1 = a_ptr1[col_u4_1];
    asm volatile("" ::: "memory");
    reg_w0 = w_ptr1[col_u4];
    reg_w1 = w_ptr1[col_u4_1];

    // Ballot full-wave64: cada uma das 8 waves processa 2 tokens em 5 iterações (`4×` menos iterações!).
    #pragma unroll
    for (uint32_t tk_pass = 0u; tk_pass < 2u; ++tk_pass) {
        const uint32_t tl = wave_s + tk_pass * 8u;
        if (tl < l_cnt) {
            const uint32_t alvo = l_ini + tl;
            uint32_t cnt = 0u;
            #pragma unroll
            for (uint32_t it = 0u; it < 5u; ++it) {
                const uint32_t r_idx = it * 64u + lane;
                const bool hit = (r_idx < R) && (uint32_t(lds_tok[r_idx]) == alvo);
                const uint64_t b = __ballot(hit);
                if (hit) {
                    const uint32_t pos = cnt + uint32_t(__popcll(b & ((1ULL << lane) - 1ULL)));
                    if (pos < kMoeTopK) lds_rows[tl][pos] = uint16_t(r_idx);
                }
                cnt += uint32_t(__popcll(b));
            }
            if (lane == 0u) lds_n_rotas[tl] = uint8_t((cnt < kMoeTopK) ? cnt : kMoeTopK);
        }
    }

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t mk_ini = (wave_s < 4u) ? (wave_s * 3u) : (12u + (wave_s - 4u) * 2u);
    const uint32_t mk_cnt = (wave_s < 4u) ? 3u : 2u;

    for (uint32_t mk = 0u; mk < mk_cnt; ++mk) {
        const uint32_t col_u64 = (((mk_ini + mk) << 2) + grupo) ^ off16;
        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[off16][col_u64]);
        const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.act[off16][col_u64]);
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
    }
    __syncthreads();

    lds.tiles.act[tok_sub][(col_u4 * 2u + 0u) ^ tok_sub] = uint64_t(reg_a0.x) | (uint64_t(reg_a0.y) << 32);
    lds.tiles.act[tok_sub][(col_u4 * 2u + 1u) ^ tok_sub] = uint64_t(reg_a0.z) | (uint64_t(reg_a0.w) << 32);
    lds.tiles.w[tok_sub][(col_u4 * 2u + 0u) ^ tok_sub] = uint64_t(reg_w0.x) | (uint64_t(reg_w0.y) << 32);
    lds.tiles.w[tok_sub][(col_u4 * 2u + 1u) ^ tok_sub] = uint64_t(reg_w0.z) | (uint64_t(reg_w0.w) << 32);
    if (tem_u4_1) {
        lds.tiles.act[tok_sub][((col_u4 + 32u) * 2u + 0u) ^ tok_sub] = uint64_t(reg_a1.x) | (uint64_t(reg_a1.y) << 32);
        lds.tiles.act[tok_sub][((col_u4 + 32u) * 2u + 1u) ^ tok_sub] = uint64_t(reg_a1.z) | (uint64_t(reg_a1.w) << 32);
        lds.tiles.w[tok_sub][((col_u4 + 32u) * 2u + 0u) ^ tok_sub] = uint64_t(reg_w1.x) | (uint64_t(reg_w1.y) << 32);
        lds.tiles.w[tok_sub][((col_u4 + 32u) * 2u + 1u) ^ tok_sub] = uint64_t(reg_w1.z) | (uint64_t(reg_w1.w) << 32);
    }
    __syncthreads();

    for (uint32_t mk = 0u; mk < mk_cnt; ++mk) {
        const uint32_t col_u64 = (((mk_ini + mk) << 2) + grupo) ^ off16;
        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[off16][col_u64]);
        const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.act[off16][col_u64]);
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
    }
    __syncthreads();

    if (tid < l_cnt * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t l_glob = l_ini + l_loc;
        const uint32_t c_loc = tid & 15u;
        const uint32_t c = c0 + c_loc;

        const float sh_tot =
            ((lds.red[0][l_loc][c_loc] + lds.red[1][l_loc][c_loc]) +
             (lds.red[2][l_loc][c_loc] + lds.red[3][l_loc][c_loc])) +
            ((lds.red[4][l_loc][c_loc] + lds.red[5][l_loc][c_loc]) +
             (lds.red[6][l_loc][c_loc] + lds.red[7][l_loc][c_loc]));
        const float sh_bf = bf16_para_f32(f32_para_bf16_rne(sh_tot));
        float tot = sh_bf * lds_sg[l_loc];

        const uint32_t n_rotas = uint32_t(lds_n_rotas[l_loc]);
        if (n_rotas == kMoeTopK) {
            float pr[kMoeTopK];
            #pragma unroll
            for (uint32_t k = 0u; k < kMoeTopK; ++k) {
                pr[k] = parcial_rotas[uint64_t(lds_rows[l_loc][k]) * kOculto + c];
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kMoeTopK; ++k) {
                tot += pr[k];
            }
        } else {
            for (uint32_t k = 0u; k < n_rotas; ++k) {
                tot += parcial_rotas[uint64_t(lds_rows[l_loc][k]) * kOculto + c];
            }
        }

        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l_glob) * kHcLarg + c;
        uint16_t x_raw[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_raw[r] = x_tok[uint64_t(r) * kOculto];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * kOculto] = f32_para_bf16_rne(
                fmaf(out_bf, lds_alpha[l_loc][r], bf16_para_f32(x_raw[r]))
            );
        }
    }
}

// =================================================================================================
// 6. PROJEÇÃO DE SAÍDA + INJEÇÃO HC FUNDIDAS (`[2560, 6144]` + `hc_injetar`, 49 CAMADAS/PASSO!)
// =================================================================================================

// 6a. Caminho vetorizado `L = 1` (`Grid = 640`, `Block = 256`, 0 LDS, Occ=4, 0 spill).
__global__ __launch_bounds__(256, 4) void kernel_fn_out_proj_hc_injetar_l1_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t c = blockIdx.x * 4u + wave;
    if (c >= kOculto) return;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_in);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_out + uint64_t(c) * kGdnZDim);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 12u; ++it) {  // 12 × 64 × 8 = 6144
        const uint32_t k_u4 = it * 64u + lane;
        acc = dot_u4_bf16_acc(x_u4[k_u4], carregar_u4_nt(w_u4 + k_u4), acc);
    }
    acc = reduzir_soma_wave64(acc);

    if (lane < 4u) {
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(acc));
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_inject[lane]) * 0.25f));
        const float alpha = 2.0f / (1.0f + expf(-rv));
        const uint64_t off_r = uint64_t(lane) * kOculto + c;
        const float xv = bf16_para_f32(x_hc[off_r]);
        x_hc[off_r] = f32_para_bf16_rne(fmaf(out_bf, alpha, xv));
    }
}

// 6b-1. Caminho MFMA 16×16×16 BF16 Split-K=16 `Grid = 320` (`N_BLK = 8`, 100% das 304 CUs!) para `2 <= L <= 8` (`B=1,2`):
//       Block = 1024 (16 waves = 4 waves/SIMD), `K_TILE = 1024` (apenas 6 tiles K = metade das barreiras!), `carregar_u4_nt`
//       em `w_out` (4,98 MB em voo simultâneo), `ds_write_b128` + swizzle XOR 0 conflito, 32,0 KiB LDS (`Occ=2` -> 608 slots
//       >= 320 CTAs, 0 tail wave!), `alpha` em registradores, 0 spill.
// @llmdoc Frente P2 Ciclo-2 `out_proj` `2<=L<=8`: 6 tiles `K_TILE=1024` desenrolados com pipeline pareado depth-2
//         `(x0, x1)` L2 antes de `(w0, w1)` NT + `ptr_para_sgpr_u8` (0 `vmcnt(0)` nos tiles `0..4`!), mantendo
//         `32,0 KiB` LDS (`Occ=2` = 608 slots >= 320 CTAs, `<= 64 VGPRs`, 0 `v_add_co_u32`, 0 spill).
__global__ __launch_bounds__(1024, 2) void kernel_fn_out_proj_hc_injetar_mfma_sk16_k1024_l8_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t L
) {
    constexpr uint32_t K_TILE = 1024u;
    constexpr uint32_t N_KTILES = kGdnZDim / K_TILE;  // 6

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, 320u);
    const uint32_t c0 = bid_sw * 8u;
    if (c0 >= kOculto) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[8][128];
                uint64_t u64[8][256];
            } x;
            union {
                uint4 u4[8][128];
                uint64_t u64[8][256];
            } w;
        } tiles;  // 16.384 + 16.384 = 32.768 B exatos (`Occ=2` em 64 KiB/CU!)
        float red[16][8][8];
    } lds;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t row_sub = wave_s >> 1;                  // 0..7 (SGPR!)
    const uint32_t col_u4 = ((wave_s & 1u) << 6) | lane;   // 0..127 (128 × 8 = 1024 BF16)
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const uint32_t wave_u64_base = wave_s * 16u;
    const uint4* x_row_base = reinterpret_cast<const uint4*>(x_in + uint64_t(row_sub < L ? row_sub : 0u) * kGdnZDim);
    const uint4* w_row_base = reinterpret_cast<const uint4*>(w_out + uint64_t(c0 + row_sub) * kGdnZDim);

    uint4 reg_x = x_row_base[col_u4];
    asm volatile("" ::: "memory");
    uint4 reg_w = carregar_u4_nt(w_row_base + col_u4);

    const uint32_t off16_7 = off16 & 7u;
    #pragma unroll 1
    for (uint32_t kt = 0u; kt < N_KTILES; ++kt) {
        lds.tiles.x.u4[row_sub][col_u4_sw] = reg_x;
        lds.tiles.w.u4[row_sub][col_u4_sw] = reg_w;
        __syncthreads();

        if (kt + 1u < N_KTILES) {
            const uint32_t u4_next = ((kt + 1u) * (K_TILE >> 3)) + col_u4;
            reg_x = x_row_base[u4_next];
            asm volatile("" ::: "memory");
            reg_w = carregar_u4_nt(w_row_base + u4_next);
        }

        // `off16 & 7u` lê sempre índices válidos `0..7` (0 `s_and_saveexec_b64` no laço K!): na MFMA 16×16×16 as
        // linhas/colunas `0..7` de `C` dependem exclusivamente de `off16 < 8`, descartando `off16 >= 8` no epílogo.
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16_7) << 1) | (col_u64 & 1u);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16_7][u64_sw]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.x.u64[off16_7][u64_sw]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        __syncthreads();
    }

    if (off16 < 8u && grupo < 2u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (grupo << 2) + reg;
            lds.red[wave_s][l_loc][off16] = acc[reg];
        }
    }
    __syncthreads();

    if (tid < L * 8u) {
        const uint32_t l = tid >> 3;
        const uint32_t c_loc = tid & 7u;
        const uint32_t c = c0 + c_loc;
        const uint16_t* raw_l = raw_inject + uint64_t(l) * 4u;
        uint16_t* x_tok = x_hc + uint64_t(l) * kHcLarg + c;
        uint16_t xv_bf[4];
        uint16_t raw_bf[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            xv_bf[r] = x_tok[uint64_t(r) * kOculto];
            raw_bf[r] = raw_l[r];
        }
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds.red[w + 0u][l][c_loc] + lds.red[w + 1u][l][c_loc]) +
                   (lds.red[w + 2u][l][c_loc] + lds.red[w + 3u][l][c_loc]);
        }
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_bf[r]) * 0.25f));
            const float alpha = 2.0f / (1.0f + expf(-rv));
            x_tok[uint64_t(r) * kOculto] = f32_para_bf16_rne(fmaf(out_bf, alpha, bf16_para_f32(xv_bf[r])));
        }
    }
}

// 6b-2. Ciclo 7B — Caminho MFMA 16×16×16 BF16 Split-K=8 `Grid = 320` (`N_BLK = 8`, 100% das 304 CUs!) para `9 <= L <= 16` (`B = 4`):
//       Block = 512 (8 waves, 1024 B coalescidos, 4 MFMAs/wave/tile), `K_TILE = 512` (12 tiles fixos desenrolados com
//       prefetch depth-4 `w0..w3` NT + `L2-before-NT` -> 4× MLP HBM3 e 0 `vmcnt(0)` no corpo!),
//       `lds.tiles.w.u64[off16 & 7u]` sem `s_and_saveexec_b64` no K-loop (0 divergência, colunas `8..15` descartadas no epílogo),
//       `ds_write_b128` + swizzle XOR 0 conflito, `lds_alpha[16][4]` escondido sob `w0..w3`, `24,3 KiB` LDS (`Occ=2`), 0 spill.
// @llmdoc Ciclo 7B `out_proj` `9<=L<=16`: 12 tiles desenrolados com depth-4 `w0..w3` NT + `L2-before-NT`,
//         0 `saveexec` no K-loop (`off16 & 7u`) e `lds_alpha` paralelo escondido sob prefetch HBM3 inicial.
template <uint32_t L_MAX>
__global__ __launch_bounds__(512, 2) void kernel_fn_out_proj_hc_injetar_mfma_sk8_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t L
) {
    static_assert(L_MAX == 16u, "L_MAX deve ser 16");
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t N_KTILES = kGdnZDim / K_TILE;  // 12 (fixo)

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, 320u);
    const uint32_t c0 = bid_sw * 8u;
    if (c0 >= kOculto) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t off16_7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    __shared__ float lds_alpha[16][4];  // 256 B
    __shared__ union {
        struct {
            union {
                uint4 u4[16][64];
                uint64_t u64[16][128];
            } x;
            union {
                uint4 u4[8][64];
                uint64_t u64[8][128];
            } w;
        } tiles;  // 16.384 + 8.192 = 24.576 B -> total 24.832 B (`Occ=2`)
        float red[8][16][8];
    } lds;

    const uint32_t row_sub = wave_s;      // 0..7 (SGPR!)
    const uint32_t col_u4 = lane;         // 0..63 (1024 B coalescidos!)
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const uint32_t wave_u64_base = wave_s * 16u;
    const uint4* x_row0_base = reinterpret_cast<const uint4*>(x_in + uint64_t(row_sub < L ? row_sub : 0u) * kGdnZDim) + col_u4;
    const uint4* x_row1_base = reinterpret_cast<const uint4*>(
        x_in + uint64_t((row_sub + 8u) < L ? (row_sub + 8u) : 0u) * kGdnZDim
    ) + col_u4;
    const uint4* w_row_base = reinterpret_cast<const uint4*>(w_out + uint64_t(c0 + row_sub) * kGdnZDim) + col_u4;

    // L2-before-NT + prefetch depth-4 `w0..w3` NT: dispara `raw_inject` + `x_in` (L2) ANTES de 4 loads NT (`w0..w3`),
    // mantendo `64 B/thread` = `10 MiB` HBM3 em voo nas 320 CTAs sem drenar `vmcnt(0)` no prólogo!
    const bool ativo_alpha = (tid < L * 4u);
    const uint16_t raw_b = ativo_alpha ? raw_inject[tid] : 0u;
    uint4 reg_x0 = x_row0_base[0];
    uint4 reg_x1 = x_row1_base[0];
    asm volatile("" ::: "memory");
    uint4 w0 = carregar_u4_nt(w_row_base + 0u * 64u);
    uint4 w1 = carregar_u4_nt(w_row_base + 1u * 64u);
    uint4 w2 = carregar_u4_nt(w_row_base + 2u * 64u);
    uint4 w3 = carregar_u4_nt(w_row_base + 3u * 64u);

    if (ativo_alpha) {
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_b) * 0.25f));
        lds_alpha[tid >> 2][tid & 3u] = 2.0f / (1.0f + expf(-rv));
    }

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    auto executar_tile = [&](const uint4& w_cur, uint32_t kt_x_next, bool tem_x_next,
                             uint4& w_pref, uint32_t kt_w_pref, bool tem_w_pref) {
        lds.tiles.x.u4[row_sub][col_u4_sw] = reg_x0;
        lds.tiles.x.u4[row_sub + 8u][col_u4_sw] = make_uint4(reg_x1.z, reg_x1.w, reg_x1.x, reg_x1.y);
        lds.tiles.w.u4[row_sub][col_u4_sw] = w_cur;
        __syncthreads();

        if (tem_x_next) {
            const uint32_t u4_xn = kt_x_next * 64u;
            reg_x0 = x_row0_base[u4_xn];
            reg_x1 = x_row1_base[u4_xn];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(w_row_base + kt_w_pref * 64u);
        }

        // `off16 & 7u` elimina 100% dos `s_and_saveexec_b64` no K-loop (colunas `8..15` são descartadas no epílogo!).
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_w = (((col_u64 >> 1) ^ off16_7) << 1) | (col_u64 & 1u);
            const uint32_t u64_x = (((col_u64 >> 1) ^ off16_7) << 1) | ((col_u64 & 1u) ^ off16_hi);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16_7][u64_w]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.x.u64[off16][u64_x]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        __syncthreads();
    };

    static_assert(N_KTILES == 12u, "N_KTILES esperado == 12");
    executar_tile(w0,  1u, true,  w0,  4u, true);
    executar_tile(w1,  2u, true,  w1,  5u, true);
    executar_tile(w2,  3u, true,  w2,  6u, true);
    executar_tile(w3,  4u, true,  w3,  7u, true);
    executar_tile(w0,  5u, true,  w0,  8u, true);
    executar_tile(w1,  6u, true,  w1,  9u, true);
    executar_tile(w2,  7u, true,  w2, 10u, true);
    executar_tile(w3,  8u, true,  w3, 11u, true);
    executar_tile(w0,  9u, true,  w0,  0u, false);
    executar_tile(w1, 10u, true,  w1,  0u, false);
    executar_tile(w2, 11u, true,  w2,  0u, false);
    executar_tile(w3,  0u, false, w3,  0u, false);

    if (off16 < 8u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (grupo << 2) + reg;
            lds.red[wave_s][l_loc][off16] = acc[reg];
        }
    }
    __syncthreads();

    if (tid < L * 8u) {
        const uint32_t l = tid >> 3;
        const uint32_t c_loc = tid & 7u;
        const uint32_t c = c0 + c_loc;
        const float tot =
            ((lds.red[0][l][c_loc] + lds.red[1][l][c_loc]) + (lds.red[2][l][c_loc] + lds.red[3][l][c_loc])) +
            ((lds.red[4][l][c_loc] + lds.red[5][l][c_loc]) + (lds.red[6][l][c_loc] + lds.red[7][l][c_loc]));
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l) * kHcLarg + c;
        uint16_t xv_bf[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            xv_bf[r] = x_tok[uint64_t(r) * kOculto];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * kOculto] = f32_para_bf16_rne(fmaf(out_bf, lds_alpha[l][r], bf16_para_f32(xv_bf[r])));
        }
    }
}

// 6c. Caminho MFMA 16×16×16 BF16 Split-K=16 `Grid = 160` (`N_BLK = 16`, `160 < 304 CUs` -> 1 CTA/CU!) para `17 <= L <= 32` (`B = 8`):
//     Block = 1024 (16 waves), `K_TILE = 512` (12 tiles em ping-pong depth-2 `w_a`/`w_b` = **24 barreiras** vs 48 em v7!),
//     `49.664 B <= 64 KiB` LDS (`U64_STRIDE = 128`, `union u4/u64` + `ds_write_b128` + swizzle XOR `col_u4 ^ (row & 15u)`
//     com inversão de metades em `row >= 8` — swizzle XOR reduz conflitos de banco LDS (a verificar em PMC)),
//     `carregar_u4_nt` em `w_out`, `lds_alpha[32][4]` pré-computado 1×/token escondido sob o prefetch HBM3 inicial,
//     epílogo 1-pass `lds.red[16][32][16]`, 0 `atomicAdd`, 0 spill.
// @llmdoc Salto v15 (Wave 8B) `out_proj` `B=8`: `swizzle_xcd8_linear(blockIdx.x, 160u)` (0 false-sharing L2 cross-XCD
//         em `x_hc` RMW), `wave_s` em SGPR (bases `x_in`/`w_out` e `trocar_u64` escalares), clamping branchless em `x_in`
//         (0 `saveexec` no K-loop), prefetch `x_in`+`w_a`/`w_b` NT disparado ANTES de `raw_inject` + `lds_alpha` paralelo
//         em `L * 4` threads (waves 0..1: 4× menor latência de `expf`+fdiv no prólogo) e escrita incondicional em `lds.red`.
__global__ __launch_bounds__(1024, 1) void kernel_fn_out_proj_hc_injetar_mfma_sk16_l32_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t L
) {
    constexpr uint32_t L_MAX = 32u;
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t N_KTILES = kGdnZDim / K_TILE;  // 12 (par)
    constexpr uint32_t U64_STRIDE = 128u;             // 64 uint4 / 128 uint64_t (swizzle XOR sem conflito de banco LDS)

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, 160u);
    const uint32_t c0 = bid_sw * 16u;
    if (c0 >= kOculto) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ float lds_alpha[L_MAX][4];  // 512 B
    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][64];
                uint64_t u64[L_MAX][U64_STRIDE];
            } x;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;  // 32.768 + 16.384 = 49.152 B -> total 49.664 B (`48,5 KiB <= 64 KiB`!)
        float red[16][L_MAX][16];  // 32.768 B (epílogo 1-pass!)
    } lds;

    const uint32_t row_sub = wave_s;      // 0..15 (SGPR!)
    const uint32_t col_u4 = lane;         // 0..63 (1024 B/wave coalescidos!)
    const uint32_t col_u4_sw = col_u4 ^ (row_sub & 15u);
    const bool trocar_u64 = (row_sub >= 8u);
    const uint32_t wave_u64_base = wave_s * 8u;
    const uint4* w_row_base = reinterpret_cast<const uint4*>(w_out + uint64_t(c0 + row_sub) * kGdnZDim);
    const uint4* x_row_base[2] = {
        reinterpret_cast<const uint4*>(x_in + uint64_t(row_sub < L ? row_sub : 0u) * kGdnZDim),
        reinterpret_cast<const uint4*>(x_in + uint64_t((row_sub + 16u) < L ? (row_sub + 16u) : 0u) * kGdnZDim),
    };

    // L2-before-NT + prefetch depth-4 em registradores escalares `w0..w3` (Campanha 2 Onda 2, vencedor em silício):
    // dispara `raw_inject` (L2, 256 B) + `x_in` (L2) ANTES dos 4 loads HBM3 NT `w0..w3` (`64 B/thread` = `10 MiB` em voo
    // nas 160 CTAs -> dobra MLP HBM3 com `priv = 0` e 0 spill!), mantendo `lds_alpha` paralelo em `L * 4` threads!
    const bool ativo_alpha = (tid < L * 4u);
    const uint16_t raw_b = ativo_alpha ? raw_inject[tid] : 0u;
    uint4 reg_x[2];
    reg_x[0] = x_row_base[0][col_u4];
    reg_x[1] = x_row_base[1][col_u4];
    asm volatile("" ::: "memory");
    uint4 w0 = carregar_u4_nt(w_row_base + 0u * 64u + col_u4);
    uint4 w1 = carregar_u4_nt(w_row_base + 1u * 64u + col_u4);
    uint4 w2 = carregar_u4_nt(w_row_base + 2u * 64u + col_u4);
    uint4 w3 = carregar_u4_nt(w_row_base + 3u * 64u + col_u4);

    // Pré-computa `lds_alpha` em paralelo em `L * 4` threads (waves 0..1) 100% sobreposto ao prefetch HBM3 `w0..w3`!
    if (ativo_alpha) {
        const uint32_t l_a = tid >> 2;
        const uint32_t r_a = tid & 3u;
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_b) * 0.25f));
        lds_alpha[l_a][r_a] = 2.0f / (1.0f + expf(-rv));
    }

    F32x4 acc[2];
    acc[0] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    acc[1] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    auto executar_tile = [&](const uint4& w_cur, uint32_t k_x_next, bool tem_x_next,
                             uint4& w_pref, uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            const uint4 xv = trocar_u64
                ? make_uint4(reg_x[mt].z, reg_x[mt].w, reg_x[mt].x, reg_x[mt].y)
                : reg_x[mt];
            lds.tiles.x.u4[l][col_u4_sw] = xv;
        }
        const uint4 wv = trocar_u64
            ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y)
            : w_cur;
        lds.tiles.w.u4[row_sub][col_u4_sw] = wv;
        __syncthreads();

        if (tem_x_next) {
            const uint32_t u4_xn = (k_x_next >> 3) + col_u4;
            reg_x[0] = x_row_base[0][u4_xn];
            reg_x[1] = x_row_base[1][u4_xn];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(w_row_base + (k_w_pref >> 3) + col_u4);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.x.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

    // 12 tiles fixos (`K = 6144 = 12 × 512`) desenrolados com pipeline depth-4 (`w0..w3`): 0 bolha HBM3, `priv = 0`!
    static_assert(N_KTILES == 12u, "N_KTILES esperado == 12");
    executar_tile(w0,  1u * K_TILE, true,  w0,  4u * K_TILE, true);
    executar_tile(w1,  2u * K_TILE, true,  w1,  5u * K_TILE, true);
    executar_tile(w2,  3u * K_TILE, true,  w2,  6u * K_TILE, true);
    executar_tile(w3,  4u * K_TILE, true,  w3,  7u * K_TILE, true);
    executar_tile(w0,  5u * K_TILE, true,  w0,  8u * K_TILE, true);
    executar_tile(w1,  6u * K_TILE, true,  w1,  9u * K_TILE, true);
    executar_tile(w2,  7u * K_TILE, true,  w2, 10u * K_TILE, true);
    executar_tile(w3,  8u * K_TILE, true,  w3, 11u * K_TILE, true);
    executar_tile(w0,  9u * K_TILE, true,  w0,  0u,          false);
    executar_tile(w1, 10u * K_TILE, true,  w1,  0u,          false);
    executar_tile(w2, 11u * K_TILE, true,  w2,  0u,          false);
    executar_tile(w3,  0u,          false, w3,  0u,          false);

    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            lds.red[wave_s][l][off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t c_loc = tid & 15u;
        const uint32_t c = c0 + c_loc;
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds.red[w + 0u][l][c_loc] + lds.red[w + 1u][l][c_loc]) +
                   (lds.red[w + 2u][l][c_loc] + lds.red[w + 3u][l][c_loc]);
        }
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l) * kHcLarg + c;
        uint16_t xv_bf[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            xv_bf[r] = x_tok[uint64_t(r) * kOculto];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * kOculto] = f32_para_bf16_rne(fmaf(out_bf, lds_alpha[l][r], bf16_para_f32(xv_bf[r])));
        }
    }
}

// 6d. Ciclo 5B — `out_proj` Split-K=2 Fase 1 (`Grid = 320` = 160 blocos N × 2 metades K, `Block = 512`, `24 KiB` LDS
//     `Occ = 2` -> 608 slots >= 320 CTAs, 100% das 304 CUs ativas sem tail wave!) para `17 <= L <= 32` (`B = 8`):
//     - Lê `w_out` 1 única vez (`K_HALF = 3072 = 12 × 256`) com prefetch depth-4 `w0..w3` NT + L2-before-NT;
//     - `swizzle_xcd8_linear(blockIdx.x, 320u)` agrupa `(n_blk, sk=0)` e `(n_blk, sk=1)` no MESMO XCD para 100% L2 hit
//       no epílogo (`640 KiB` total em `parcial_out_proj [2, L, 2560]` FP32, 0 `atomicAdd`, 0 arredondamento BF16 intermediário!).
// @llmdoc Ciclo 5B `out_proj` Split-K=2 Fase 1 (`17<=L<=32`): `Grid=320`, `Block=512`, `24 KiB` LDS (`Occ=2`),
//         depth-4 NT `w0..w3`, `ds_write_b128` XOR 0-conflito, `0 ds_bpermute`, `<= 64` VGPRs e 0 spill.
__global__ __launch_bounds__(512, 2) void kernel_fn_out_proj_sk2_mfma_l32_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    float* __restrict__ parcial_out_proj,
    uint32_t L
) {
    constexpr uint32_t L_MAX = 32u;
    constexpr uint32_t K_HALF = kGdnZDim / 2u;  // 3072
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t N_KTILES = K_HALF / K_TILE;  // 12
    constexpr uint32_t U64_STRIDE = 64u;

    const uint32_t swz = swizzle_xcd8_linear(blockIdx.x, 320u);
    const uint32_t n_blk = swz >> 1;  // 0..159
    const uint32_t sk = swz & 1u;     // 0..1
    const uint32_t c0 = n_blk * 16u;
    if (c0 >= kOculto) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t off16_hi = off16 >> 3;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][32];
                uint64_t u64[L_MAX][U64_STRIDE];
            } x;  // 16.384 B
            union {
                uint4 u4[16][32];
                uint64_t u64[16][U64_STRIDE];
            } w;  // 8.192 B -> 24.576 B (`24 KiB <= 32 KiB`, `Occ = 2`!)
        } tiles;
        float red[8][L_MAX][16];  // 16.384 B
    } lds;

    const uint32_t row_sub = tid >> 5;   // 0..15
    const uint32_t col_u4 = tid & 31u;   // 0..31 (512 B coalescidos!)
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const bool trocar_u64_s = (wave_s >= 4u);  // 100% SGPR wave-uniforme!
    const uint32_t wave_u64_base = wave_s * 8u;

    const uint32_t k_sk_u4 = (sk * K_HALF) >> 3;
    const uint4* w_row_base = reinterpret_cast<const uint4*>(w_out + uint64_t(c0 + row_sub) * kGdnZDim) +
                              k_sk_u4 + col_u4;
    const uint32_t l_safe0 = (row_sub < L) ? row_sub : 0u;
    const uint32_t l_safe1 = ((row_sub + 16u) < L) ? (row_sub + 16u) : 0u;
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(x_in + uint64_t(l_safe0) * kGdnZDim) + k_sk_u4 + col_u4;
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(x_in + uint64_t(l_safe1) * kGdnZDim) + k_sk_u4 + col_u4;

    uint4 reg_x0 = x_ptr0[0];
    uint4 reg_x1 = x_ptr1[0];
    asm volatile("" ::: "memory");
    uint4 w0 = carregar_u4_nt(w_row_base + 0u * 32u);
    uint4 w1 = carregar_u4_nt(w_row_base + 1u * 32u);
    uint4 w2 = carregar_u4_nt(w_row_base + 2u * 32u);
    uint4 w3 = carregar_u4_nt(w_row_base + 3u * 32u);

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    auto executar_tile = [&](const uint4& w_cur, uint32_t kt_x_next, bool tem_x_next,
                             uint4& w_pref, uint32_t kt_w_pref, bool tem_w_pref) {
        lds.tiles.x.u4[row_sub][col_u4_sw] = trocar_u64_s
            ? make_uint4(reg_x0.z, reg_x0.w, reg_x0.x, reg_x0.y) : reg_x0;
        lds.tiles.x.u4[16u + row_sub][col_u4_sw] = trocar_u64_s
            ? make_uint4(reg_x1.z, reg_x1.w, reg_x1.x, reg_x1.y) : reg_x1;
        lds.tiles.w.u4[row_sub][col_u4_sw] = trocar_u64_s
            ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y) : w_cur;
        __syncthreads();

        if (tem_x_next) {
            const uint32_t u4_xn = kt_x_next * 32u;
            reg_x0 = x_ptr0[u4_xn];
            reg_x1 = x_ptr1[u4_xn];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(w_row_base + kt_w_pref * 32u);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ off16_hi);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_sw]);
            const BF16x4 a_x0 = __builtin_bit_cast(BF16x4, lds.tiles.x.u64[off16][u64_sw]);
            const BF16x4 a_x1 = __builtin_bit_cast(BF16x4, lds.tiles.x.u64[16u + off16][u64_sw]);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x0, b_w, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x1, b_w, acc1, 0, 0, 0);
        }
        __syncthreads();
    };

    static_assert(N_KTILES == 12u, "N_KTILES esperado == 12");
    executar_tile(w0,  1u, true,  w0,  4u, true);
    executar_tile(w1,  2u, true,  w1,  5u, true);
    executar_tile(w2,  3u, true,  w2,  6u, true);
    executar_tile(w3,  4u, true,  w3,  7u, true);
    executar_tile(w0,  5u, true,  w0,  8u, true);
    executar_tile(w1,  6u, true,  w1,  9u, true);
    executar_tile(w2,  7u, true,  w2, 10u, true);
    executar_tile(w3,  8u, true,  w3, 11u, true);
    executar_tile(w0,  9u, true,  w0,  0u, false);
    executar_tile(w1, 10u, true,  w1,  0u, false);
    executar_tile(w2, 11u, true,  w2,  0u, false);
    executar_tile(w3,  0u, false, w3,  0u, false);

    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[wave_s][l_loc][off16] = acc0[reg];
        lds.red[wave_s][16u + l_loc][off16] = acc1[reg];
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t c_loc = tid & 15u;
        const float s0 = (lds.red[0][l][c_loc] + lds.red[1][l][c_loc]) +
                         (lds.red[2][l][c_loc] + lds.red[3][l][c_loc]);
        const float s1 = (lds.red[4][l][c_loc] + lds.red[5][l][c_loc]) +
                         (lds.red[6][l][c_loc] + lds.red[7][l][c_loc]);
        parcial_out_proj[(uint64_t(sk) * L + l) * kOculto + (c0 + c_loc)] = s0 + s1;
    }
}

// 6e. Ciclo 5B — `out_proj` Split-K=2 Fase 2 Epílogo HC (`Grid = 320`, `Block = 256`, `256 B` LDS `Occ = 4`):
//     Usa o mesmo `swizzle_xcd8_linear(blockIdx.x, 320u)` -> `n_blk = swz >> 1` no MESMO XCD da Fase 1 (100% L2 hit
//     em `parcial_out_proj[0]` e `parcial_out_proj[1]`), soma em FP32, aplica 1 arredondamento BF16 RNE e injeta
//     nos 4 ramos de `x_hc` (`x_hc += alpha * out_bf`).
// @llmdoc Ciclo 5B `out_proj` Split-K=2 Fase 2 Epílogo: soma determinística `part[0] + part[1]` FP32 + `hc_injetar`
//         no mesmo XCD da Fase 1 (`256 B` LDS, `Occ=4`, `0` `atomicAdd`, `0 ds_bpermute`, 0 spill).
__global__ __launch_bounds__(256, 4) void kernel_fn_out_proj_sk2_epilogo_hc_injetar_bf16(
    const float* __restrict__ parcial_out_proj,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t L
) {
    const uint32_t swz = swizzle_xcd8_linear(blockIdx.x, 320u);
    const uint32_t n_blk = swz >> 1;   // 0..159 (mesmo XCD da Fase 1!)
    const uint32_t l_half = swz & 1u;  // 0..1
    const uint32_t c0 = n_blk * 16u;
    const uint32_t l_base = l_half * 16u;
    if (c0 >= kOculto || l_base >= L) return;

    __shared__ float lds_alpha[16][4];  // 256 B (`Occ = 4`!)

    const uint32_t tid = threadIdx.x;
    const uint32_t l_ativos = ((L - l_base) < 16u) ? (L - l_base) : 16u;
    if (tid < l_ativos * 4u) {
        const uint32_t l_a = tid >> 2;
        const uint32_t r_a = tid & 3u;
        const float rv = bf16_para_f32(
            f32_para_bf16_rne(bf16_para_f32(raw_inject[uint64_t(l_base + l_a) * 4u + r_a]) * 0.25f)
        );
        lds_alpha[l_a][r_a] = 2.0f / (1.0f + expf(-rv));
    }
    __syncthreads();

    const uint32_t l_loc = tid >> 4;
    const uint32_t c_loc = tid & 15u;
    const uint32_t l = l_base + l_loc;
    if (l < L) {
        const uint32_t c = c0 + c_loc;
        const uint64_t stride_sk = uint64_t(L) * kOculto;
        const uint64_t off_p = uint64_t(l) * kOculto + c;
        const float tot = parcial_out_proj[off_p] + parcial_out_proj[stride_sk + off_p];
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l) * kHcLarg + c;
        uint16_t xv_bf[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            xv_bf[r] = x_tok[uint64_t(r) * kOculto];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * kOculto] = f32_para_bf16_rne(
                fmaf(out_bf, lds_alpha[l_loc][r], bf16_para_f32(xv_bf[r]))
            );
        }
    }
}

// =================================================================================================
// 7. GEMM SKINNY BF16 MFMA (`C = A @ W^T`, `<= 12,7 KiB` LDS `Occ=4`) + GEMM SKINNY DUPLO (0 CÓPIA PESO)
// =================================================================================================

template <bool NT_W>
__global__ __launch_bounds__(256, 4) void kernel_fn_gemm_skinny_l1_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t N,
    uint32_t K
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t n = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + uint64_t(n) * K);
    const uint32_t k_u4_total = K >> 3;

    float acc = 0.0f;
    for (uint32_t k_u4 = lane; k_u4 < k_u4_total; k_u4 += 64u) {
        const uint4 wv = NT_W ? carregar_u4_nt(w_u4 + k_u4) : w_u4[k_u4];
        acc = dot_u4_bf16_acc(a_u4[k_u4], wv, acc);
    }
    acc = reduzir_soma_wave64(acc);

    if (lane == 0u) {
        C[n] = f32_para_bf16_rne(acc);
    }
}

// @llmdoc Salto v15 (Wave 8B) GEMM skinny `sk16`: `swizzle_xcd8_linear(blockIdx.x, gridDim.x)`, `carregar_u4_nt`
//         em `W`, `U64_STRIDE=128` com `ds_write_b128` + swizzle XOR (`<1u>`: `32,0 KiB Occ=2` vs `33,0 KiB Occ=1`!),
//         `wave_s` SGPR, clamping branchless `A`/`W` (0 `saveexec` no K-loop), depth-2 `w_a`/`w_b` + epílogo 1-pass.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(1024, (M_BLKS == 1u) ? 2 : 1) void kernel_fn_gemm_skinny_mfma_sk16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const uint32_t n_base = bid_sw * 16u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][64];
                uint64_t u64[L_MAX][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;  // <1u>: 32.768 B (`Occ=2`!); <2u>: 49.152 B (`Occ=1`)
        float red[16][L_MAX][16];  // Epílogo 1-pass!
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = wave_s;
    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const bool trocar_u64 = (row_sub >= 8u);
    const uint32_t wave_u64_base = wave_s * 8u;
    const uint32_t n_ktiles = K >> 9;

    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l = (mt << 4) + row_sub;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l < L ? l : 0u) * K);
    }
    const uint32_t n_glob_r = n_base + row_sub;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + uint64_t(n_glob_r < N ? n_glob_r : 0u) * K);

    uint4 reg_a[M_BLKS];
    uint4 w_a;
    uint4 w_b;

    auto carregar_a = [&](uint32_t k_off) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            reg_a[mt] = a_ptr[mt][u4_off];
        }
    };

    auto executar_tile = [&](const uint4& w_cur, uint32_t k_a_next, bool tem_a_next,
                             uint4& w_pref, uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            const uint4 av = trocar_u64
                ? make_uint4(reg_a[mt].z, reg_a[mt].w, reg_a[mt].x, reg_a[mt].y)
                : reg_a[mt];
            lds.tiles.a.u4[l][col_u4_sw] = av;
        }
        const uint4 wv = trocar_u64
            ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y)
            : w_cur;
        lds.tiles.w.u4[row_sub][col_u4_sw] = wv;
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next);
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(w_ptr + (k_w_pref >> 3) + col_u4);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

    carregar_a(0u);
    asm volatile("" ::: "memory");
    if (n_ktiles == 5u) {
        uint4 w0 = carregar_u4_nt(w_ptr + col_u4);
        uint4 w1 = carregar_u4_nt(w_ptr + 64u + col_u4);
        uint4 w2 = carregar_u4_nt(w_ptr + 128u + col_u4);
        executar_tile(w0, 1u * K_TILE, true,  w0, 3u * K_TILE, true);
        executar_tile(w1, 2u * K_TILE, true,  w1, 4u * K_TILE, true);
        executar_tile(w2, 3u * K_TILE, true,  w2, 0u,          false);
        executar_tile(w0, 4u * K_TILE, true,  w0, 0u,          false);
        executar_tile(w1, 0u,          false, w1, 0u,          false);
    } else {
        w_a = carregar_u4_nt(w_ptr + col_u4);
        if (n_ktiles > 1u) {
            w_b = carregar_u4_nt(w_ptr + 64u + col_u4);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_tile(w_a, (kt + 1u) * K_TILE, true,
                          w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_tile(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                          w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_tile(w_a, 0u, false, w_a, 0u, false);
        }
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            lds.red[wave_s][l][off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; w += 4u) {
                tot += (lds.red[w + 0u][l][n_loc] + lds.red[w + 1u][l][n_loc]) +
                       (lds.red[w + 2u][l][n_loc] + lds.red[w + 3u][l][n_loc]);
            }
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// 7a-2. GEMM skinny largo `N > 3200, K % 512 == 0, 2 <= L <= 16`: `N_COLS = 16, K_TILE = 512, Block = 512` (Split-K=8!).
//       Especializado por `L_CAP in {4, 8, 16}`:
//       - `L_CAP = 4` (`B = 1`): `20 KiB` LDS -> **`Occ=3` = 912 slots** (elimina 100% da tail wave em QSA `gx16=872`!);
//       - `L_CAP = 8` (`B = 2`): `24 KiB` LDS (`Occ=2`); `L_CAP = 16` (`B = 4`): `32 KiB` LDS (`Occ=2`, `K_TILE=512`).
//       Depth-2 ping-pong `w_a[2]`/`w_b[2]` com `carregar_u4_nt`, clamping branchless `w_ptr0`/`w_ptr1` (`0 s_and_saveexec`),
//       e fast-path desenrolado `n_ktiles == 5u` (`K = 2560`), 0 `atomicAdd`, 0 spill.
// @llmdoc Salto v16-BoB (Wave 9B) GEMM skinny `sk8_k512<4/8/16>`: `swizzle_xcd8_linear`, `wave_s` SGPR (`readfirstlane`),
//         `asm volatile("" ::: "memory")` ordenando `carregar_a` antes de `carregar_w_nt` e escrita sem branches por `reg`
//         em `lds.red` (0 tail wave QSA em `L<=4`, 0 spill, ordem FP32 preservada bit-a-bit frente à v15).
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, (L_CAP == 4u) ? 3 : 2) void kernel_fn_gemm_skinny_mfma_sk8_k512_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u, "L_CAP deve ser 4, 8 ou 16");
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;
    constexpr uint32_t A_LOADS = (L_CAP == 16u) ? 2u : 1u;

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const uint32_t n_base = bid_sw * 16u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_CAP][64];
                uint64_t u64[L_CAP][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;
        float red[8][L_CAP][16];
    } lds;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t col_u4 = lane;       // 0..63 (1024 B/linha coalescidos!)
    const uint32_t col_u4_sw = col_u4 ^ wave_s;
    const uint32_t wave_u64_base = wave_s * 16u;
    const uint32_t n_ktiles = K >> 9;

    const uint32_t w_row0 = wave_s;
    const uint32_t w_row1 = wave_s + 8u;
    const uint32_t n_glob0 = n_base + w_row0;
    const uint32_t n_glob1 = n_base + w_row1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K);
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K);

    auto carregar_a = [&](uint32_t k_off, uint4 (&dst)[A_LOADS]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                const uint32_t l_safe = (wave_s < L) ? wave_s : 0u;
                dst[0] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K)[u4_off];
            }
        } else {
            #pragma unroll
            for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                const uint32_t l = (ai << 3) + wave_s;
                const uint32_t l_safe = (l < L) ? l : 0u;
                dst[ai] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K)[u4_off];
            }
        }
    };

    auto carregar_w_nt = [&](uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    uint4 reg_a[A_LOADS];
    uint4 w_a[2];
    uint4 w_b[2];
    const uint32_t a_row = (L_CAP == 4u) ? (off16 & 3u) : ((L_CAP == 8u) ? (off16 & 7u) : off16);
    const uint32_t a_row_sw7 = a_row & 7u;
    const uint32_t a_row_hi = a_row >> 3;
    const uint32_t off16_sw7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        // `ds_write_b128` com swizzle XOR 128-bit + inversão `u64` para linhas `>= 8`: metade dos `ds_write`, 0 conflito!
        lds.tiles.w.u4[w_row0][col_u4_sw] = w_cur[0];
        lds.tiles.w.u4[w_row1][col_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                lds.tiles.a.u4[wave_s][col_u4_sw] = reg_a[0];
            }
        } else {
            lds.tiles.a.u4[wave_s][col_u4_sw] = reg_a[0];
            if constexpr (A_LOADS == 2u) {
                lds.tiles.a.u4[wave_s + 8u][col_u4_sw] =
                    make_uint4(reg_a[1].z, reg_a[1].w, reg_a[1].x, reg_a[1].y);
            }
        }
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next, reg_a);
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            carregar_w_nt(k_w_pref, w_pref);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_w = (((col_u64 >> 1) ^ off16_sw7) << 1) | ((col_u64 & 1u) ^ off16_hi);
            const uint32_t u64_a = (((col_u64 >> 1) ^ a_row_sw7) << 1) | ((col_u64 & 1u) ^ a_row_hi);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_w]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[a_row][u64_a]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        __syncthreads();
    };

    if (n_ktiles == 5u) {
        // Caso quente `K = 2560` (100% de `in_proj`/`qkv`/`ple` Flash-Next): 5 tiles desenrolados com depth-2 NT!
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        carregar_w_nt(1u * K_TILE, w_b);
        executar_passo(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
        executar_passo(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
        executar_passo(w_a, 3u * K_TILE, true,  w_a, 4u * K_TILE, true);
        executar_passo(w_b, 4u * K_TILE, true,  w_b, 0u,          false);
        executar_passo(w_a, 0u,          false, w_a, 0u,          false);
    } else {
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(K_TILE, w_b);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(w_a, (kt + 1u) * K_TILE, true,
                           w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_passo(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                           w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(w_a, 0u, false, w_a, 0u, false);
        }
    }

    if constexpr (L_CAP == 4u) {
        if (grupo == 0u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][reg][off16] = acc[reg];
            }
        }
    } else if constexpr (L_CAP == 8u) {
        if (grupo < 2u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float tot =
                ((lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) + (lds.red[2][l][n_loc] + lds.red[3][l][n_loc])) +
                ((lds.red[4][l][n_loc] + lds.red[5][l][n_loc]) + (lds.red[6][l][n_loc] + lds.red[7][l][n_loc]));
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// 7a-3. GEMM skinny largo `N > 3200, K % 256 == 0, 17 <= L <= 32` (`B = 8`, ou fallback `K % 256 == 0`):
//       `N_COLS = 32, K_TILE = 256, Block = 512` (`2×Split-N × 4×Split-K`), `carregar_u4_nt` em `W`, depth-2 ping-pong
//       `w_a[2]`/`w_b[2]` intercalado entre `mk=0..1` e `mk=2..3`, clamping branchless `A`/`W` (`0 s_and_saveexec`),
//       fast-path desenrolado `n_ktiles == 10u` (`K = 2560`), XOR-swizzle 0 conflito (`<= 32 KiB`, `Occ=2`), 0 spill.
// @llmdoc Salto v8 GEMM skinny `k256_n32`: NT streaming em `W` + depth-2 intercalado + branchless + `K=2560` desenrolado.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(512, 2) void kernel_fn_gemm_skinny_mfma_k256_n32_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 256u;

    const uint32_t bid_sw = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const uint32_t n_base = bid_sw * 32u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t w_n = wave_s >> 2;     // 0..1 -> 16 colunas cada (SGPR!)
    const uint32_t w_k = wave_s & 3u;     // 0..3 -> 64 BF16/tile (4 MFMAs, SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[L_MAX][64];
            uint64_t w[32][64];
        } tiles;
        float red[4][L_MAX][32];
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 5;   // 0..15
    const uint32_t col_u4 = tid & 31u;   // 0..31 (512 B/linha coalescidos!)
    const uint32_t c0 = col_u4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t s0 = c0 ^ row_sub;
    const uint32_t s1 = c1 ^ row_sub;
    const uint32_t wave_u64_base = w_k * 16u;
    const uint32_t w_row = (w_n << 4) + off16;
    const uint32_t n_ktiles = K >> 8;

    // Ponteiros clamped branchless (`0 s_and_saveexec` -> `vmcnt(2)` real com 4 `global_load_dwordx4 ... nt` em voo!).
    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l = (mt << 4) + row_sub;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l < L ? l : 0u) * K);
    }
    const uint32_t n_glob0 = n_base + row_sub;
    const uint32_t n_glob1 = n_base + 16u + row_sub;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K);
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K);

    auto carregar_a = [&](uint32_t k_off, uint4 (&dst)[M_BLKS]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            dst[mt] = a_ptr[mt][u4_off];
        }
    };

    auto carregar_w_nt = [&](uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    uint4 reg_a[M_BLKS];
    uint4 w_a[2];
    uint4 w_b[2];

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            lds.tiles.a[l][s0] = uint64_t(reg_a[mt].x) | (uint64_t(reg_a[mt].y) << 32);
            lds.tiles.a[l][s1] = uint64_t(reg_a[mt].z) | (uint64_t(reg_a[mt].w) << 32);
        }
        lds.tiles.w[row_sub][s0] = uint64_t(w_cur[0].x) | (uint64_t(w_cur[0].y) << 32);
        lds.tiles.w[row_sub][s1] = uint64_t(w_cur[0].z) | (uint64_t(w_cur[0].w) << 32);
        lds.tiles.w[row_sub + 16u][s0] = uint64_t(w_cur[1].x) | (uint64_t(w_cur[1].y) << 32);
        lds.tiles.w[row_sub + 16u][s1] = uint64_t(w_cur[1].z) | (uint64_t(w_cur[1].w) << 32);
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next, reg_a);
        }
        // Impede o scheduler LLVM de antecipar `carregar_w_nt` (HBM3) antes de `carregar_a` (L2),
        // preservando `s_waitcnt vmcnt(2)` real em vez de drenar `vmcnt(0)` no passo seguinte!
        asm volatile("" ::: "memory");

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_swiz = (wave_u64_base + (mk << 2) + grupo) ^ off16;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[w_row][col_swiz]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[(mt << 4) + off16][col_swiz]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        if (tem_w_pref) {
            carregar_w_nt(k_w_pref, w_pref);
        }
        #pragma unroll
        for (uint32_t mk = 2u; mk < 4u; ++mk) {
            const uint32_t col_swiz = (wave_u64_base + (mk << 2) + grupo) ^ off16;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[w_row][col_swiz]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[(mt << 4) + off16][col_swiz]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

    if (n_ktiles == 10u) {
        // Caso quente `K = 2560` (`in_proj`/`qkv`/`ple` Flash-Next em `B = 8`): 10 tiles desenrolados com `vmcnt(2)`!
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        carregar_w_nt(1u * K_TILE, w_b);
        executar_passo(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
        executar_passo(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
        executar_passo(w_a, 3u * K_TILE, true,  w_a, 4u * K_TILE, true);
        executar_passo(w_b, 4u * K_TILE, true,  w_b, 5u * K_TILE, true);
        executar_passo(w_a, 5u * K_TILE, true,  w_a, 6u * K_TILE, true);
        executar_passo(w_b, 6u * K_TILE, true,  w_b, 7u * K_TILE, true);
        executar_passo(w_a, 7u * K_TILE, true,  w_a, 8u * K_TILE, true);
        executar_passo(w_b, 8u * K_TILE, true,  w_b, 9u * K_TILE, true);
        executar_passo(w_a, 9u * K_TILE, true,  w_a, 0u,          false);
        executar_passo(w_b, 0u,          false, w_b, 0u,          false);
    } else {
        carregar_a(0u, reg_a);
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(K_TILE, w_b);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(w_a, (kt + 1u) * K_TILE, true,
                           w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_passo(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                           w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(w_a, 0u, false, w_a, 0u, false);
        }
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            lds.red[w_k][l][(w_n << 4) + off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < L * 32u; idx += 512u) {
        const uint32_t l = idx >> 5;
        const uint32_t n_loc = idx & 31u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float tot =
                (lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) +
                (lds.red[2][l][n_loc] + lds.red[3][l][n_loc]);
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// 7a-3b. GEMM skinny ultra-largo Onda 2 `N_COLS = 64` (`4 Split-N × 4 Split-K`, `Block = 1024` = 16 waves/CTA!)
//        para `N > 9728` (`N = 16480` GDN `in_proj` 36×/passo e `N = 13312` QSA `qkv_proj` 12×/passo!), `K % 256 == 0`:
//        - Em `N = 16480`, `Grid = ceil(16480 / 64) = 258 CTAs <= 304 CUs` (e `208 CTAs` em QSA `13312`!):
//          ELIMINA 100% da tail wave de `sk8_k512<4u>` (`1030 > 912` em B=1!) e do desbalanceamento 2× nas 211 CUs
//          gargalo de `k256_n32<2u>` (`515 CTAs` em B=8!), com 16 waves/CU (4 waves/SIMD) e 4× reuso de `A`!
//        - `lds_a[2][L_CAP][64]` double-buffer (`4/16/32 KiB`) + `lds.w[16][16][16]` wave-privado (`32 KiB`, 0 barreira
//          cross-wave!) = `36/48/64 KiB <= 64 KiB` -> corta as barreiras de `K = 2560` pela METADE (`20 -> 10`!)!
//        - `carregar_u4_nt` ping-pong `w_a[2]`/`w_b[2]` (`128 B` = cacheline cheia!), `swizzle_xcd8_linear`,
//          `K = 2560` desenrolado em 10 passos com `L2-before-NT` (`asm memory`), `<= 80` VGPRs e 0 spill!
// @llmdoc Campanha 2 Onda 2 (Frente C) GEMM skinny `N>9728` (`16480` GDN / `13312` QSA, `2<=L<=32`): `N_COLS=64`
//         (`258/208 <= 304` CTAs = 1 onda!), `Block=1024` (`4×4` waves), `lds_a[2]` double-buffer + `lds.w[16]`
//         wave-privado (`36/48/64 KiB` LDS), 10 barreiras em `K=2560`, `128 B` cachelines NT, `<= 128` VGPRs e 0 spill.
template <uint32_t L_CAP>
__global__ __launch_bounds__(1024, 1) void kernel_fn_gemm_skinny_mfma_sk4n4_k256_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(L_CAP == 4u || L_CAP == 16u || L_CAP == 32u, "L_CAP deve ser 4, 16 ou 32");
    constexpr uint32_t M_BLKS = (L_CAP == 32u) ? 2u : 1u;
    constexpr uint32_t K_TILE = 256u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 64u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t w_n = wave_s >> 2;     // 0..3 -> 4 tiles N de 16 (64 colunas/CTA, SGPR!)
    const uint32_t w_k = wave_s & 3u;     // 0..3 -> Split-K=4 (64 BF16 = 4 MFMAs/wave, SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        uint4 u4[L_CAP][32];
        uint64_t u64[L_CAP][64];
    } lds_a[2];                                 // 4 / 16 / 32 KiB (double-buffer K_TILE=256, `ds_write_b128` 0-conflito!)
    __shared__ union {
        union {
            uint4 u4[16][16][8];
            uint64_t u64[16][16][16];
        } w;                                    // 32 KiB (2 KiB wave-privado, `ds_write_b128` 0-conflito!)
        float red[4][L_CAP][64];                // 4 / 16 / 32 KiB -> total 36 / 48 / 64 KiB <= 64 KiB!
    } lds;

    const uint32_t n_ktiles = K >> 8;

    // 1024 threads cobrem até `32 linhas × 32 uint4 (256 BF16)` -> no máximo 1 único `uint4` de `A` por thread!
    // `ativo_a` e `a_trocar_s` são 100% SGPR wave-uniforme -> ZERO `s_and_saveexec` e metade dos `ds_write` (`ds_write_b128`)!
    const uint32_t a_row = tid >> 5;            // 0..31
    const uint32_t a_col_u4 = tid & 31u;        // 0..31
    const bool ativo_a = (L_CAP == 32u) ? true : ((L_CAP == 16u) ? (wave_s < 8u) : (wave_s < 2u));
    const bool a_trocar_s = (L_CAP != 4u) && ((wave_s & 4u) != 0u);
    const uint32_t a_safe = (a_row < L) ? a_row : 0u;
    const uint4* a_ptr = reinterpret_cast<const uint4*>(A + uint64_t(a_safe) * K) + a_col_u4;
    const uint32_t a_swz = (L_CAP == 4u) ? (a_row & 3u) : (a_row & 15u);
    const uint32_t a_u4_sw = a_col_u4 ^ a_swz;

    // Cada wave carrega `16 linhas × 64 BF16` = `2 uint4/lane` em cachelines cheias de `128 B` (`8 lanes × 16 B`)!
    const uint32_t w_r_sub = lane >> 3;         // 0..7
    const uint32_t w_c_u4 = lane & 7u;          // 0..7 -> 128 B/linha (1 cacheline cheia!)
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_u4_sw = w_c_u4 ^ w_r_sub;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t wk_u64_base = w_k * 16u;

    const uint32_t n_glob0 = n_base + wn_row_base + r0;
    const uint32_t n_glob1 = n_base + wn_row_base + r1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;

    auto gravar_a = [&](uint32_t buf, const uint4& ra) {
        if (ativo_a) {
            const uint4 av = a_trocar_s ? make_uint4(ra.z, ra.w, ra.x, ra.y) : ra;
            lds_a[buf].u4[a_row][a_u4_sw] = av;
        }
    };

    auto carregar_w_nt = [&](uint32_t kt_idx, uint4 (&dst)[2]) {
        const uint32_t u4_off = (kt_idx * K_TILE) >> 3;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t a_row_base = (L_CAP == 4u) ? (off16 & 3u) : off16;
    const uint32_t a_hi = (L_CAP == 4u) ? 0u : (off16 >> 3);
    const uint32_t off16_7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    if constexpr (L_CAP == 16u) {
        if (n_ktiles == 10u) {
            // Ciclo 7B (SOMENTE `<16u>`, `-2,09%` medido em silício; `<4u>` e `<32u>` preservam depth-2 da M2!):
            // Pipeline depth-3 `w0/w1/w2` + `ra_a/ra_b` com `L2-before-NT` (6 × uint4 NT em voo, <= 128 VGPRs, Occ=1).
            uint4 w0[2], w1[2], w2[2];
            const uint4 ra0 = ativo_a ? a_ptr[0] : make_uint4(0u, 0u, 0u, 0u);
            asm volatile("" ::: "memory");
            carregar_w_nt(0u, w0);
            gravar_a(0u, ra0);

            uint4 ra_a = ativo_a ? a_ptr[(1u * K_TILE) >> 3] : make_uint4(0u, 0u, 0u, 0u);
            asm volatile("" ::: "memory");
            carregar_w_nt(1u, w1);

            uint4 ra_b = ativo_a ? a_ptr[(2u * K_TILE) >> 3] : make_uint4(0u, 0u, 0u, 0u);
            asm volatile("" ::: "memory");
            carregar_w_nt(2u, w2);
            __syncthreads();

            auto passo_d3 = [&](const uint4 (&w_cur)[2], uint32_t cur_buf,
                                uint4& ra_cur, bool tem_a_cur,
                                uint32_t kt_pref, bool tem_pref,
                                uint4& ra_pref, uint4 (&w_pref)[2]) {
                lds.w.u4[wave_s][r0][w_u4_sw] = w_cur[0];
                lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
                if (tem_a_cur) {
                    gravar_a(cur_buf ^ 1u, ra_cur);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();

                if (tem_pref) {
                    if (ativo_a) {
                        ra_pref = a_ptr[(kt_pref * K_TILE) >> 3];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("" ::: "memory");
                    carregar_w_nt(kt_pref, w_pref);
                    __builtin_amdgcn_sched_barrier(0);
                }

                #pragma unroll
                for (uint32_t mk = 0u; mk < 4u; ++mk) {
                    const uint32_t col_w = (mk << 2) + grupo;
                    const uint32_t w_u64_sw = (((col_w >> 1) ^ off16_7) << 1) | ((col_w & 1u) ^ off16_hi);
                    const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw]);
                    const uint32_t col_a = wk_u64_base + col_w;
                    const uint32_t a_u64_sw = (((col_a >> 1) ^ a_row_base) << 1) | ((col_a & 1u) ^ a_hi);
                    const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw]);
                    acc[0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[0], 0, 0, 0);
                }
                __syncthreads();
            };

            passo_d3(w0, 0u, ra_a, true,  3u, true,  ra_a, w0);
            passo_d3(w1, 1u, ra_b, true,  4u, true,  ra_b, w1);
            passo_d3(w2, 0u, ra_a, true,  5u, true,  ra_a, w2);
            passo_d3(w0, 1u, ra_b, true,  6u, true,  ra_b, w0);
            passo_d3(w1, 0u, ra_a, true,  7u, true,  ra_a, w1);
            passo_d3(w2, 1u, ra_b, true,  8u, true,  ra_b, w2);
            passo_d3(w0, 0u, ra_a, true,  9u, true,  ra_a, w0);
            passo_d3(w1, 1u, ra_b, true,  0u, false, ra_b, w1);
            passo_d3(w2, 0u, ra_a, true,  0u, false, ra_a, w2);
            passo_d3(w0, 1u, ra_b, false, 0u, false, ra_b, w0);
        } else {
            uint4 w_a[2];
            uint4 w_b[2];
            uint4 ra0 = ativo_a ? a_ptr[0] : make_uint4(0u, 0u, 0u, 0u);
            asm volatile("" ::: "memory");
            carregar_w_nt(0u, w_a);
            gravar_a(0u, ra0);
            uint4 ra_pend = make_uint4(0u, 0u, 0u, 0u);
            if (n_ktiles > 1u) {
                if (ativo_a) ra_pend = a_ptr[(1u * K_TILE) >> 3];
                asm volatile("" ::: "memory");
                carregar_w_nt(1u, w_b);
            }
            __syncthreads();

            auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t cur_buf,
                                      bool tem_a_pend,
                                      uint32_t kt_pref, bool tem_pref,
                                      uint4 (&w_pref)[2]) {
                lds.w.u4[wave_s][r0][w_u4_sw] = w_cur[0];
                lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
                if (tem_a_pend) {
                    gravar_a(cur_buf ^ 1u, ra_pend);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();

                if (tem_pref) {
                    if (ativo_a) {
                        ra_pend = a_ptr[(kt_pref * K_TILE) >> 3];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("" ::: "memory");
                    carregar_w_nt(kt_pref, w_pref);
                    __builtin_amdgcn_sched_barrier(0);
                }

                #pragma unroll
                for (uint32_t mk = 0u; mk < 4u; ++mk) {
                    const uint32_t col_w = (mk << 2) + grupo;
                    const uint32_t w_u64_sw = (((col_w >> 1) ^ off16_7) << 1) | ((col_w & 1u) ^ off16_hi);
                    const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw]);
                    const uint32_t col_a = wk_u64_base + col_w;
                    const uint32_t a_u64_sw = (((col_a >> 1) ^ a_row_base) << 1) | ((col_a & 1u) ^ a_hi);
                    const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw]);
                    acc[0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[0], 0, 0, 0);
                }
                __syncthreads();
            };

            #pragma unroll 1
            for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
                executar_passo(w_a, 0u, true,
                               kt + 2u, (kt + 2u < n_ktiles), w_a);
                executar_passo(w_b, 1u, (kt + 2u < n_ktiles),
                               kt + 3u, (kt + 3u < n_ktiles), w_b);
            }
            if ((n_ktiles & 1u) != 0u) {
                executar_passo(w_a, 0u, false, 0u, false, w_a);
            }
        }
    } else {
        // Fila FIFO VMEM rigorosa (M2 preservado integralmente para `<4u>` e `<32u>`):
        uint4 w_a[2];
        uint4 w_b[2];
        uint4 ra0 = ativo_a ? a_ptr[0] : make_uint4(0u, 0u, 0u, 0u);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        gravar_a(0u, ra0);
        uint4 ra_pend = make_uint4(0u, 0u, 0u, 0u);
        if (n_ktiles > 1u) {
            if (ativo_a) ra_pend = a_ptr[(1u * K_TILE) >> 3];
            asm volatile("" ::: "memory");
            carregar_w_nt(1u, w_b);
        }
        __syncthreads();

        auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t cur_buf,
                                  bool tem_a_pend,
                                  uint32_t kt_pref, bool tem_pref,
                                  uint4 (&w_pref)[2]) {
            lds.w.u4[wave_s][r0][w_u4_sw] = w_cur[0];
            lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
            if (tem_a_pend) {
                gravar_a(cur_buf ^ 1u, ra_pend);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            if (tem_pref) {
                if (ativo_a) {
                    ra_pend = a_ptr[(kt_pref * K_TILE) >> 3];
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
                carregar_w_nt(kt_pref, w_pref);
                __builtin_amdgcn_sched_barrier(0);
            }

            #pragma unroll
            for (uint32_t mk = 0u; mk < 4u; ++mk) {
                const uint32_t col_w = (mk << 2) + grupo;
                const uint32_t w_u64_sw = (((col_w >> 1) ^ off16_7) << 1) | ((col_w & 1u) ^ off16_hi);
                const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw]);
                const uint32_t col_a = wk_u64_base + col_w;
                const uint32_t a_u64_sw = (((col_a >> 1) ^ a_row_base) << 1) | ((col_a & 1u) ^ a_hi);
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                    const uint32_t a_r = (L_CAP == 4u) ? a_row_base : ((mt << 4) + off16);
                    const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[a_r][a_u64_sw]);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
                }
            }
            __syncthreads();
        };

        if (n_ktiles == 10u) {
            executar_passo(w_a, 0u, true,  2u, true,  w_a);
            executar_passo(w_b, 1u, true,  3u, true,  w_b);
            executar_passo(w_a, 0u, true,  4u, true,  w_a);
            executar_passo(w_b, 1u, true,  5u, true,  w_b);
            executar_passo(w_a, 0u, true,  6u, true,  w_a);
            executar_passo(w_b, 1u, true,  7u, true,  w_b);
            executar_passo(w_a, 0u, true,  8u, true,  w_a);
            executar_passo(w_b, 1u, true,  9u, true,  w_b);
            executar_passo(w_a, 0u, true,  0u, false, w_a);
            executar_passo(w_b, 1u, false, 0u, false, w_b);
        } else {
            #pragma unroll 1
            for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
                executar_passo(w_a, 0u, true,
                               kt + 2u, (kt + 2u < n_ktiles), w_a);
                executar_passo(w_b, 1u, (kt + 2u < n_ktiles),
                               kt + 3u, (kt + 3u < n_ktiles), w_b);
            }
            if ((n_ktiles & 1u) != 0u) {
                executar_passo(w_a, 0u, false, 0u, false, w_a);
            }
        }
    }

    const uint32_t col_out = wn_row_base + off16;
    if constexpr (L_CAP == 4u) {
        if (grupo == 0u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[w_k][reg][col_out] = acc[0][reg];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                const uint32_t l_loc = (mt << 4) + (grupo << 2) + reg;
                lds.red[w_k][l_loc][col_out] = acc[mt][reg];
            }
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < L * 64u; idx += 1024u) {
        const uint32_t l = idx >> 6;
        const uint32_t n_loc = idx & 63u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float tot =
                (lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) +
                (lds.red[2][l][n_loc] + lds.red[3][l][n_loc]);
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

template <uint32_t M_BLKS, uint32_t N_TILES>
__global__ __launch_bounds__(256, 4) void kernel_fn_gemm_skinny_mfma_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    static_assert(N_TILES == 1u || N_TILES == 2u, "N_TILES deve ser 1 ou 2");

    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t N_COLS = N_TILES * 16u;
    constexpr uint32_t K_TILE = (M_BLKS == 2u && N_TILES == 2u) ? 64u : 128u;
    constexpr uint32_t U64_STRIDE = (K_TILE >> 2) + 1u;
    constexpr uint32_t MK_ITERS = K_TILE >> 6;
    constexpr uint32_t COL_U4_BITS = (K_TILE == 128u) ? 4u : 3u;
    constexpr uint32_t COL_U4_MASK = (1u << COL_U4_BITS) - 1u;
    constexpr uint32_t ROW_PAR = 256u >> COL_U4_BITS;
    constexpr uint32_t A_LOADS = L_MAX / ROW_PAR;
    constexpr uint32_t W_LOADS = N_COLS / ROW_PAR;

    const uint32_t n_base = blockIdx.x * N_COLS;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[L_MAX][U64_STRIDE];
            uint64_t w[N_COLS][U64_STRIDE];
        } tiles;
        float red[4][16][N_COLS];
    } lds;

    F32x4 acc[M_BLKS][N_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            acc[mt][nt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t row_sub = tid >> COL_U4_BITS;
    const uint32_t col_u4 = tid & COL_U4_MASK;
    const uint32_t wave_u64_base = wave * (MK_ITERS << 2);
    const uint32_t n_ktiles = (K + K_TILE - 1u) / K_TILE;

    uint4 reg_a[A_LOADS];
    uint4 reg_w[W_LOADS];

    {
        const uint32_t k_elem = col_u4 << 3;
        const bool k_ok = (k_elem < K);
        #pragma unroll
        for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
            const uint32_t l = ai * ROW_PAR + row_sub;
            reg_a[ai] = (l < L && k_ok)
                ? *reinterpret_cast<const uint4*>(A + uint64_t(l) * K + k_elem)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_LOADS; ++wi) {
            const uint32_t w_loc = wi * ROW_PAR + row_sub;
            const uint32_t n_glob = n_base + w_loc;
            reg_w[wi] = (n_glob < N && k_ok)
                ? *reinterpret_cast<const uint4*>(W + uint64_t(n_glob) * K + k_elem)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    #pragma unroll 1
    for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
        #pragma unroll
        for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
            const uint32_t l = ai * ROW_PAR + row_sub;
            lds.tiles.a[l][col_u4 * 2u + 0u] = uint64_t(reg_a[ai].x) | (uint64_t(reg_a[ai].y) << 32);
            lds.tiles.a[l][col_u4 * 2u + 1u] = uint64_t(reg_a[ai].z) | (uint64_t(reg_a[ai].w) << 32);
        }
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_LOADS; ++wi) {
            const uint32_t w_loc = wi * ROW_PAR + row_sub;
            lds.tiles.w[w_loc][col_u4 * 2u + 0u] = uint64_t(reg_w[wi].x) | (uint64_t(reg_w[wi].y) << 32);
            lds.tiles.w[w_loc][col_u4 * 2u + 1u] = uint64_t(reg_w[wi].z) | (uint64_t(reg_w[wi].w) << 32);
        }
        __syncthreads();

        if (kt + 1u < n_ktiles) {
            const uint32_t k_elem_next = (kt + 1u) * K_TILE + (col_u4 << 3);
            const bool k_ok_next = (k_elem_next < K);
            #pragma unroll
            for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                const uint32_t l = ai * ROW_PAR + row_sub;
                reg_a[ai] = (l < L && k_ok_next)
                    ? *reinterpret_cast<const uint4*>(A + uint64_t(l) * K + k_elem_next)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (uint32_t wi = 0u; wi < W_LOADS; ++wi) {
                const uint32_t w_loc = wi * ROW_PAR + row_sub;
                const uint32_t n_glob = n_base + w_loc;
                reg_w[wi] = (n_glob < N && k_ok_next)
                    ? *reinterpret_cast<const uint4*>(W + uint64_t(n_glob) * K + k_elem_next)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < MK_ITERS; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            BF16x4 a_vec[M_BLKS];
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                a_vec[mt] = __builtin_bit_cast(BF16x4, lds.tiles.a[(mt << 4) + off16][col_u64]);
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[(nt << 4) + off16][col_u64]);
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                    acc[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec[mt], b_w, acc[mt][nt], 0, 0, 0);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l_base = mt << 4;
        if (mt > 0u) __syncthreads();
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                const uint32_t l_loc = (grupo << 2) + reg;
                if (l_base + l_loc < L) {
                    lds.red[wave][l_loc][(nt << 4) + off16] = acc[mt][nt][reg];
                }
            }
        }
        __syncthreads();

        const uint32_t l_rem = (L > l_base) ? ((L - l_base < 16u) ? (L - l_base) : 16u) : 0u;
        for (uint32_t idx = tid; idx < l_rem * N_COLS; idx += 256u) {
            const uint32_t l_loc = idx / N_COLS;
            const uint32_t n_loc = idx % N_COLS;
            const uint32_t n_glob = n_base + n_loc;
            if (n_glob < N) {
                const float tot =
                    lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc] +
                    lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc];
                C[uint64_t(l_base + l_loc) * N + n_glob] = f32_para_bf16_rne(tot);
            }
        }
    }
}

// 7b. GEMM Skinny Duplo (`C1 = A @ W1^T`, `C2 = A @ W2^T` em 1 único launch sem concatenar/duplicar pesos HBM3!).
//     Usado para fundir `gate.weight [513, 2560]` + `shared_expert.gate_up_proj.weight [1280, 2560]` (49×/passo)
//     e `PLE key_proj [10240, 2560]` + `value_proj [2560, 2560]`, mantendo 100% compartilhamento de tensores HBM3!
template <bool NT_W>
__global__ __launch_bounds__(256, 4) void kernel_fn_gemm_skinny_duplo_l1_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    const uint32_t bid = blockIdx.x;
    const bool eh_seg = (bid >= blks1);
    const uint32_t blk_loc = eh_seg ? (bid - blks1) : bid;
    const uint32_t N = eh_seg ? N2 : N1;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t n = blk_loc * 4u + wave;
    if (n >= N) return;

    const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + uint64_t(n) * K);
    const uint32_t k_u4_total = K >> 3;

    float acc = 0.0f;
    for (uint32_t k_u4 = lane; k_u4 < k_u4_total; k_u4 += 64u) {
        const uint4 wv = NT_W ? carregar_u4_nt(w_u4 + k_u4) : w_u4[k_u4];
        acc = dot_u4_bf16_acc(a_u4[k_u4], wv, acc);
    }
    acc = reduzir_soma_wave64(acc);

    if (lane == 0u) {
        C[n] = f32_para_bf16_rne(acc);
    }
}

// @llmdoc Salto v15 (Wave 8B) GEMM skinny duplo `sk16`: `swizzle_xcd8_linear(blockIdx.x, gridDim.x)`, `carregar_u4_nt`
//         em `W1`/`W2` (elimina ~437 MB/passo de poluição L2 em `gate+shared_gate_up`!), `U64_STRIDE=128` com
//         `ds_write_b128` + swizzle XOR (`<1u>`: `32,0 KiB Occ=2`!), `wave_s` SGPR, branchless `A`/`W`, depth-2 `w_a`/`w_b`
//         (`K=2560` desenrolado) e epílogo 1-pass.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(1024, (M_BLKS == 1u) ? 2 : 1) void kernel_fn_gemm_skinny_duplo_mfma_sk16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 16u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][64];
                uint64_t u64[L_MAX][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;  // <1u>: 32.768 B (`Occ=2`!); <2u>: 49.152 B (`Occ=1`)
        float red[16][L_MAX][16];  // Epílogo 1-pass!
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = wave_s;
    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const bool trocar_u64 = (row_sub >= 8u);
    const uint32_t wave_u64_base = wave_s * 8u;
    const uint32_t n_ktiles = K >> 9;

    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l = (mt << 4) + row_sub;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l < L ? l : 0u) * K);
    }
    const uint32_t n_glob_r = n_base + row_sub;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + uint64_t(n_glob_r < N ? n_glob_r : 0u) * K);

    uint4 reg_a[M_BLKS];
    uint4 w_a;
    uint4 w_b;

    auto carregar_a = [&](uint32_t k_off) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            reg_a[mt] = a_ptr[mt][u4_off];
        }
    };

    auto executar_tile = [&](const uint4& w_cur, uint32_t k_a_next, bool tem_a_next,
                             uint4& w_pref, uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            const uint4 av = trocar_u64
                ? make_uint4(reg_a[mt].z, reg_a[mt].w, reg_a[mt].x, reg_a[mt].y)
                : reg_a[mt];
            lds.tiles.a.u4[l][col_u4_sw] = av;
        }
        const uint4 wv = trocar_u64
            ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y)
            : w_cur;
        lds.tiles.w.u4[row_sub][col_u4_sw] = wv;
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next);
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(w_ptr + (k_w_pref >> 3) + col_u4);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

    carregar_a(0u);
    asm volatile("" ::: "memory");
    if (n_ktiles == 5u) {
        uint4 w0 = carregar_u4_nt(w_ptr + col_u4);
        uint4 w1 = carregar_u4_nt(w_ptr + 64u + col_u4);
        uint4 w2 = carregar_u4_nt(w_ptr + 128u + col_u4);
        executar_tile(w0, 1u * K_TILE, true,  w0, 3u * K_TILE, true);
        executar_tile(w1, 2u * K_TILE, true,  w1, 4u * K_TILE, true);
        executar_tile(w2, 3u * K_TILE, true,  w2, 0u,          false);
        executar_tile(w0, 4u * K_TILE, true,  w0, 0u,          false);
        executar_tile(w1, 0u,          false, w1, 0u,          false);
    } else {
        w_a = carregar_u4_nt(w_ptr + col_u4);
        if (n_ktiles > 1u) {
            w_b = carregar_u4_nt(w_ptr + 64u + col_u4);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_tile(w_a, (kt + 1u) * K_TILE, true,
                          w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_tile(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                          w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_tile(w_a, 0u, false, w_a, 0u, false);
        }
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            lds.red[wave_s][l][off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; w += 4u) {
                tot += (lds.red[w + 0u][l][n_loc] + lds.red[w + 1u][l][n_loc]) +
                       (lds.red[w + 2u][l][n_loc] + lds.red[w + 3u][l][n_loc]);
            }
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// 7b-1b. Ciclo 7B — GEMM skinny duplo `N_BLK = 8` (`Block = 512`, `K_TILE = 512`, `Split-K = 8`) para
//        `(ceil(N1/8) + ceil(N2/8)) <= 304 && K % 512 == 0` (`MoE gate [513, 2560] + shared_gu [1280, 2560]` 49×/passo!):
//        - `Grid`: `113 -> 225 CTAs <= 304 CUs` (2,0× mais CUs ativas, 0 tail wave, `28 CTAs/XCD`!);
//        - `LDS`: `16 / 24 / 40 KiB` (`Occ = 4 / 2 / 1`), `ds_write_b128` XOR 0-conflito (swap compile-time!),
//          0 `saveexec` no K-loop (`off16 & 7u`), `swizzle_xcd8_linear`, `wave_s` SGPR;
//        - Fast-path `K = 2560` (`n_ktiles == 5u`): `L_CAP == 8/16` dispara 100% de `A` e 100% de `W` (`w0..w4`) no prólogo!
//          `L_CAP == 32` usa depth-2 NT + `L2-before-NT` (0 `vmcnt(0)` no corpo, `<= 128 VGPRs`, 0 spill!).
// @llmdoc Ciclo 7B Flash GEMM skinny duplo `N_BLK=8`: dobra CTAs em `MoE gate+shgu` (`113->225 CTAs <= 304`),
//         `Block=512`, `K_TILE=512`, `ds_write_b128` XOR, 0 `saveexec` no K-loop, depth-4/5 NT + `L2-before-NT`.
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, (L_CAP == 8u) ? 4 : ((L_CAP == 16u) ? 2 : 1))
void kernel_fn_gemm_skinny_duplo_mfma_sk8_n8_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    static_assert(L_CAP == 8u || L_CAP == 16u || L_CAP == 32u, "L_CAP deve ser 8, 16 ou 32");
    constexpr uint32_t M_BLKS = (L_CAP == 32u) ? 2u : 1u;
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;
    constexpr uint32_t A_LOADS = L_CAP >> 3;  // 1 (L<=8), 2 (L<=16), 4 (L<=32)

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 8u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_CAP][64];
                uint64_t u64[L_CAP][U64_STRIDE];
            } a;
            union {
                uint4 u4[8][64];
                uint64_t u64[8][U64_STRIDE];
            } w;
        } tiles;  // 16 / 24 / 40 KiB
        float red[8][L_CAP][8];
    } lds;

    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ wave_s;
    const uint32_t wave_u64_base = wave_s * 16u;
    const uint32_t n_ktiles = K >> 9;

    const uint32_t n_glob_w = n_base + wave_s;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + uint64_t(n_glob_w < N ? n_glob_w : 0u) * K) + col_u4;

    const uint4* a_ptr[A_LOADS];
    #pragma unroll
    for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
        const uint32_t l_raw = (ai << 3) + wave_s;
        a_ptr[ai] = reinterpret_cast<const uint4*>(A + uint64_t(l_raw < L ? l_raw : 0u) * K) + col_u4;
    }

    const uint32_t w_row = off16 & 7u;
    const uint32_t a_row_base = (L_CAP == 8u) ? (off16 & 7u) : off16;
    const uint32_t a_sw7 = a_row_base & 7u;
    const uint32_t a_hi = a_row_base >> 3;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto gravar_a_tile = [&](const uint4 (&ra)[A_LOADS]) {
        #pragma unroll
        for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
            const uint32_t r = (ai << 3) + wave_s;
            if ((ai & 1u) != 0u) {
                lds.tiles.a.u4[r][col_u4_sw] = make_uint4(ra[ai].z, ra[ai].w, ra[ai].x, ra[ai].y);
            } else {
                lds.tiles.a.u4[r][col_u4_sw] = ra[ai];
            }
        }
    };

    auto computar_tile = [&]() {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_w = (((col_u64 >> 1) ^ w_row) << 1) | (col_u64 & 1u);
            const uint32_t u64_a = (((col_u64 >> 1) ^ a_sw7) << 1) | ((col_u64 & 1u) ^ a_hi);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[w_row][u64_w]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + a_row_base][u64_a]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
    };

    if (n_ktiles == 5u) {
        if constexpr (L_CAP == 8u) {
            // 100% de `A` e 100% de `W` (`w0..w4`) disparados no prólogo -> 0 `global_load` no corpo, 0 `vmcnt(0)`!
            uint4 ra0[1], ra1[1], ra2[1], ra3[1], ra4[1];
            ra0[0] = a_ptr[0][0u];
            ra1[0] = a_ptr[0][64u];
            ra2[0] = a_ptr[0][128u];
            ra3[0] = a_ptr[0][192u];
            ra4[0] = a_ptr[0][256u];
            asm volatile("" ::: "memory");
            const uint4 w0 = carregar_u4_nt(w_ptr + 0u);
            const uint4 w1 = carregar_u4_nt(w_ptr + 64u);
            const uint4 w2 = carregar_u4_nt(w_ptr + 128u);
            const uint4 w3 = carregar_u4_nt(w_ptr + 192u);
            const uint4 w4 = carregar_u4_nt(w_ptr + 256u);

            gravar_a_tile(ra0); lds.tiles.w.u4[wave_s][col_u4_sw] = w0; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra1); lds.tiles.w.u4[wave_s][col_u4_sw] = w1; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra2); lds.tiles.w.u4[wave_s][col_u4_sw] = w2; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra3); lds.tiles.w.u4[wave_s][col_u4_sw] = w3; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra4); lds.tiles.w.u4[wave_s][col_u4_sw] = w4; __syncthreads(); computar_tile(); __syncthreads();
        } else if constexpr (L_CAP == 16u) {
            // 100% de `A` (`5 × 2 = 10 uint4`) + 100% de `W` (`w0..w4`) no prólogo -> `~96 VGPRs <= 128`, `Occ=2`!
            uint4 ra0[2], ra1[2], ra2[2], ra3[2], ra4[2];
            #pragma unroll
            for (uint32_t ai = 0u; ai < 2u; ++ai) {
                ra0[ai] = a_ptr[ai][0u];
                ra1[ai] = a_ptr[ai][64u];
                ra2[ai] = a_ptr[ai][128u];
                ra3[ai] = a_ptr[ai][192u];
                ra4[ai] = a_ptr[ai][256u];
            }
            asm volatile("" ::: "memory");
            const uint4 w0 = carregar_u4_nt(w_ptr + 0u);
            const uint4 w1 = carregar_u4_nt(w_ptr + 64u);
            const uint4 w2 = carregar_u4_nt(w_ptr + 128u);
            const uint4 w3 = carregar_u4_nt(w_ptr + 192u);
            const uint4 w4 = carregar_u4_nt(w_ptr + 256u);

            gravar_a_tile(ra0); lds.tiles.w.u4[wave_s][col_u4_sw] = w0; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra1); lds.tiles.w.u4[wave_s][col_u4_sw] = w1; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra2); lds.tiles.w.u4[wave_s][col_u4_sw] = w2; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra3); lds.tiles.w.u4[wave_s][col_u4_sw] = w3; __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra4); lds.tiles.w.u4[wave_s][col_u4_sw] = w4; __syncthreads(); computar_tile(); __syncthreads();
        } else {
            uint4 reg_a[A_LOADS];
            #pragma unroll
            for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                reg_a[ai] = a_ptr[ai][0u];
            }
            asm volatile("" ::: "memory");
            uint4 w_a = carregar_u4_nt(w_ptr + 0u);
            uint4 w_b = carregar_u4_nt(w_ptr + 64u);

            auto passo_l32 = [&](const uint4& w_cur, uint32_t u4_a_next, bool tem_a,
                                 uint4& w_pref, uint32_t u4_w_pref, bool tem_w) {
                gravar_a_tile(reg_a);
                lds.tiles.w.u4[wave_s][col_u4_sw] = w_cur;
                __syncthreads();
                if (tem_a) {
                    #pragma unroll
                    for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                        reg_a[ai] = a_ptr[ai][u4_a_next];
                    }
                }
                asm volatile("" ::: "memory");
                if (tem_w) {
                    w_pref = carregar_u4_nt(w_ptr + u4_w_pref);
                }
                computar_tile();
                __syncthreads();
            };
            passo_l32(w_a,  64u, true,  w_a, 128u, true);
            passo_l32(w_b, 128u, true,  w_b, 192u, true);
            passo_l32(w_a, 192u, true,  w_a, 256u, true);
            passo_l32(w_b, 256u, true,  w_b,   0u, false);
            passo_l32(w_a,   0u, false, w_a,   0u, false);
        }
    } else {
        uint4 reg_a[A_LOADS];
        #pragma unroll
        for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
            reg_a[ai] = a_ptr[ai][0u];
        }
        asm volatile("" ::: "memory");
        uint4 w_a = carregar_u4_nt(w_ptr + 0u);
        uint4 w_b = (n_ktiles > 1u) ? carregar_u4_nt(w_ptr + 64u) : make_uint4(0u, 0u, 0u, 0u);

        auto passo_gen = [&](const uint4& w_cur, uint32_t kt_a, bool tem_a,
                             uint4& w_pref, uint32_t kt_w, bool tem_w) {
            gravar_a_tile(reg_a);
            lds.tiles.w.u4[wave_s][col_u4_sw] = w_cur;
            __syncthreads();
            if (tem_a) {
                const uint32_t u4_off = (kt_a * K_TILE) >> 3;
                #pragma unroll
                for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                    reg_a[ai] = a_ptr[ai][u4_off];
                }
            }
            asm volatile("" ::: "memory");
            if (tem_w) {
                w_pref = carregar_u4_nt(w_ptr + ((kt_w * K_TILE) >> 3));
            }
            computar_tile();
            __syncthreads();
        };

        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            passo_gen(w_a, kt + 1u, true, w_a, kt + 2u, (kt + 2u < n_ktiles));
            passo_gen(w_b, kt + 2u, (kt + 2u < n_ktiles), w_b, kt + 3u, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            passo_gen(w_a, 0u, false, w_a, 0u, false);
        }
    }

    if (off16 < 8u) {
        if constexpr (L_CAP == 8u) {
            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.red[wave_s][(grupo << 2) + reg][off16] = acc[0][reg];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.red[wave_s][(mt << 4) + (grupo << 2) + reg][off16] = acc[mt][reg];
                }
            }
        }
    }
    __syncthreads();

    if (tid < L * 8u) {
        const uint32_t l_loc = tid >> 3;
        const uint32_t n_loc = tid & 7u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float s0 = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                             (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
            const float s1 = (lds.red[4][l_loc][n_loc] + lds.red[5][l_loc][n_loc]) +
                             (lds.red[6][l_loc][n_loc] + lds.red[7][l_loc][n_loc]);
            C[uint64_t(l_loc) * N + n_glob] = f32_para_bf16_rne(s0 + s1);
        }
    }
}

// 7b-2. GEMM skinny duplo largo `K % 512 == 0, 2 <= L <= 16`: `N_COLS = 16, K_TILE = 512, Block = 512` (Split-K=8!).
//       Especializado em `L_CAP in {4, 8, 16}`: `<4u>` usa `20 KiB` LDS (`Occ=3` = 912 slots >= 872 CTAs QSA!),
//       depth-2 ping-pong `w_a[2]`/`w_b[2]` com `carregar_u4_nt`, clamping branchless `w_ptr0`/`w_ptr1` e `K=2560` desenrolado.
// @llmdoc Salto v16-BoB (Wave 9B) GEMM skinny duplo `sk8_k512<4/8/16>`: `swizzle_xcd8_linear`, `wave_s` SGPR,
//         `asm volatile("" ::: "memory")` ordenando `carregar_a` antes de `carregar_w_nt` e `lds.red` sem branches por `reg`
//         (ordem FP32 preservada bit-a-bit frente à v15).
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, (L_CAP == 4u) ? 3 : 2) void kernel_fn_gemm_skinny_duplo_mfma_sk8_k512_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u, "L_CAP deve ser 4, 8 ou 16");
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;
    constexpr uint32_t A_LOADS = (L_CAP == 16u) ? 2u : 1u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 16u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[L_CAP][U64_STRIDE];
            uint64_t w[16][U64_STRIDE];
        } tiles;
        float red[8][L_CAP][16];
    } lds;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t col_u4 = lane;
    const uint32_t c0 = col_u4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t wave_u64_base = wave_s * 16u;
    const uint32_t n_ktiles = K >> 9;

    const uint32_t w_row0 = wave_s;
    const uint32_t w_row1 = wave_s + 8u;
    const uint32_t n_glob0 = n_base + w_row0;
    const uint32_t n_glob1 = n_base + w_row1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K);
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K);

    auto carregar_a = [&](uint32_t k_off, uint4 (&dst)[A_LOADS]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                const uint32_t l_safe = (wave_s < L) ? wave_s : 0u;
                dst[0] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K)[u4_off];
            }
        } else {
            #pragma unroll
            for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                const uint32_t l = (ai << 3) + wave_s;
                const uint32_t l_safe = (l < L) ? l : 0u;
                dst[ai] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K)[u4_off];
            }
        }
    };

    auto carregar_w_nt = [&](uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    uint4 reg_a[A_LOADS];
    uint4 w_a[2];
    uint4 w_b[2];
    const uint32_t a_row = (L_CAP == 4u) ? (off16 & 3u) : ((L_CAP == 8u) ? (off16 & 7u) : off16);

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                lds.tiles.a[wave_s][c0 ^ wave_s] = uint64_t(reg_a[0].x) | (uint64_t(reg_a[0].y) << 32);
                lds.tiles.a[wave_s][c1 ^ wave_s] = uint64_t(reg_a[0].z) | (uint64_t(reg_a[0].w) << 32);
            }
        } else {
            #pragma unroll
            for (uint32_t ai = 0u; ai < A_LOADS; ++ai) {
                const uint32_t l = (ai << 3) + wave_s;
                lds.tiles.a[l][c0 ^ l] = uint64_t(reg_a[ai].x) | (uint64_t(reg_a[ai].y) << 32);
                lds.tiles.a[l][c1 ^ l] = uint64_t(reg_a[ai].z) | (uint64_t(reg_a[ai].w) << 32);
            }
        }
        lds.tiles.w[w_row0][c0 ^ w_row0] = uint64_t(w_cur[0].x) | (uint64_t(w_cur[0].y) << 32);
        lds.tiles.w[w_row0][c1 ^ w_row0] = uint64_t(w_cur[0].z) | (uint64_t(w_cur[0].w) << 32);
        lds.tiles.w[w_row1][c0 ^ w_row1] = uint64_t(w_cur[1].x) | (uint64_t(w_cur[1].y) << 32);
        lds.tiles.w[w_row1][c1 ^ w_row1] = uint64_t(w_cur[1].z) | (uint64_t(w_cur[1].w) << 32);
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next, reg_a);
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            carregar_w_nt(k_w_pref, w_pref);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[off16][col_u64 ^ off16]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[a_row][col_u64 ^ a_row]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        __syncthreads();
    };

    if (n_ktiles == 5u) {
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        carregar_w_nt(1u * K_TILE, w_b);
        executar_passo(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
        executar_passo(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
        executar_passo(w_a, 3u * K_TILE, true,  w_a, 4u * K_TILE, true);
        executar_passo(w_b, 4u * K_TILE, true,  w_b, 0u,          false);
        executar_passo(w_a, 0u,          false, w_a, 0u,          false);
    } else {
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(K_TILE, w_b);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(w_a, (kt + 1u) * K_TILE, true,
                           w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_passo(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                           w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(w_a, 0u, false, w_a, 0u, false);
        }
    }

    if constexpr (L_CAP == 4u) {
        if (grupo == 0u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][reg][off16] = acc[reg];
            }
        }
    } else if constexpr (L_CAP == 8u) {
        if (grupo < 2u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float tot =
                ((lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) + (lds.red[2][l][n_loc] + lds.red[3][l][n_loc])) +
                ((lds.red[4][l][n_loc] + lds.red[5][l][n_loc]) + (lds.red[6][l][n_loc] + lds.red[7][l][n_loc]));
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// 7b-2b. Onda 4A GEMM skinny duplo `N1 + N2 > 9728, K % 256 == 0, 17 <= L <= 32` (`B = 8`, ex. QSA `qkv` 12800):
//        `N_COLS = 64` (`4 Split-N × 4 Split-K`, `Block = 1024`), `200 CTAs <= 304` (1 onda sem tail wave!),
//        `lds_a[2]` double-buffer (32 KiB) + `lds.w[16]` wave-privado (32 KiB) = 64 KiB LDS, 1 barreira/tile e
//        `K = 2560` desenrolado em 10 passos com `L2-before-NT` (`0-ULP` idêntico a `k256_n32`, `-3,5 µs/chamada`).
// @llmdoc Onda 4A GEMM skinny duplo `B=8` (`17<=L<=32, N1+N2>9728, K%256==0`): `N_COLS=64` (`SK4×SN4`, `Block=1024`,
//         `200 CTAs <= 304` = 1 onda, `lds_a[2]` + `lds.w[16]` wave-privado, `<= 128 VGPRs` e 0 spill).
__global__ __launch_bounds__(1024, 1) void kernel_fn_gemm_skinny_duplo_mfma_sk4n4_k256_l32_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 256u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 64u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_n = wave_s >> 2;
    const uint32_t w_k = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        uint4 u4[32][32];
        uint64_t u64[32][64];
    } lds_a[2];
    __shared__ union {
        union {
            uint4 u4[16][16][8];
            uint64_t u64[16][16][16];
        } w;
        float red[4][32][64];
    } lds;

    const uint32_t n_ktiles = K >> 8;

    const uint32_t a_row = tid >> 5;
    const uint32_t a_col_u4 = tid & 31u;
    const bool a_trocar_s = ((wave_s & 4u) != 0u);
    const uint32_t a_safe = (a_row < L) ? a_row : 0u;
    const uint4* a_ptr = reinterpret_cast<const uint4*>(A + uint64_t(a_safe) * K) + a_col_u4;
    const uint32_t a_u4_sw = a_col_u4 ^ (a_row & 15u);

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_u4_sw = w_c_u4 ^ w_r_sub;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t wk_u64_base = w_k * 16u;

    const uint32_t n_glob0 = n_base + wn_row_base + r0;
    const uint32_t n_glob1 = n_base + wn_row_base + r1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;

    auto gravar_a = [&](uint32_t buf, const uint4& ra) {
        const uint4 av = a_trocar_s ? make_uint4(ra.z, ra.w, ra.x, ra.y) : ra;
        lds_a[buf].u4[a_row][a_u4_sw] = av;
    };
    auto carregar_w_nt = [&](uint32_t kt_idx, uint4 (&dst)[2]) {
        const uint32_t u4_off = (kt_idx * K_TILE) >> 3;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t off16_7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    uint4 w_a[2], w_b[2];
    const uint4 ra0 = a_ptr[0];
    asm volatile("" ::: "memory");
    carregar_w_nt(0u, w_a);
    gravar_a(0u, ra0);
    uint4 ra_pend = make_uint4(0u, 0u, 0u, 0u);
    if (n_ktiles > 1u) {
        ra_pend = a_ptr[(1u * K_TILE) >> 3];
        asm volatile("" ::: "memory");
        carregar_w_nt(1u, w_b);
    }
    __syncthreads();

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t cur_buf,
                              bool tem_a_pend, uint32_t kt_pref, bool tem_pref,
                              uint4 (&w_pref)[2]) {
        lds.w.u4[wave_s][r0][w_u4_sw] = w_cur[0];
        lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
        if (tem_a_pend) gravar_a(cur_buf ^ 1u, ra_pend);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        if (tem_pref) {
            ra_pend = a_ptr[(kt_pref * K_TILE) >> 3];
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("" ::: "memory");
            carregar_w_nt(kt_pref, w_pref);
            __builtin_amdgcn_sched_barrier(0);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t w_u64_sw = (((col_w >> 1) ^ off16_7) << 1) | ((col_w & 1u) ^ off16_hi);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw]);
            const uint32_t col_a = wk_u64_base + col_w;
            const uint32_t a_u64_sw = (((col_a >> 1) ^ off16) << 1) | ((col_a & 1u) ^ off16_hi);
            const BF16x4 ax0 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw]);
            const BF16x4 ax1 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[16u + off16][a_u64_sw]);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax0, b_w, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax1, b_w, acc1, 0, 0, 0);
        }
        __syncthreads();
    };

    if (n_ktiles == 10u) {
        executar_passo(w_a, 0u, true,  2u, true,  w_a);
        executar_passo(w_b, 1u, true,  3u, true,  w_b);
        executar_passo(w_a, 0u, true,  4u, true,  w_a);
        executar_passo(w_b, 1u, true,  5u, true,  w_b);
        executar_passo(w_a, 0u, true,  6u, true,  w_a);
        executar_passo(w_b, 1u, true,  7u, true,  w_b);
        executar_passo(w_a, 0u, true,  8u, true,  w_a);
        executar_passo(w_b, 1u, true,  9u, true,  w_b);
        executar_passo(w_a, 0u, true,  0u, false, w_a);
        executar_passo(w_b, 1u, false, 0u, false, w_b);
    } else {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(w_a, 0u, true, kt + 2u, (kt + 2u < n_ktiles), w_a);
            executar_passo(w_b, 1u, (kt + 2u < n_ktiles), kt + 3u, (kt + 3u < n_ktiles), w_b);
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(w_a, 0u, false, 0u, false, w_a);
        }
    }

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[w_k][l_loc][col_out] = acc0[reg];
        lds.red[w_k][16u + l_loc][col_out] = acc1[reg];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < L * 64u; idx += 1024u) {
        const uint32_t l = idx >> 6;
        const uint32_t n_loc = idx & 63u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float tot =
                (lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) +
                (lds.red[2][l][n_loc] + lds.red[3][l][n_loc]);
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// 7b-3. GEMM skinny duplo largo `K % 256 == 0, 17 <= L <= 32`: `N_COLS = 32, K_TILE = 256, Block = 512` (`2×Split-N × 4×Split-K`),
//       `carregar_u4_nt` em `W`, depth-2 ping-pong `w_a[2]`/`w_b[2]` intercalado entre `mk=0..1` e `mk=2..3`, branchless e `K=2560` desenrolado.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(512, 2) void kernel_fn_gemm_skinny_duplo_mfma_k256_n32_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 256u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 32u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_n = wave_s >> 2;
    const uint32_t w_k = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[L_MAX][64];
            uint64_t w[32][64];
        } tiles;
        float red[4][L_MAX][32];
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 5;
    const uint32_t col_u4 = tid & 31u;
    const uint32_t c0 = col_u4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t s0 = c0 ^ row_sub;
    const uint32_t s1 = c1 ^ row_sub;
    const uint32_t wave_u64_base = w_k * 16u;
    const uint32_t w_row = (w_n << 4) + off16;
    const uint32_t n_ktiles = K >> 8;

    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l = (mt << 4) + row_sub;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l < L ? l : 0u) * K);
    }
    const uint32_t n_glob0 = n_base + row_sub;
    const uint32_t n_glob1 = n_base + 16u + row_sub;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K);
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K);

    auto carregar_a = [&](uint32_t k_off, uint4 (&dst)[M_BLKS]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            dst[mt] = a_ptr[mt][u4_off];
        }
    };

    auto carregar_w_nt = [&](uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    uint4 reg_a[M_BLKS];
    uint4 w_a[2];
    uint4 w_b[2];

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            lds.tiles.a[l][s0] = uint64_t(reg_a[mt].x) | (uint64_t(reg_a[mt].y) << 32);
            lds.tiles.a[l][s1] = uint64_t(reg_a[mt].z) | (uint64_t(reg_a[mt].w) << 32);
        }
        lds.tiles.w[row_sub][s0] = uint64_t(w_cur[0].x) | (uint64_t(w_cur[0].y) << 32);
        lds.tiles.w[row_sub][s1] = uint64_t(w_cur[0].z) | (uint64_t(w_cur[0].w) << 32);
        lds.tiles.w[row_sub + 16u][s0] = uint64_t(w_cur[1].x) | (uint64_t(w_cur[1].y) << 32);
        lds.tiles.w[row_sub + 16u][s1] = uint64_t(w_cur[1].z) | (uint64_t(w_cur[1].w) << 32);
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next, reg_a);
        }
        // Impede o scheduler LLVM de antecipar `carregar_w_nt` (HBM3) antes de `carregar_a` (L2),
        // preservando `s_waitcnt vmcnt(2)` real em vez de drenar `vmcnt(0)` no passo seguinte!
        asm volatile("" ::: "memory");

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_swiz = (wave_u64_base + (mk << 2) + grupo) ^ off16;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[w_row][col_swiz]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[(mt << 4) + off16][col_swiz]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        if (tem_w_pref) {
            carregar_w_nt(k_w_pref, w_pref);
        }
        #pragma unroll
        for (uint32_t mk = 2u; mk < 4u; ++mk) {
            const uint32_t col_swiz = (wave_u64_base + (mk << 2) + grupo) ^ off16;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[w_row][col_swiz]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[(mt << 4) + off16][col_swiz]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

    if (n_ktiles == 10u) {
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        carregar_w_nt(1u * K_TILE, w_b);
        executar_passo(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
        executar_passo(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
        executar_passo(w_a, 3u * K_TILE, true,  w_a, 4u * K_TILE, true);
        executar_passo(w_b, 4u * K_TILE, true,  w_b, 5u * K_TILE, true);
        executar_passo(w_a, 5u * K_TILE, true,  w_a, 6u * K_TILE, true);
        executar_passo(w_b, 6u * K_TILE, true,  w_b, 7u * K_TILE, true);
        executar_passo(w_a, 7u * K_TILE, true,  w_a, 8u * K_TILE, true);
        executar_passo(w_b, 8u * K_TILE, true,  w_b, 9u * K_TILE, true);
        executar_passo(w_a, 9u * K_TILE, true,  w_a, 0u,          false);
        executar_passo(w_b, 0u,          false, w_b, 0u,          false);
    } else {
        carregar_a(0u, reg_a);
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(K_TILE, w_b);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(w_a, (kt + 1u) * K_TILE, true,
                           w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_passo(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                           w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(w_a, 0u, false, w_a, 0u, false);
        }
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            lds.red[w_k][l][(w_n << 4) + off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < L * 32u; idx += 512u) {
        const uint32_t l = idx >> 5;
        const uint32_t n_loc = idx & 31u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float tot =
                (lds.red[0][l][n_loc] + lds.red[1][l][n_loc]) +
                (lds.red[2][l][n_loc] + lds.red[3][l][n_loc]);
            C[uint64_t(l) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

template <uint32_t M_BLKS>
__global__ __launch_bounds__(256, 4) void kernel_fn_gemm_skinny_duplo_mfma_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t U64_STRIDE = 33u;

    const uint32_t bid = blockIdx.x;
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 16u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[L_MAX][U64_STRIDE];
            uint64_t w[16][U64_STRIDE];
        } tiles;
        float red[4][16][16];
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 4;
    const uint32_t col_u4 = tid & 15u;
    const uint32_t wave_u64_base = wave * 8u;
    const uint32_t n_ktiles = (K + K_TILE - 1u) / K_TILE;

    uint4 reg_a[M_BLKS];
    uint4 reg_w;
    {
        const uint32_t k_elem = col_u4 << 3;
        const bool k_ok = (k_elem < K);
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            reg_a[mt] = (l < L && k_ok)
                ? *reinterpret_cast<const uint4*>(A + uint64_t(l) * K + k_elem)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t n_glob = n_base + row_sub;
        reg_w = (n_glob < N && k_ok)
            ? *reinterpret_cast<const uint4*>(W + uint64_t(n_glob) * K + k_elem)
            : make_uint4(0u, 0u, 0u, 0u);
    }

    #pragma unroll 1
    for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            lds.tiles.a[l][col_u4 * 2u + 0u] = uint64_t(reg_a[mt].x) | (uint64_t(reg_a[mt].y) << 32);
            lds.tiles.a[l][col_u4 * 2u + 1u] = uint64_t(reg_a[mt].z) | (uint64_t(reg_a[mt].w) << 32);
        }
        lds.tiles.w[row_sub][col_u4 * 2u + 0u] = uint64_t(reg_w.x) | (uint64_t(reg_w.y) << 32);
        lds.tiles.w[row_sub][col_u4 * 2u + 1u] = uint64_t(reg_w.z) | (uint64_t(reg_w.w) << 32);
        __syncthreads();

        if (kt + 1u < n_ktiles) {
            const uint32_t k_elem_next = (kt + 1u) * K_TILE + (col_u4 << 3);
            const bool k_ok_next = (k_elem_next < K);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const uint32_t l = (mt << 4) + row_sub;
                reg_a[mt] = (l < L && k_ok_next)
                    ? *reinterpret_cast<const uint4*>(A + uint64_t(l) * K + k_elem_next)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            const uint32_t n_glob = n_base + row_sub;
            reg_w = (n_glob < N && k_ok_next)
                ? *reinterpret_cast<const uint4*>(W + uint64_t(n_glob) * K + k_elem_next)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[off16][col_u64]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[(mt << 4) + off16][col_u64]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l_base = mt << 4;
        if (mt > 0u) __syncthreads();
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (grupo << 2) + reg;
            if (l_base + l_loc < L) {
                lds.red[wave][l_loc][off16] = acc[mt][reg];
            }
        }
        __syncthreads();

        const uint32_t l_rem = (L > l_base) ? ((L - l_base < 16u) ? (L - l_base) : 16u) : 0u;
        for (uint32_t idx = tid; idx < l_rem * 16u; idx += 256u) {
            const uint32_t l_loc = idx >> 4;
            const uint32_t n_loc = idx & 15u;
            const uint32_t n_glob = n_base + n_loc;
            if (n_glob < N) {
                const float tot =
                    lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc] +
                    lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc];
                C[uint64_t(l_base + l_loc) * N + n_glob] = f32_para_bf16_rne(tot);
            }
        }
    }
}

// =================================================================================================
// 8. LM_HEAD + ARGMAX GREEDY FUNDIDO (`[V=248320, K=2560]`, 0 ESCRITA DE LOGITS NA HBM3!)
// =================================================================================================

// 8a. Fase 1 `L = 1`: `Grid = n_blks <= 304` (0 cauda!), `Block = 1024` (16 waves/CTA = 4 waves/SIMD!),
//     `x_reg[5]` residente em registradores (0 LDS de entrada!), software pipelining cross-row com loads `uint4` NT
//     streaming (`w_cur[5]`/`w_nxt[5]`, 128 B LDS total, 0 spill).
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_argmax_l1_fase1_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    float* __restrict__ max_vals,
    int32_t* __restrict__ max_ids,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t lane = tid & 63u;

    __shared__ float lds_mv[16];
    __shared__ int32_t lds_mi[16];

    const uint4* x_u4 = reinterpret_cast<const uint4*>(mixed);
    uint4 x_reg[5];
    #pragma unroll
    for (uint32_t it = 0u; it < 5u; ++it) {
        x_reg[it] = x_u4[it * 64u + lane];
    }

    const uint64_t total_waves = uint64_t(n_blks) * 16u;
    const uint64_t g_wave = uint64_t(bid) * 16u + wave;
    const uint32_t v_ini = uint32_t((uint64_t(V) * g_wave) / total_waves);
    const uint32_t v_fim = uint32_t((uint64_t(V) * (g_wave + 1u)) / total_waves);

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;

    if (v_ini < v_fim) {
        uint4 w_cur[5];
        uint4 w_nxt[5];
        const uint4* w0 = reinterpret_cast<const uint4*>(w_lm + uint64_t(v_ini) * kOculto);
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            w_cur[it] = carregar_u4_nt(w0 + it * 64u + lane);
        }

        #pragma unroll 1
        for (uint32_t v = v_ini; v < v_fim; ++v) {
            if (v + 1u < v_fim) {
                const uint4* wn = reinterpret_cast<const uint4*>(w_lm + uint64_t(v + 1u) * kOculto);
                #pragma unroll
                for (uint32_t it = 0u; it < 5u; ++it) {
                    w_nxt[it] = carregar_u4_nt(wn + it * 64u + lane);
                }
            }
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 5u; ++it) {
                acc = dot_u4_bf16_acc(x_reg[it], w_cur[it], acc);
            }
            acc = reduzir_soma_wave64(acc);
            if (lane == 0u) {
                const float val = bf16_para_f32(f32_para_bf16_rne(acc));
                if (eh_melhor_topk_f32(val, int32_t(v), best_v, best_i)) {
                    best_v = val;
                    best_i = int32_t(v);
                }
            }
            if (v + 1u < v_fim) {
                #pragma unroll
                for (uint32_t it = 0u; it < 5u; ++it) {
                    w_cur[it] = w_nxt[it];
                }
            }
        }
    }

    if (lane == 0u) {
        lds_mv[wave] = best_v;
        lds_mi[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float mv = lds_mv[0];
        int32_t mi = lds_mi[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            if (eh_melhor_topk_f32(lds_mv[w], lds_mi[w], mv, mi)) {
                mv = lds_mv[w];
                mi = lds_mi[w];
            }
        }
        max_vals[bid] = mv;
        max_ids[bid] = mi;
    }
}

// 8b. Fase 1 `2 <= L <= 32`: MFMA 16×16×16 BF16 (`Grid = n_blks <= 304`, `Block = 1024` = 16 waves/CTA = 4 waves/SIMD!).
//     `GRP_NT = 4` (`n_grps = 1` em `V = 248320` para `<1u>` e `<2u>`!), `lds_x` double-buffered (21 barreiras vs 160!),
//     `K_TILE_W = 64` (128 B/linha `uint4` NT streaming + software pipelining), `<= 51,7 KiB` LDS, 0 spill!
template <uint32_t M_TILES>
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_argmax_mfma_fase1_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    float* __restrict__ max_vals,
    int32_t* __restrict__ max_ids,
    uint32_t L,
    uint32_t V,
    uint32_t n_blks
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t X_U64_STRIDE = 33u;  // 128 / 4 = 32 + 1 pad
    constexpr uint32_t W_U64_STRIDE = 17u;  // 64 / 4 = 16 + 1 pad
    constexpr uint32_t GRP_NT = 4u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_x[2][L_MAX][X_U64_STRIDE];
    __shared__ union {
        uint64_t w[16][16][W_U64_STRIDE];
        struct {
            float v[16][L_MAX];
            int32_t i[16][L_MAX];
        } red;
    } lds;

    float best_v[M_TILES][4];
    int32_t best_i[M_TILES][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            best_v[mt][reg] = -INFINITY;
            best_i[mt][reg] = 0x7fffffff;
        }
    }

    const uint32_t n_tiles_tot = (V + 15u) >> 4;
    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles_tot) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles_tot) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + 15u) >> 4;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;

    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;  // 0..7 (8 linhas × 2 = 16 linhas)
    const uint32_t w_c_u4 = lane & 7u;   // 0..7 (8 uint4 = 64 BF16 = 128 B/linha coalescidos!)

    auto carregar_tile_w64 = [&](uint32_t tile_id, uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t v_tile_base = tile_id * 16u;
        #pragma unroll
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            const uint32_t v_row = v_tile_base + ri * 8u + w_r_sub;
            dst[ri] = (tile_id < w_tile_fim && v_row < V)
                ? carregar_u4_nt(reinterpret_cast<const uint4*>(w_lm + uint64_t(v_row) * kOculto + k_off) + w_c_u4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto carregar_lds_x = [&](uint32_t buf_idx, uint32_t k_base) {
        if (tid < L_MAX * 16u) {
            const uint32_t l = tid >> 4;
            const uint32_t x_col_u4 = tid & 15u;
            if (l < L) {
                const uint4 rx = reinterpret_cast<const uint4*>(
                    mixed + uint64_t(l) * kOculto + k_base
                )[x_col_u4];
                lds_x[buf_idx][l][x_col_u4 * 2u + 0u] = uint64_t(rx.x) | (uint64_t(rx.y) << 32);
                lds_x[buf_idx][l][x_col_u4 * 2u + 1u] = uint64_t(rx.z) | (uint64_t(rx.w) << 32);
            } else {
                lds_x[buf_idx][l][x_col_u4 * 2u + 0u] = 0ULL;
                lds_x[buf_idx][l][x_col_u4 * 2u + 1u] = 0ULL;
            }
        }
    };

    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT][M_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                acc[nt][mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;

        uint4 reg_w[2];
        carregar_lds_x(0u, 0u);
        carregar_tile_w64(tile_grp_base, 0u, reg_w);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < 20u; ++kt) {  // 20 × 128 = 2560
            const uint32_t cur_x = kt & 1u;
            const uint32_t nxt_x = cur_x ^ 1u;
            const uint32_t k_base = kt * 128u;
            if (kt + 1u < 20u) {
                carregar_lds_x(nxt_x, k_base + 128u);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                #pragma unroll
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    #pragma unroll
                    for (uint32_t ri = 0u; ri < 2u; ++ri) {
                        const uint32_t r_loc = ri * 8u + w_r_sub;
                        lds.w[wave][r_loc][w_c_u4 * 2u + 0u] = uint64_t(reg_w[ri].x) | (uint64_t(reg_w[ri].y) << 32);
                        lds.w[wave][r_loc][w_c_u4 * 2u + 1u] = uint64_t(reg_w[ri].z) | (uint64_t(reg_w[ri].w) << 32);
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();

                    if (kh == 0u) {
                        carregar_tile_w64(tile_grp_base + nt, k_base + 64u, reg_w);
                    } else if (nt + 1u < GRP_NT) {
                        carregar_tile_w64(tile_grp_base + nt + 1u, k_base, reg_w);
                    } else if (kt + 1u < 20u) {
                        carregar_tile_w64(tile_grp_base, k_base + 128u, reg_w);
                    }

                    #pragma unroll
                    for (uint32_t mk = 0u; mk < 4u; ++mk) {
                        const uint32_t w_col = (mk << 2) + grupo;
                        const uint32_t x_col = (kh << 4) + w_col;
                        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w[wave][off16][w_col]);
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[cur_x][(mt << 4) + off16][x_col]);
                            acc[nt][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[nt][mt], 0, 0, 0);
                        }
                    }
                    if (!(nt + 1u == GRP_NT && kh == 1u)) {
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        __builtin_amdgcn_wave_barrier();
                    }
                }
            }
            if (kt + 1u < 20u) __syncthreads();
        }

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t tile_id = tile_grp_base + nt;
            const uint32_t v_id = tile_id * 16u + off16;
            if (tile_id < w_tile_fim && v_id < V) {
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                        if (l < L) {
                            const float val = bf16_para_f32(f32_para_bf16_rne(acc[nt][mt][reg]));
                            if (eh_melhor_topk_f32(val, int32_t(v_id), best_v[mt][reg], best_i[mt][reg])) {
                                best_v[mt][reg] = val;
                                best_i[mt][reg] = int32_t(v_id);
                            }
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            if (l < L) {
                float bv = best_v[mt][reg];
                int32_t bi = best_i[mt][reg];
                reduzir_argmax_subwave16(bv, bi);
                if (off16 == 0u) {
                    lds.red.v[wave][l] = bv;
                    lds.red.i[wave][l] = bi;
                }
            }
        }
    }
    __syncthreads();

    if (tid < L) {
        float mv = lds.red.v[0][tid];
        int32_t mi = lds.red.i[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            if (eh_melhor_topk_f32(lds.red.v[w][tid], lds.red.i[w][tid], mv, mi)) {
                mv = lds.red.v[w][tid];
                mi = lds.red.i[w][tid];
            }
        }
        max_vals[uint64_t(tid) * n_blks + bid] = mv;
        max_ids[uint64_t(tid) * n_blks + bid] = mi;
    }
}

// 8c. Fase 2: reduz `n_blks` parciais por token e grava `alvos_out[l]` (`int32`).
__global__ __launch_bounds__(256, 4) void kernel_fn_lm_head_argmax_fase2(
    const float* __restrict__ max_vals,
    const int32_t* __restrict__ max_ids,
    int32_t* __restrict__ alvos_out,
    uint32_t L,
    uint32_t n_blks
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    const float* row_v = max_vals + uint64_t(tok) * n_blks;
    const int32_t* row_i = max_ids + uint64_t(tok) * n_blks;

    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    for (uint32_t b = tid; b < n_blks; b += 256u) {
        const float vv = row_v[b];
        const int32_t vi = row_i[b];
        if (eh_melhor_topk_f32(vv, vi, bv, bi)) {
            bv = vv;
            bi = vi;
        }
    }

    reduzir_argmax_wave64(bv, bi);

    __shared__ float lds_v[4];
    __shared__ int32_t lds_i[4];
    if (lane == 0u) {
        lds_v[wave] = bv;
        lds_i[wave] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        float mv = lds_v[0];
        int32_t mi = lds_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (eh_melhor_topk_f32(lds_v[w], lds_i[w], mv, mi)) {
                mv = lds_v[w];
                mi = lds_i[w];
            }
        }
        alvos_out[tok] = mi;
    }
}

// 8d. CABECA-PODA (`poda2` INT8 com poda matematicamente exata `δ = 0` frente à aritmética da Fase 3, `K = 2560`, `V = 248320`):
//     Opera diretamente sobre os tensores residentes gerados no boot por `runtime/cabeca_poda_mi300.py`:
//       - `w_q8` (`lm_head.poda.q8`, `uint8 [V * 2560]` empacotado `[tile, janela, h, g, off16, cad, e]`, 1 KB/wave NT);
//       - `w_escala` (`lm_head.poda.escala`, `float [V]`);
//       - `w_cota` (`lm_head.poda.cota`, `float [V]`, cota rigorosa `float64` arredondada para cima em FP32).
//     Desigualdade provada (`δ = 0` exata em relação à aritmética de referência da própria Fase 3 = kernel `L = 1`):
//       Para todo `h` finito (`||h||_2 <= 2^60`) e linha `v` de `w_lm` (`K = 2560`, `d = 2562` adições):
//         `N_l = sqrt(sum h^2 + 2^-100) * (1 + 2^-10) >= ||h||_2` (não-finito ou `> 2^60` -> `N_l = +inf`, mantém tudo);
//         `Â_v = s_v * Ã_v`, onde `Ã_v = MFMA_fp32(h, bf16(q_v))` (`int8` é bit-exato em BF16);
//         `B_v = (cota_v * N_l + 2^-20 * |Â_v| + 2^-100) * (1 + 2^-16) >= |L_v - Â_v|`;
//         logo `Â_v - B_v <= L_v <= Â_v + B_v` e `max_v rne(L_v) >= rne(Lmax_l)` (`Lmax_l = max_v (Â_v - B_v)`).
//       Um tile de 16 colunas só é podado se `rne(max_{v in tile} (Â_v + B_v)) < rne(Lmax_l)` estritamente
//       (empates BF16 e qualquer NaN/Inf permanecem na lista); os poucos tiles sobreviventes são refeitos em BF16
//       sobre `w_lm` na Fase 3 (`fmaf` por lane + redução por wave64, idêntica ao kernel `L = 1`), garantindo `δ = 0`
//       em relação à aritmética de referência da própria Fase 3 (`= kernel L = 1`) com ZERO `atomicAdd`.
//       Nota numérica (A1): `mk_fn_lm_head_argmax_bf16` com `L >= 2` acumula via MFMA 16×16×16 em ordem FP32
//       distinta, podendo divergir da Fase 3 em empates de 1 ULP BF16.
constexpr uint32_t kPoda2BytesTile = 16u * kOculto;        // 40.960 B por tile de 16 linhas
constexpr uint32_t kPoda2Janelas = kOculto / 128u;         // 20 janelas de K=128
constexpr float kPoda2EscalaNorma = 1.0009765625f;         // 1 + 2^-10
constexpr float kPoda2LimiteNorma = 1.152921504606847e18f; // 2^60
constexpr float kPoda2EpsAbs = 9.5367431640625e-7f;        // 2^-20
constexpr float kPoda2Piso = 7.888609052210118e-31f;       // 2^-100
constexpr float kPoda2Folga = 1.0000152587890625f;         // 1 + 2^-16

// 8d-1. Fase 1 `poda2` v2 para `L = 1` (draft MTP3 `B=1`): `Grid = n_blks <= 304`, `Block = 1024` (16 waves/CTA),
//       `lds_x[320]` (`5,1 KiB`), 0 barreiras no laço de tiles, loads NT 1 KB/wave de `w_q8` empacotado com ping-pong
//       `q_a`/`q_b` desenrolado em pares (0 `v_mov`, 0 branch interno) e prefetch cross-tile (oculta latência HBM3 do
//       próximo tile sob `jan=19` + epílogo `w_escala/w_cota`), MFMA 16×16×16 BF16, reduções DPP (`0 ds_bpermute`).
// @llmdoc Salto v12 PODA-2 Fase 1 `L=1`: ping-pong `q_a`/`q_b` sem cópia de VGPR + prefetch cross-tile HBM3.
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_poda2_l1_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;     // 0..15
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ uint4 lds_x[320];        // 2560 BF16 = 5.120 B
    __shared__ float lds_sq[5];
    __shared__ float lds_lmax[16];

    if (tid < 320u) {
        const uint4 px = reinterpret_cast<const uint4*>(mixed)[tid];
        lds_x[tid] = px;
        const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_sq[wave] = sq;
    }
    __syncthreads();

    const float soma_sq = ((lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3])) + lds_sq[4];
    float n_norm = sqrtf(soma_sq + kPoda2Piso) * kPoda2EscalaNorma;
    if (!isfinite(n_norm) || n_norm > kPoda2LimiteNorma) n_norm = INFINITY;

    const uint64_t total_waves = uint64_t(n_blks) * 16u;
    const uint64_t g_wave = uint64_t(bid) * 16u + wave;
    const uint32_t t_ini = uint32_t((uint64_t(n_tiles) * g_wave) / total_waves);
    const uint32_t t_fim = uint32_t((uint64_t(n_tiles) * (g_wave + 1u)) / total_waves);

    float best_lmax = -INFINITY;

    auto carregar_jan = [&](const uint8_t* qt_ptr, uint32_t jan, uint4 (&dst)[2]) {
        const uint32_t off_b = jan * 2048u;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(qt_ptr + off_b) + lane);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(qt_ptr + off_b + 1024u) + lane);
    };

    auto executar_jan = [&](const uint4 (&q_par)[2], uint32_t jan, F32x4& acc) {
        const uint32_t x_jan = jan * 16u + grupo;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint4 x0 = lds_x[x_jan + h * 4u];
            const uint4 x1 = lds_x[x_jan + 8u + h * 4u];
            const uint4 p = q_par[h];
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.x, x0.y)), i8x4_para_bf16x4_mfma(p.x), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.z, x0.w)), i8x4_para_bf16x4_mfma(p.y), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.x, x1.y)), i8x4_para_bf16x4_mfma(p.z), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.z, x1.w)), i8x4_para_bf16x4_mfma(p.w), acc, 0, 0, 0
            );
        }
    };

    if (t_ini < t_fim) {
        uint4 q_a[2];
        uint4 q_b[2];
        carregar_jan(w_q8 + uint64_t(t_ini) * kPoda2BytesTile, 0u, q_a);

        #pragma unroll 1
        for (uint32_t t_id = t_ini; t_id < t_fim; ++t_id) {
            const uint8_t* qt = w_q8 + uint64_t(t_id) * kPoda2BytesTile;
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t jan = 0u; jan < kPoda2Janelas - 2u; jan += 2u) {
                carregar_jan(qt, jan + 1u, q_b);
                executar_jan(q_a, jan, acc);
                carregar_jan(qt, jan + 2u, q_a);
                executar_jan(q_b, jan + 1u, acc);
            }

            carregar_jan(qt, kPoda2Janelas - 1u, q_b);
            executar_jan(q_a, kPoda2Janelas - 2u, acc);
            if (t_id + 1u < t_fim) {
                carregar_jan(w_q8 + uint64_t(t_id + 1u) * kPoda2BytesTile, 0u, q_a);
            }
            executar_jan(q_b, kPoda2Janelas - 1u, acc);

            if (grupo == 0u) {
                const uint32_t v_id = (t_id << 4) | off16;
                float sup_v = -INFINITY;
                if (v_id < V) {
                    const float a_est = acc[0] * w_escala[v_id];
                    const float b_err = fmaf(w_cota[v_id], n_norm, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                    const float inf_v = a_est - b_err;
                    const float s_raw = a_est + b_err;
                    if (!isnan(inf_v)) best_lmax = fmaxf(best_lmax, inf_v);
                    sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(n_norm)) ? NAN : s_raw;
                }
                const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                if (off16 == 0u) {
                    tile_sup[t_id] = sup_t;
                }
            }
        }
    }

    if (grupo == 0u) {
        best_lmax = reduzir_max_subwave16_fmax(best_lmax);
        if (off16 == 0u) lds_lmax[wave] = best_lmax;
    }
    __syncthreads();

    if (blk_lmax != nullptr && tid == 0u) {
        float lm = lds_lmax[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            lm = fmaxf(lm, lds_lmax[w]);
        }
        blk_lmax[bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < 16u) {
        wave_lmax_out[uint64_t(bid) * 16u + tid] = lds_lmax[tid];
    }
}

// 8d-2. Fase 1 `poda2` v2 para `2 <= L <= 8` (`B=1/2` target e `B=2/4/8` draft): `Grid = n_blks <= 304`, `Block = 1024`,
//       todo `x [L, 2560]` residente em `lds_x[8][321]` (`40,1 KiB`, 0 conflito de banco) carregado em paralelo pelas
//       16 waves (2 waves/token), 1 única barreira no início, ZERO `__syncthreads()` no laço de tiles, loads NT
//       1 KB/wave com ping-pong `q_a`/`q_b` (0 `v_mov`, 0 branch interno) e prefetch cross-tile, reduções DPP, 0 spill!
// @llmdoc Salto v17 (Wave 10) sobre v16-BoB PODA-2 Fase 1 `2<=L<=8` (`-4,6%` medido em `task-20150`, adicional
//         `151,3 -> 150,7 us` em `task-20292`): mantém `w_q8` pré-empacotado 1 KB/wave NT direto em registradores
//         (dispensa `lds_w`), `wave_s` SGPR e hoist de `w_escala`/`w_cota` com `asm volatile("" ::: "memory")`, e
//         aplica 1 único `sqrtf` paralelo nas lanes `0..L-1` + broadcast via `ler_lane_f32` (`v_sqrt_f32`: `4 -> 1`).
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_poda2_l8_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ uint4 lds_x[8][321];     // 8 × 321 × 16 B = 41.088 B (0 conflito LDS)
    __shared__ float lds_sq[8][2];      // 2 waves por token
    __shared__ float lds_lmax[16][8];

    // Carrega `x [0..L-1, 0..2559]` em `lds_x` e acumula `sq` nas 16 waves em paralelo (2 waves = 128 threads/token!).
    {
        const uint32_t tok_l = wave_s >> 1;    // 0..7 (SGPR!)
        const uint32_t sub_w = wave_s & 1u;    // 0..1 (SGPR!)
        const uint32_t idx_base = sub_w * 64u + lane;
        if (tok_l < L) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(tok_l) * kOculto);
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t idx = it * 128u + idx_base;
                if (idx < 320u) {
                    const uint4 px = x_u4[idx];
                    lds_x[tok_l][idx] = px;
                    const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v0 = bf16_para_f32(uint16_t(ax[j]));
                        const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                        sq = fmaf(v0, v0, sq);
                        sq = fmaf(v1, v1, sq);
                    }
                }
            }
            sq = reduzir_soma_wave64(sq);
            if (lane == 0u) lds_sq[tok_l][sub_w] = sq;
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t idx = it * 128u + idx_base;
                if (idx < 320u) {
                    lds_x[tok_l][idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (lane == 0u) lds_sq[tok_l][sub_w] = 0.0f;
        }
    }
    __syncthreads();

    // Salto v17 (Wave 10): 1 único `sqrtf` paralelo nas lanes `0..L-1` + `ler_lane_f32` (elimina 3 `sqrtf` seriais!).
    float n_norm_lane = 0.0f;
    if (lane < L) {
        const float soma_sq = lds_sq[lane][0] + lds_sq[lane][1];
        float nv = sqrtf(soma_sq + kPoda2Piso) * kPoda2EscalaNorma;
        if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
        n_norm_lane = nv;
    }
    float n_norm[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const float n0 = ler_lane_f32(n_norm_lane, int(reg));
        const float n1 = ler_lane_f32(n_norm_lane, int(4u + reg));
        n_norm[reg] = (grupo == 0u) ? n0 : ((grupo == 1u) ? n1 : 0.0f);
    }

    const uint64_t total_waves = uint64_t(n_blks) * 16u;
    const uint64_t g_wave = uint64_t(bid) * 16u + wave_s;
    const uint32_t t_ini = uint32_t((uint64_t(n_tiles) * g_wave) / total_waves);
    const uint32_t t_fim = uint32_t((uint64_t(n_tiles) * (g_wave + 1u)) / total_waves);

    float best_lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const uint32_t a_row = off16 & 7u;

    auto carregar_jan = [&](const uint8_t* qt_ptr, uint32_t jan, uint4 (&dst)[2]) {
        const uint32_t off_b = jan * 2048u;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(qt_ptr + off_b) + lane);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(qt_ptr + off_b + 1024u) + lane);
    };

    auto executar_jan = [&](const uint4 (&q_par)[2], uint32_t jan, F32x4& acc) {
        const uint32_t x_jan = jan * 16u + grupo;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint4 x0 = lds_x[a_row][x_jan + h * 4u];
            const uint4 x1 = lds_x[a_row][x_jan + 8u + h * 4u];
            const uint4 p = q_par[h];
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.x, x0.y)), i8x4_para_bf16x4_mfma(p.x), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.z, x0.w)), i8x4_para_bf16x4_mfma(p.y), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.x, x1.y)), i8x4_para_bf16x4_mfma(p.z), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.z, x1.w)), i8x4_para_bf16x4_mfma(p.w), acc, 0, 0, 0
            );
        }
    };

    if (t_ini < t_fim) {
        uint4 q_a[2];
        uint4 q_b[2];
        carregar_jan(w_q8 + uint64_t(t_ini) * kPoda2BytesTile, 0u, q_a);

        #pragma unroll 1
        for (uint32_t t_id = t_ini; t_id < t_fim; ++t_id) {
            const uint8_t* qt = w_q8 + uint64_t(t_id) * kPoda2BytesTile;
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t jan = 0u; jan < kPoda2Janelas - 2u; jan += 2u) {
                carregar_jan(qt, jan + 1u, q_b);
                executar_jan(q_a, jan, acc);
                carregar_jan(qt, jan + 2u, q_a);
                executar_jan(q_b, jan + 1u, acc);
            }

            // Pré-carrega `w_escala`/`w_cota` (L2) ANTES do prefetch NT cross-tile `q_a(t_id+1)`:
            // evita 4 `s_waitcnt vmcnt(0)` no epílogo que drenavam o prefetch do próximo tile!
            const uint32_t v_id = (t_id << 4) | off16;
            const float esc_v = (grupo < 2u && v_id < V) ? w_escala[v_id] : 0.0f;
            const float cota_v = (grupo < 2u && v_id < V) ? w_cota[v_id] : 0.0f;
            asm volatile("" ::: "memory");

            carregar_jan(qt, kPoda2Janelas - 1u, q_b);
            executar_jan(q_a, kPoda2Janelas - 2u, acc);
            if (t_id + 1u < t_fim) {
                carregar_jan(w_q8 + uint64_t(t_id + 1u) * kPoda2BytesTile, 0u, q_a);
            }
            executar_jan(q_b, kPoda2Janelas - 1u, acc);

            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (grupo << 2) + reg;
                    if (l < L) {
                        const float n_l = n_norm[reg];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[reg] * esc_v;
                            const float b_err = fmaf(cota_v, n_l, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            if (!isnan(inf_v)) best_lmax[reg] = fmaxf(best_lmax[reg], inf_v);
                            sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(n_l)) ? NAN : s_raw;
                        }
                        const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                        if (off16 == 0u) {
                            tile_sup[uint64_t(l) * n_tiles + t_id] = sup_t;
                        }
                    }
                }
            }
        }
    }

    if (grupo < 2u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (grupo << 2) + reg;
            if (l < L) {
                const float lm = reduzir_max_subwave16_fmax(best_lmax[reg]);
                if (off16 == 0u) lds_lmax[wave_s][l] = lm;
            }
        }
    }
    __syncthreads();

    if (blk_lmax != nullptr && tid < L) {
        float lm = lds_lmax[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            lm = fmaxf(lm, lds_lmax[w][tid]);
        }
        blk_lmax[uint64_t(tid) * n_blks + bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < 128u) {
        const uint32_t l_out = tid >> 4;
        const uint32_t w_out = tid & 15u;
        if (l_out < L) {
            wave_lmax_out[(uint64_t(l_out) * n_blks + bid) * 16u + w_out] = lds_lmax[w_out][l_out];
        }
    }
}

// 8d-3. Fase 1 `poda2` v17 para `9 <= L <= 32` (`B=4/8` target, `M_TILES = 1` ou `2`): `Grid = n_blks <= 304`, `Block = 1024`,
//       `lds.x[2][L_MAX][32]` double-buffered por par de janelas `K_TILE = 256` com swizzle XOR 1-way `col ^ (row & 7u)`
//       (`17.536 B` / `35.072 B <= 64 KiB`), `w_q8` pré-empacotado carregado via `carregar_u4_nt` incondicional com
//       `safe_t` e ping-pong `q_a`/`q_b` + prefetch desacoplado `reg_x`, `wave_s` SGPR (`readfirstlane`), `1 sqrtf`
//       paralelo nas lanes `0..L-1` (`ler_lane_f32`), hoist de `w_escala`/`w_cota` com `asm volatile("" ::: "memory")`,
//       reduções DPP (`0 ds_bpermute`), `126 VGPRs <= 128`, `0` spill.
// @llmdoc Salto v17 (Wave 10) PODA-2 Fase 1 `9<=L<=32` (medido em silício `task-20292`: `<2u>` `211,7 -> 210,3 us`,
//         `B=4 840,6 tok/s`, `B=8 1.170,4 tok/s`): no Flash-Next `w_q8` já é pré-empacotado no layout MFMA (dispensa
//         `lds_w`); aplica `wave_s` SGPR, `carregar_q8_nt` com `safe_t` + ping-pong `q_a`/`q_b` + prefetch `reg_x`,
//         `lds.x[2][L_MAX][32]` com `ds_write_b128` + swizzle XOR `col ^ (row & 7u)`, `1 sqrtf` paralelo via
//         `ler_lane_f32` e hoist de `w_escala`/`w_cota` (`126 VGPRs <= 128`, 0 spill).
template <uint32_t M_TILES>
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_poda2_mfma_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t GRP_NT = (M_TILES == 1u) ? 4u : 2u;
    constexpr uint32_t kPoda2ParesJan = kPoda2Janelas / 2u;  // 10 pares de K=256 (`20 × 128 = 2560`)

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t row_swz = off16 & 7u;

    __shared__ float lds_sq[L_MAX];
    __shared__ float lds_norm[L_MAX];
    alignas(16) __shared__ uint4 lds_x[2][L_MAX][32];   // M=1: 16.384 B; M=2: 32.768 B (swizzle XOR 1-way `col ^ (row & 7u)`)
    __shared__ float lds_lmax[16][L_MAX];               // M=1:  1.024 B; M=2:  2.048 B -> total M=1: 17.536 B; M=2: 35.072 B <= 64 KiB!

    // 1. Soma dos quadrados de `x` em paralelo nas 16 waves (ordem FP32 idêntica à v16-BoB!).
    for (uint32_t l = wave_s; l < L; l += 16u) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(l) * kOculto);
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            const uint4 px = x_u4[it * 64u + lane];
            const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq = fmaf(v0, v0, sq);
                sq = fmaf(v1, v1, sq);
            }
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) {
            lds_sq[l] = sq;
        }
    }

    float best_lmax[M_TILES][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            best_lmax[mt][reg] = -INFINITY;
        }
    }

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + 15u) >> 4;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    // `M_TILES=2`: `32 * 32 = 1024` -> 100% das 1024 threads ativas sem branch `tid < ...`!
    const uint32_t x_l = tid >> 5;
    const uint32_t x_col_u4 = tid & 31u;
    const uint32_t x_col_swz = x_col_u4 ^ (x_l & 7u);

    auto carregar_x_reg = [&](uint32_t k_base) -> uint4 {
        if constexpr (M_TILES == 2u) {
            return (x_l < L)
                ? reinterpret_cast<const uint4*>(mixed + uint64_t(x_l) * kOculto + k_base)[x_col_u4]
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            return (tid < L_MAX * 32u && x_l < L)
                ? reinterpret_cast<const uint4*>(mixed + uint64_t(x_l) * kOculto + k_base)[x_col_u4]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto gravar_x_lds = [&](uint32_t buf_idx, const uint4& rx) {
        if constexpr (M_TILES == 2u) {
            lds_x[buf_idx][x_l][x_col_swz] = rx;
        } else {
            if (tid < L_MAX * 32u) {
                lds_x[buf_idx][x_l][x_col_swz] = rx;
            }
        }
    };

    // Load NT incondicional (0 branch `if` -> 0 `s_cbranch_execz` e 0 `vmcnt(0)` no hot loop!).
    auto carregar_q8_nt = [&](uint32_t tile_id, uint32_t jan, uint32_t h) -> uint4 {
        const uint32_t safe_t = (tile_id < w_tile_fim) ? tile_id : 0u;
        return carregar_u4_nt(
            reinterpret_cast<const uint4*>(
                w_q8 + uint64_t(safe_t) * kPoda2BytesTile + (jan * 2u + h) * 1024u
            ) + lane
        );
    };

    auto executar_q8 = [&](const uint4& p, uint32_t cur_x, uint32_t x_sub_base, uint32_t h, F32x4 (&acc_nt)[M_TILES]) {
        const uint32_t c0 = (x_sub_base + h * 4u + grupo) ^ row_swz;
        const uint32_t c1 = (x_sub_base + 8u + h * 4u + grupo) ^ row_swz;
        const BF16x4 b0 = i8x4_para_bf16x4_mfma(p.x);
        const BF16x4 b1 = i8x4_para_bf16x4_mfma(p.y);
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t row_l = (mt << 4) + off16;
            const uint4 x0 = lds_x[cur_x][row_l][c0];
            acc_nt[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.x, x0.y)), b0, acc_nt[mt], 0, 0, 0
            );
            acc_nt[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.z, x0.w)), b1, acc_nt[mt], 0, 0, 0
            );
        }
        const BF16x4 b2 = i8x4_para_bf16x4_mfma(p.z);
        const BF16x4 b3 = i8x4_para_bf16x4_mfma(p.w);
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t row_l = (mt << 4) + off16;
            const uint4 x1 = lds_x[cur_x][row_l][c1];
            acc_nt[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.x, x1.y)), b2, acc_nt[mt], 0, 0, 0
            );
            acc_nt[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.z, x1.w)), b3, acc_nt[mt], 0, 0, 0
            );
        }
    };

    // Barreira #1: `lds_sq[0..L-1]` pronto -> 1 único `sqrtf` paralelo nas lanes `0..L-1` (wave 0 grava `lds_norm`!).
    // A barreira de `lds_x[0]` dentro do grupo 0 sincroniza `lds_norm` antes do primeiro epílogo (0 barreira extra!).
    __syncthreads();
    if (wave_s == 0u && lane < L) {
        float nv = sqrtf(lds_sq[lane] + kPoda2Piso) * kPoda2EscalaNorma;
        if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
        lds_norm[lane] = nv;
    }

    #pragma unroll 1
    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT][M_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                acc[nt][mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;
        const uint4 rx0 = carregar_x_reg(0u);
        asm volatile("" ::: "memory");
        uint4 q_a = carregar_q8_nt(tile_grp_base, 0u, 0u);
        uint4 q_b;
        gravar_x_lds(0u, rx0);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t par = 0u; par < kPoda2ParesJan; ++par) {
            const uint32_t cur_x = par & 1u;
            const uint32_t nxt_x = cur_x ^ 1u;
            const uint32_t jan0 = par << 1;
            const bool tem_prox_par = (par + 1u < kPoda2ParesJan);
            uint4 reg_x = make_uint4(0u, 0u, 0u, 0u);
            if (tem_prox_par) {
                reg_x = carregar_x_reg((par + 1u) * 256u);
            }
            asm volatile("" ::: "memory");

            // sub = 0 (`jan = jan0`)
            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                q_b = carregar_q8_nt(tile_grp_base + nt, jan0, 1u);
                executar_q8(q_a, cur_x, 0u, 0u, acc[nt]);
                if (nt + 1u < GRP_NT) {
                    q_a = carregar_q8_nt(tile_grp_base + nt + 1u, jan0, 0u);
                } else {
                    q_a = carregar_q8_nt(tile_grp_base, jan0 + 1u, 0u);
                }
                executar_q8(q_b, cur_x, 0u, 1u, acc[nt]);
            }

            if (tem_prox_par) {
                gravar_x_lds(nxt_x, reg_x);
            }

            // sub = 1 (`jan = jan0 + 1`)
            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                q_b = carregar_q8_nt(tile_grp_base + nt, jan0 + 1u, 1u);
                executar_q8(q_a, cur_x, 16u, 0u, acc[nt]);
                if (nt + 1u < GRP_NT) {
                    q_a = carregar_q8_nt(tile_grp_base + nt + 1u, jan0 + 1u, 0u);
                } else if (tem_prox_par) {
                    q_a = carregar_q8_nt(tile_grp_base, jan0 + 2u, 0u);
                }
                executar_q8(q_b, cur_x, 16u, 1u, acc[nt]);
            }

            if (tem_prox_par) __syncthreads();
        }

        // Hoist paralelo de `w_escala`/`w_cota` de todos os `nt` do grupo antes do epílogo (0 stall serial!).
        float esc_g[GRP_NT];
        float cota_g[GRP_NT];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t t_id = tile_grp_base + nt;
            const uint32_t v_id = (t_id << 4) | off16;
            const bool ok_v = (t_id < w_tile_fim && v_id < V);
            esc_g[nt] = ok_v ? w_escala[v_id] : 0.0f;
            cota_g[nt] = ok_v ? w_cota[v_id] : 0.0f;
        }
        asm volatile("" ::: "memory");

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t t_id = tile_grp_base + nt;
            if (t_id < w_tile_fim) {
                const uint32_t v_id = (t_id << 4) | off16;
                const float esc_v = esc_g[nt];
                const float cota_v = cota_g[nt];
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                        if (l < L) {
                            const float n_l = lds_norm[l];
                            float sup_v = -INFINITY;
                            if (v_id < V) {
                                const float a_est = acc[nt][mt][reg] * esc_v;
                                const float b_err =
                                    fmaf(cota_v, n_l, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                                const float inf_v = a_est - b_err;
                                const float s_raw = a_est + b_err;
                                if (!isnan(inf_v)) best_lmax[mt][reg] = fmaxf(best_lmax[mt][reg], inf_v);
                                sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(n_l)) ? NAN : s_raw;
                            }
                            const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                            if (off16 == 0u) {
                                tile_sup[uint64_t(l) * n_tiles + t_id] = sup_t;
                            }
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            if (l < L) {
                const float lm = reduzir_max_subwave16_fmax(best_lmax[mt][reg]);
                if (off16 == 0u) lds_lmax[wave_s][l] = lm;
            }
        }
    }
    __syncthreads();

    if (blk_lmax != nullptr && tid < L) {
        float lm = lds_lmax[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            lm = fmaxf(lm, lds_lmax[w][tid]);
        }
        blk_lmax[uint64_t(tid) * n_blks + bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < L_MAX * 16u) {
        const uint32_t l_out = tid >> 4;
        const uint32_t w_out = tid & 15u;
        if (l_out < L) {
            wave_lmax_out[(uint64_t(l_out) * n_blks + bid) * 16u + w_out] = lds_lmax[w_out][l_out];
        }
    }
}

// 8d-4. Fase 2 `poda2`: reduz `blk_lmax` -> `lmax_bf` (DPP `0 ds_bpermute`) e compacta tiles candidatos via carga
//       vetorizada `float4` (`4096` tiles/iter = apenas 4 iterações / 9 barreiras para `15.520` tiles vs 61 iters / 124
//       barreiras em v6!) + varredura inclusiva DPP em ordem crescente determinística (ZERO `atomicAdd`, `Grid = L`,
//       `Block = 1024`, `Occ = 2`, 0 spill).
__global__ __launch_bounds__(1024, 2) void kernel_fn_lm_head_poda2_fase2_filtrar(
    const float* __restrict__ tile_sup,
    const float* __restrict__ blk_lmax,
    int32_t* __restrict__ cand_tiles,
    int32_t* __restrict__ cand_cnt,
    uint32_t L,
    uint32_t n_tiles,
    uint32_t n_blks
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t lane = tid & 63u;

    const float* row_lmax = blk_lmax + uint64_t(tok) * n_blks;
    const float* row_sup = tile_sup + uint64_t(tok) * n_tiles;
    int32_t* row_cand = cand_tiles + uint64_t(tok) * n_tiles;

    float lm = -INFINITY;
    for (uint32_t b = tid; b < n_blks; b += 1024u) {
        const float v = row_lmax[b];
        if (!isnan(v)) lm = fmaxf(lm, v);
    }
    lm = reduzir_max_wave64_fmax(lm);

    __shared__ float lds_lm[16];
    __shared__ float lds_lmax_glob;
    __shared__ float lds_lmax_bf;
    __shared__ uint32_t lds_wcnt[16];
    if (lane == 0u) lds_lm[wave] = lm;
    __syncthreads();

    if (tid < 16u) {
        const float g_lm = reduzir_max_subwave16_fmax(lds_lm[tid]);
        if (tid == 0u) {
            lds_lmax_glob = g_lm;
            lds_lmax_bf = bf16_para_f32(f32_para_bf16_rne(g_lm));
        }
    }
    __syncthreads();

    const float lmax_glob = lds_lmax_glob;
    const float lmax_bf = lds_lmax_bf;
    const bool lmax_nan = isnan(lmax_glob);
    const bool alinhado_f4 = ((n_tiles & 3u) == 0u);
    uint32_t out_so_far = 0u;

    auto testar_sup = [&](float sup) -> bool {
        const float sup_bf = bf16_para_f32(f32_para_bf16_rne(sup));
        return isnan(sup) || lmax_nan || (sup_bf >= lmax_bf);
    };

    for (uint32_t t_base = 0u; t_base < n_tiles; t_base += 4096u) {
        const uint32_t t0 = t_base + (tid << 2);
        bool e0 = false;
        bool e1 = false;
        bool e2 = false;
        bool e3 = false;
        if (alinhado_f4 && (t0 + 3u < n_tiles)) {
            const float4 s4 = reinterpret_cast<const float4*>(row_sup)[t0 >> 2];
            e0 = testar_sup(s4.x);
            e1 = testar_sup(s4.y);
            e2 = testar_sup(s4.z);
            e3 = testar_sup(s4.w);
        } else if (t0 < n_tiles) {
            e0 = testar_sup(row_sup[t0]);
            if (t0 + 1u < n_tiles) e1 = testar_sup(row_sup[t0 + 1u]);
            if (t0 + 2u < n_tiles) e2 = testar_sup(row_sup[t0 + 2u]);
            if (t0 + 3u < n_tiles) e3 = testar_sup(row_sup[t0 + 3u]);
        }
        const uint32_t cnt_th = uint32_t(e0) + uint32_t(e1) + uint32_t(e2) + uint32_t(e3);
        const uint32_t w_inc = varredura_inclusiva_wave64_u32(cnt_th, lane);
        const uint32_t w_exc = w_inc - cnt_th;
        if (lane == 63u) lds_wcnt[wave] = w_inc;
        __syncthreads();

        uint32_t off_w = 0u;
        uint32_t blk_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint32_t wc = lds_wcnt[w];
            if (w < wave) off_w += wc;
            blk_tot += wc;
        }
        if (blk_tot != 0u && cnt_th != 0u) {
            uint32_t dst = out_so_far + off_w + w_exc;
            if (e0) row_cand[dst++] = int32_t(t0 + 0u);
            if (e1) row_cand[dst++] = int32_t(t0 + 1u);
            if (e2) row_cand[dst++] = int32_t(t0 + 2u);
            if (e3) row_cand[dst++] = int32_t(t0 + 3u);
        }
        out_so_far += blk_tot;
        if (t_base + 4096u < n_tiles) __syncthreads();
    }

    if (tid == 0u) {
        cand_cnt[tok] = int32_t(out_so_far);
    }
}

// 8d-5. Fase 3 `poda2` v2: refina em BF16 sobre `w_lm` SOMENTE os tiles sobreviventes de `cand_tiles` em paralelo com
//       `Grid = (n_split, L)` (`n_split = 32` em `L<=4`, `16` em `5<=L<=16`, `8` em `17<=L<=32` -> até `256` CUs em
//       1 onda vs apenas `L` CUs!), `Block = 256` (`__launch_bounds__(256, 4)`), `x_reg[5]` em VGPRs (0 `lds_x`, 0
//       barreira inicial!), `carregar_u4_nt` em `w_lm` (não polui L2/L3), aritmética bit-a-bit idêntica ao kernel `L=1`
//       (`dot_u4_bf16_acc` + `reduzir_soma_wave64` + `f32_para_bf16_rne`) e desempate NaN-aware D-R32-1.
//       Reutiliza `blk_lmax_scratch` (`parcial_vals`) e `tile_sup_scratch` (`parcial_ids`) já consumidos na Fase 2,
//       preservando 100% a ABI v4 sem buffers extras.
// @llmdoc Salto v12 PODA-2 v2 Fase 3: `Grid=(n_split, L)`, `Block=256 Occ=4`, `x_reg[5]` VGPR, `carregar_u4_nt`, `δ=0`.
__global__ __launch_bounds__(256, 4) void kernel_fn_lm_head_poda2_fase3_refinar_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    const int32_t* __restrict__ cand_tiles,
    const int32_t* __restrict__ cand_cnt,
    float* __restrict__ parcial_vals,
    int32_t* __restrict__ parcial_ids,
    int32_t* __restrict__ alvos_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_split
) {
    const uint32_t split = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (split >= n_split || tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..3
    const uint32_t lane = tid & 63u;

    __shared__ float lds_mv[4];
    __shared__ int32_t lds_mi[4];

    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(tok) * kOculto);
    uint4 x_reg[5];
    #pragma unroll
    for (uint32_t it = 0u; it < 5u; ++it) {
        x_reg[it] = mx_u4[it * 64u + lane];
    }

    const uint32_t n_cand = uint32_t(cand_cnt[tok]);
    const int32_t* row_cand = cand_tiles + uint64_t(tok) * n_tiles;
    const uint32_t total_linhas = n_cand << 4;
    const uint32_t stride_linhas = n_split << 2;

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;

    for (uint32_t idx = (split << 2) + wave; idx < total_linhas; idx += stride_linhas) {
        const uint32_t t_id = uint32_t(row_cand[idx >> 4]);
        const uint32_t v = (t_id << 4) | (idx & 15u);
        if (v >= V) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_lm + uint64_t(v) * kOculto);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            const uint32_t k_u4 = it * 64u + lane;
            acc = dot_u4_bf16_acc(x_reg[it], carregar_u4_nt(w_u4 + k_u4), acc);
        }
        acc = reduzir_soma_wave64(acc);
        if (lane == 0u) {
            const float val = bf16_para_f32(f32_para_bf16_rne(acc));
            if (eh_melhor_topk_f32(val, int32_t(v), best_v, best_i)) {
                best_v = val;
                best_i = int32_t(v);
            }
        }
    }

    if (lane == 0u) {
        lds_mv[wave] = best_v;
        lds_mi[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float mv = lds_mv[0];
        int32_t mi = lds_mi[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (eh_melhor_topk_f32(lds_mv[w], lds_mi[w], mv, mi)) {
                mv = lds_mv[w];
                mi = lds_mi[w];
            }
        }
        if (n_split == 1u) {
            // Sentinela fail-loud `-1` quando nenhum candidato válido foi refinado (falha na validação `[0, V)`).
            alvos_out[tok] = (mi == 0x7fffffff) ? -1 : mi;
        } else {
            parcial_vals[uint64_t(tok) * n_split + split] = mv;
            parcial_ids[uint64_t(tok) * n_split + split] = mi;
        }
    }
}

// 8d-6. Micro-kernel de redução dos `n_split <= 64` parciais da Fase 3 `poda2` v2 (`Grid = L`, `Block = 64`, 0 B LDS!).
// @llmdoc Reduz até 64 parciais `(val, id)` por token via `reduzir_argmax_wave64` (100% DPP, `0 ds_bpermute`, D-R32-1).
__global__ __launch_bounds__(64, 4) void kernel_fn_lm_head_poda2_fase3_reduzir(
    const float* __restrict__ parcial_vals,
    const int32_t* __restrict__ parcial_ids,
    int32_t* __restrict__ alvos_out,
    uint32_t L,
    uint32_t n_split
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t lane = threadIdx.x;
    float bv = (lane < n_split) ? parcial_vals[uint64_t(tok) * n_split + lane] : -INFINITY;
    int32_t bi = (lane < n_split) ? parcial_ids[uint64_t(tok) * n_split + lane] : 0x7fffffff;
    reduzir_argmax_wave64(bv, bi);
    if (lane == 0u) {
        // Sentinela fail-loud `-1` quando nenhum candidato válido foi refinado (falha na validação `[0, V)`).
        alvos_out[tok] = (bi == 0x7fffffff) ? -1 : bi;
    }
}

// 8d-7. CABECA-PODA Top-K Exata `0-ULP` (`1 <= top_k <= 64` + `greedy` + `presence_penalty` fundida, `H = 2560`):
//       Gera `logits_bf16 [L, V]` esparsos (com `-INFINITY = 0xFF80u` fora dos tiles candidatos e logits BF16 RNE
//       já penalizados nos tiles sobreviventes) + `max_vals_blks [L, n_blks_lev]` residentes em L2/MALL, alimentando
//       diretamente `mk_fn_amostrar_leviathan_preparar_draft_{b1,lote}` e `mk_dflash2_verificar_bloco_dev`.
constexpr uint32_t kPoda2TopkMaxFn = 64u;
constexpr uint32_t kPoda2MaxWavesFn = 304u * 16u;  // 4.864 partições disjuntas = 19,0 KiB em LDS
constexpr uint32_t kPoda2FlagDummyFn = 0u;
constexpr uint32_t kPoda2FlagTempFn = 1u;
constexpr uint32_t kPoda2FlagGreedyFn = 2u;

// @llmdoc Bijeção monotônica `float` finito -> `uint32_t` em `[0x00800000, 0xFF7FFFFF]` (`-0.0f == +0.0f -> 0x80000000`).
__device__ __forceinline__ uint32_t float_finito_para_ord_u32_fn(float x) {
    if (x == 0.0f) x = 0.0f;
    const uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? (~b) : (b | 0x80000000u);
}

// @llmdoc Inversa exata bit-a-bit de `float_finito_para_ord_u32_fn` para `ord >= 0x00800000u`.
__device__ __forceinline__ float ord_u32_para_float_finito_fn(uint32_t ord) {
    const uint32_t b = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : (~ord);
    return __uint_as_float(b);
}

// @llmdoc Chave ordinal BF16 RNE monotônica (`-Inf=0x007f < -fin < +-0.0=0x8000 < +fin < +Inf=0xff80 < NaN=0xffffffff`).
__device__ __forceinline__ uint32_t rne_chave_bf16_poda2_fn(float x) {
    const uint32_t u = uint32_t(f32_para_bf16_rne(x));
    if ((u & 0x7fffu) > 0x7f80u) return 0xffffffffu;
    if (u == 0x8000u) return 0x8000u;
    return (u & 0x8000u) ? ((~u) & 0xffffu) : (u | 0x8000u);
}

// @llmdoc Inicializa `logits_bf16 [L, V]` em L2/MALL com `-INFINITY` BF16 (`0xFF80u`, via stores `uint4` de `0xFF80FF80u`)
//         e `max_vals_blks [L, n_blks_lev]` com `-INFINITY` FP32 (`Block = 256`, `Occ = 4`, `0` LDS, `0` spill).
__global__ __launch_bounds__(256, 4) void kernel_fn_inicializar_logits_esparsos_neg_inf(
    uint16_t* __restrict__ logits_bf16,
    float* __restrict__ max_vals_blks,
    uint64_t total_u16,
    uint32_t total_mv
) {
    const uint64_t gtid = uint64_t(blockIdx.x) * 256ULL + uint64_t(threadIdx.x);
    const uint64_t stride = uint64_t(gridDim.x) * 256ULL;

    if ((reinterpret_cast<uintptr_t>(logits_bf16) & 15u) == 0u) {
        const uint64_t n_u4 = total_u16 >> 3;
        uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(logits_bf16);
        const uint4 neg_inf4 = make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);
        for (uint64_t i = gtid; i < n_u4; i += stride) {
            dst_u4[i] = neg_inf4;
        }
        const uint64_t tail_idx = (n_u4 << 3) + gtid;
        if (tail_idx < total_u16) {
            logits_bf16[tail_idx] = 0xFF80u;
        }
    } else {
        for (uint64_t i = gtid; i < total_u16; i += stride) {
            logits_bf16[i] = 0xFF80u;
        }
    }

    if (max_vals_blks != nullptr) {
        for (uint64_t j = gtid; j < uint64_t(total_mv); j += stride) {
            max_vals_blks[j] = -INFINITY;
        }
    }
}

// @llmdoc Fase 2 Top-K Exata Flash-Next (`Grid = L`, `Block = 1024`, `19,1 KiB` LDS `<= 64 KiB`, `0` spill, `0 ds_bpermute`):
//         encontra bit-a-bit o `K`-ésimo maior valor finito `inf_K` dentre as `n_blks_poda * 16` partições disjuntas
//         `wave_lmax` via busca binária cooperativa de 32 passos em LDS, incorpora `presence_penalty` exata e compacta
//         `cand_tiles` via varredura inclusiva DPP64.
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_poda2_topk_fase2_filtrar(
    const float* __restrict__ tile_sup,
    const float* __restrict__ wave_lmax,
    int32_t* __restrict__ cand_tiles,
    int32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ slot_ids_i32,
    const uint32_t* __restrict__ params_u32,
    const uint32_t* __restrict__ flags_vaga_u32,
    const int32_t* __restrict__ top_k_por_req_i32,
    const int32_t* __restrict__ greedy_mask_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t T_passo,
    int32_t n_slots,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks_poda
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t b = tok / T_passo;
    if (b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t lane = tid & 63u;

    __shared__ uint32_t s_wmax[kPoda2MaxWavesFn];  // 19.456 B
    __shared__ uint32_t s_wcnt[2][16];             //    128 B
    __shared__ uint32_t s_ctrl[4];                 //     16 B ([0]=ativa, [1]=manter_tudo, [2]=K_req, [3]=pp_bits)

    if (tid == 0u) {
        const int32_t slot = (slot_ids_i32 != nullptr) ? slot_ids_i32[b] : int32_t(b);
        bool ativa = (slot >= 0 && slot < n_slots);
        bool manter_tudo = false;
        uint32_t k_req = 1u;

        if (ativa) {
            if (flags_vaga_u32 != nullptr) {
                const uint32_t flg = flags_vaga_u32[b];
                if (flg == kPoda2FlagDummyFn) {
                    ativa = false;
                } else if (flg == kPoda2FlagGreedyFn) {
                    k_req = 1u;
                } else if (flg == kPoda2FlagTempFn) {
                    if (params_u32 != nullptr) {
                        const uint32_t tk_raw = params_u32[uint64_t(b) * 6u + 3u];
                        const uint32_t tk = (tk_raw >= V) ? 0u : tk_raw;
                        if (tk >= 1u && tk <= kPoda2TopkMaxFn) {
                            k_req = tk;
                        } else {
                            manter_tudo = true;
                        }
                    } else if (top_k_por_req_i32 != nullptr) {
                        const int32_t tk_i = top_k_por_req_i32[b];
                        const uint32_t tk = (tk_i <= 0 || uint32_t(tk_i) >= V) ? 0u : uint32_t(tk_i);
                        if (tk >= 1u && tk <= kPoda2TopkMaxFn) {
                            k_req = tk;
                        } else {
                            manter_tudo = true;
                        }
                    } else {
                        manter_tudo = true;
                    }
                } else {
                    manter_tudo = true;
                }
            } else if (params_u32 != nullptr) {
                const uint32_t* p_req = params_u32 + uint64_t(b) * 6u;
                if (p_req[0] == 0u) {
                    k_req = 1u;
                } else {
                    const uint32_t tk_raw = p_req[3];
                    const uint32_t tk = (tk_raw >= V) ? 0u : tk_raw;
                    if (tk >= 1u && tk <= kPoda2TopkMaxFn) {
                        k_req = tk;
                    } else {
                        manter_tudo = true;
                    }
                }
            } else {
                const bool eh_greedy = (greedy_mask_i32 != nullptr) && (greedy_mask_i32[b] != 0);
                if (eh_greedy) {
                    k_req = 1u;
                } else if (top_k_por_req_i32 != nullptr) {
                    const int32_t tk_i = top_k_por_req_i32[b];
                    const uint32_t tk = (tk_i <= 0 || uint32_t(tk_i) >= V) ? 0u : uint32_t(tk_i);
                    if (tk >= 1u && tk <= kPoda2TopkMaxFn) {
                        k_req = tk;
                    } else {
                        manter_tudo = true;
                    }
                } else {
                    manter_tudo = true;
                }
            }
        }

        const float pp_val = (pp_lote_f32 != nullptr) ? pp_lote_f32[b] : 0.0f;
        if (!isfinite(pp_val)) {
            manter_tudo = true;
        }
        s_ctrl[0] = ativa ? 1u : 0u;
        s_ctrl[1] = manter_tudo ? 1u : 0u;
        s_ctrl[2] = k_req;
        s_ctrl[3] = __float_as_uint(pp_val);
    }
    __syncthreads();

    if (s_ctrl[0] == 0u) {
        if (tid == 0u) {
            cand_cnt[tok] = 0;
        }
        return;
    }

    bool manter_tudo = (s_ctrl[1] != 0u);
    const uint32_t k_req = s_ctrl[2];
    const float pp = __uint_as_float(s_ctrl[3]);

    const uint32_t n_waves_raw = n_blks_poda * 16u;
    const uint32_t n_waves_tot = (n_waves_raw <= kPoda2MaxWavesFn) ? n_waves_raw : kPoda2MaxWavesFn;
    const float* __restrict__ row_wmax = wave_lmax + uint64_t(tok) * uint64_t(n_waves_raw);

    uint32_t res_ord = 0u;
    if (!manter_tudo) {
        uint32_t fin_loc = 0u;
        for (uint32_t i = tid; i < n_waves_tot; i += 1024u) {
            const float wv = row_wmax[i];
            if (isfinite(wv)) {
                s_wmax[i] = float_finito_para_ord_u32_fn(wv);
                ++fin_loc;
            } else {
                s_wmax[i] = 0u;
            }
        }
        const uint32_t fin_w = varredura_inclusiva_wave64_u32(fin_loc, lane);
        if (lane == 63u) s_wcnt[0][wave] = fin_w;
        __syncthreads();

        uint32_t n_finitos = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            n_finitos += s_wcnt[0][w];
        }
        if (n_finitos < k_req) {
            manter_tudo = true;
        } else {
            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t cand_ord = res_ord | (1u << uint32_t(bit));
                uint32_t ge_loc = 0u;
                for (uint32_t i = tid; i < n_waves_tot; i += 1024u) {
                    ge_loc += uint32_t(s_wmax[i] >= cand_ord);
                }
                const uint32_t ge_w = varredura_inclusiva_wave64_u32(ge_loc, lane);
                const uint32_t buf_b = uint32_t(bit) & 1u;
                if (lane == 63u) s_wcnt[buf_b][wave] = ge_w;
                __syncthreads();

                uint32_t tot_ge = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    tot_ge += s_wcnt[buf_b][w];
                }
                if (tot_ge >= k_req) {
                    res_ord = cand_ord;
                }
            }
        }
    }

    const float inf_k = (!manter_tudo && res_ord >= 0x00800000u) ? ord_u32_para_float_finito_fn(res_ord) : -INFINITY;
    if (!isfinite(inf_k)) {
        manter_tudo = true;
    }
    const float delta_min = (!manter_tudo) ? fmaxf(pp, 0.0f) : 0.0f;
    const float delta_max = (!manter_tudo) ? fmaxf(-pp, 0.0f) : 0.0f;
    const float inf_k_bf = bf16_para_f32(f32_para_bf16_rne(inf_k));
    const float lcut_bf = bf16_para_f32(f32_para_bf16_rne(inf_k_bf - delta_min));
    const uint32_t chave_lcut = rne_chave_bf16_poda2_fn(lcut_bf);
    __syncthreads();

    const float* __restrict__ row_sup = tile_sup + uint64_t(tok) * uint64_t(n_tiles);
    int32_t* __restrict__ row_cand = cand_tiles + uint64_t(tok) * uint64_t(n_tiles);
    const bool alinhado_f4 = ((reinterpret_cast<uintptr_t>(row_sup) & 15u) == 0u);
    uint32_t out_so_far = 0u;

    auto testar_sup = [&](float sup) -> bool {
        if (manter_tudo || isnan(sup)) return true;
        const float sup_bf = bf16_para_f32(f32_para_bf16_rne(sup));
        const float sup_pen_bf = bf16_para_f32(f32_para_bf16_rne(sup_bf + delta_max));
        return rne_chave_bf16_poda2_fn(sup_pen_bf) >= chave_lcut;
    };

    for (uint32_t t_base = 0u; t_base < n_tiles; t_base += 4096u) {
        const uint32_t t0 = t_base + (tid << 2);
        bool e0 = false;
        bool e1 = false;
        bool e2 = false;
        bool e3 = false;
        if (alinhado_f4 && (t0 + 3u < n_tiles)) {
            const float4 s4 = *reinterpret_cast<const float4*>(row_sup + t0);
            e0 = testar_sup(s4.x);
            e1 = testar_sup(s4.y);
            e2 = testar_sup(s4.z);
            e3 = testar_sup(s4.w);
        } else if (t0 < n_tiles) {
            e0 = testar_sup(row_sup[t0]);
            if (t0 + 1u < n_tiles) e1 = testar_sup(row_sup[t0 + 1u]);
            if (t0 + 2u < n_tiles) e2 = testar_sup(row_sup[t0 + 2u]);
            if (t0 + 3u < n_tiles) e3 = testar_sup(row_sup[t0 + 3u]);
        }
        const uint32_t cnt_th = uint32_t(e0) + uint32_t(e1) + uint32_t(e2) + uint32_t(e3);
        const uint32_t w_inc = varredura_inclusiva_wave64_u32(cnt_th, lane);
        const uint32_t w_exc = w_inc - cnt_th;
        if (lane == 63u) s_wcnt[0][wave] = w_inc;
        __syncthreads();

        uint32_t off_w = 0u;
        uint32_t blk_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint32_t wc = s_wcnt[0][w];
            if (w < wave) off_w += wc;
            blk_tot += wc;
        }
        if (blk_tot != 0u && cnt_th != 0u) {
            uint32_t dst = out_so_far + off_w + w_exc;
            if (e0) row_cand[dst++] = int32_t(t0 + 0u);
            if (e1) row_cand[dst++] = int32_t(t0 + 1u);
            if (e2) row_cand[dst++] = int32_t(t0 + 2u);
            if (e3) row_cand[dst++] = int32_t(t0 + 3u);
        }
        out_so_far += blk_tot;
        if (t_base + 4096u < n_tiles) __syncthreads();
    }

    if (tid == 0u) {
        cand_cnt[tok] = int32_t(out_so_far);
    }
}

// @llmdoc Fase 3 Top-K + Presence Penalty Fundida Flash-Next (`Grid = (n_split, L)`, `Block = 256`, `Occ = 4`,
//         `< 128 B` LDS, `x_reg[5]` VGPR, `0` spill, `0 B` private_seg, `0 ds_bpermute`): avalia `w_lm [V, 2560]` BF16
//         (`carregar_u4_nt`) apenas nos tiles sobreviventes, aplica `presence_penalty` dedup 1x com fail-loud `D-R32-1`
//         em `!isfinite(pp)` e grava `logits_out_bf16` + `max_vals_out` prontos em L2/MALL.
__global__ __launch_bounds__(256, 4) void kernel_fn_lm_head_poda2_topk_fase3_refinar_pp_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    const int32_t* __restrict__ cand_tiles,
    const int32_t* __restrict__ cand_cnt,
    uint16_t* __restrict__ logits_out_bf16,
    float* __restrict__ max_vals_out,
    const uint32_t* __restrict__ presenca_bits_u32,
    const int32_t* __restrict__ ids_spec_i32,
    uint32_t stride_spec,
    uint32_t usar_ancora_zero,
    const int32_t* __restrict__ slot_ids_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t T_passo,
    int32_t n_slots,
    uint32_t L,
    uint32_t V,
    uint32_t v_words,
    uint32_t n_tiles,
    uint32_t n_split,
    uint32_t n_blks_lev
) {
    const uint32_t split = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (split >= n_split || tok >= L) return;
    const uint32_t b = tok / T_passo;
    const uint32_t l_local = tok % T_passo;
    if (b >= B) return;

    const int32_t slot = (slot_ids_i32 != nullptr) ? slot_ids_i32[b] : int32_t(b);
    if (slot < 0 || slot >= n_slots) return;

    const uint32_t tid = threadIdx.x;
    const float pp = (pp_lote_f32 != nullptr) ? pp_lote_f32[b] : 0.0f;
    if (!isfinite(pp)) {
        if (split == 0u && tid == 0u) {
            logits_out_bf16[uint64_t(tok) * uint64_t(V)] = 0x7FC0u;
            if (max_vals_out != nullptr && n_blks_lev > 0u) {
                max_vals_out[uint64_t(tok) * uint64_t(n_blks_lev)] = NAN;
            }
        }
        return;
    }

    const int32_t n_cand_i = cand_cnt[tok];
    if (n_cand_i <= 0) return;

    const uint32_t wave = tid >> 6;  // 0..3
    const uint32_t lane = tid & 63u;

    __shared__ uint32_t s_spec[16];
    __shared__ uint32_t s_n_spec;
    __shared__ float lds_mv[4];

    const bool aplicar_pp = (pp != 0.0f);
    const uint32_t* __restrict__ bits_slot = (aplicar_pp && presenca_bits_u32 != nullptr)
        ? (presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words))
        : nullptr;

    if (tid == 0u) {
        uint32_t n_sp = 0u;
        if (aplicar_pp && ids_spec_i32 != nullptr && l_local > 0u) {
            const uint32_t l_lim = (l_local <= 16u) ? l_local : 16u;
            const uint32_t off_anc = (usar_ancora_zero != 0u) ? 1u : 0u;
            for (uint32_t j = 0u; j < l_lim; ++j) {
                const uint32_t col_sp = j + off_anc;
                if (col_sp >= stride_spec) break;
                const int32_t dj = ids_spec_i32[uint64_t(b) * uint64_t(stride_spec) + uint64_t(col_sp)];
                if (dj >= 0 && uint32_t(dj) < V) {
                    s_spec[n_sp++] = uint32_t(dj);
                }
            }
        }
        s_n_spec = n_sp;
    }
    __syncthreads();

    const uint32_t n_spec = s_n_spec;
    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(tok) * kOculto);
    uint4 x_reg[5];
    #pragma unroll
    for (uint32_t it = 0u; it < 5u; ++it) {
        x_reg[it] = mx_u4[it * 64u + lane];
    }

    const uint32_t n_cand = uint32_t(n_cand_i);
    const int32_t* __restrict__ row_cand = cand_tiles + uint64_t(tok) * uint64_t(n_tiles);
    const uint32_t total_linhas = n_cand << 4;
    const uint32_t stride_linhas = n_split << 2;
    uint16_t* __restrict__ row_logits = logits_out_bf16 + uint64_t(tok) * uint64_t(V);

    float best_v = -INFINITY;

    for (uint32_t idx = (split << 2) + wave; idx < total_linhas; idx += stride_linhas) {
        const uint32_t t_id = uint32_t(row_cand[idx >> 4]);
        const uint32_t v = (t_id << 4) | (idx & 15u);
        if (v >= V) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_lm + uint64_t(v) * kOculto);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            const uint32_t k_u4 = it * 64u + lane;
            acc = dot_u4_bf16_acc(x_reg[it], carregar_u4_nt(w_u4 + k_u4), acc);
        }
        acc = reduzir_soma_wave64(acc);
        if (lane == 0u) {
            uint16_t val_bf16 = f32_para_bf16_rne(acc);
            if (val_bf16 == 0x8000u) val_bf16 = 0x0000u;
            float val_f32 = bf16_para_f32(val_bf16);
            if (aplicar_pp && isfinite(val_f32)) {
                bool visto = (bits_slot != nullptr) && ((bits_slot[v >> 5] & (1u << (v & 31u))) != 0u);
                if (!visto) {
                    for (uint32_t sp_i = 0u; sp_i < n_spec; ++sp_i) {
                        if (s_spec[sp_i] == v) {
                            visto = true;
                            break;
                        }
                    }
                }
                if (visto) {
                    val_bf16 = f32_para_bf16_rne(val_f32 - pp);
                    val_f32 = bf16_para_f32(val_bf16);
                }
            }
            row_logits[v] = val_bf16;
            best_v = fmax_propagar_nan_f32(best_v, val_f32);
        }
    }

    if (lane == 0u) {
        lds_mv[wave] = best_v;
    }
    __syncthreads();

    if (tid == 0u && max_vals_out != nullptr && split < n_blks_lev) {
        const float mv = fmax_propagar_nan_f32(
            fmax_propagar_nan_f32(lds_mv[0], lds_mv[1]),
            fmax_propagar_nan_f32(lds_mv[2], lds_mv[3])
        );
        max_vals_out[uint64_t(tok) * uint64_t(n_blks_lev) + uint64_t(split)] = mv;
    }
}

// =================================================================================================
// 9. COMMIT / ROLLBACK BATCHED (36 GDN + PLE) E SELEÇÃO DE RAIZ DRAFT MTP3
// =================================================================================================

// 9a. Commit batched de `ple_conv_state` (stride `ple_conv_stride`, camada 36) e 36 `conv_state` GDN
//     (stride `gdn_conv_stride`, camadas 0..35) nos índices canônicos `0..8` e `0..2`.
//     Grid = (40, 37, B), Block = 256 (`__launch_bounds__(256, 4)`, Occ=4, 0 spill).
__global__ __launch_bounds__(256, 4) void kernel_fn_commit_conv_ple_gdn_batched(
    const uint64_t* __restrict__ ple_conv_ptrs,
    const uint16_t* __restrict__ ent_ple_conv,
    const uint64_t* __restrict__ gdn_conv_ptrs,
    const uint16_t* __restrict__ qkvzba_gdn_all,
    const int32_t* __restrict__ aceitos_por_req,
    uint32_t ple_conv_stride,
    uint32_t gdn_conv_stride,
    uint32_t B_stride_ptrs,
    uint32_t L_cap,
    uint32_t stride_qkv,
    uint32_t B,
    uint32_t T
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t layer = blockIdx.y;
    const uint32_t req = blockIdx.z;
    if (c >= kHcLarg || req >= B) return;

    // Falha fail-loud do verificador (ex.: NaN/+Inf grava `num_aceitos == 0`): não avançar `conv_state` (achado 7644a689 #5).
    const int32_t ac_raw = aceitos_por_req[req];
    if (ac_raw <= 0) return;
    const uint32_t aceitos = clampear_aceitos_req(ac_raw, T);

    if (layer == kGdnCamadas) {
        if (!ple_conv_ptrs || !ent_ple_conv) return;
        const uint32_t cols_ent = 9u + T;
        const uint16_t* src = ent_ple_conv + (uint64_t(req) * kHcLarg + c) * cols_ent + aceitos;
        const PtrGlobal<uint16_t> dst =
            reinterpret_cast<PtrGlobal<uint16_t>>(uintptr_t(ple_conv_ptrs[req])) + uint64_t(c) * ple_conv_stride;
        #pragma unroll
        for (uint32_t j = 0u; j < 9u; ++j) {
            dst[j] = src[j];
        }
        return;
    }

    const PtrGlobal<uint16_t> h_slot = reinterpret_cast<PtrGlobal<uint16_t>>(
        uintptr_t(gdn_conv_ptrs[uint64_t(layer) * B_stride_ptrs + req])
    ) + uint64_t(c) * gdn_conv_stride;
    const uint16_t old1 = h_slot[1];
    const uint16_t old2 = h_slot[2];
    const uint16_t* q_base = qkvzba_gdn_all + (uint64_t(layer) * L_cap + uint64_t(req) * T) * stride_qkv + c;

    if (aceitos >= 3u) {
        h_slot[0] = q_base[uint64_t(aceitos - 3u) * stride_qkv];
        h_slot[1] = q_base[uint64_t(aceitos - 2u) * stride_qkv];
        h_slot[2] = q_base[uint64_t(aceitos - 1u) * stride_qkv];
    } else if (aceitos == 2u) {
        h_slot[0] = old2;
        h_slot[1] = q_base[0];
        h_slot[2] = q_base[uint64_t(stride_qkv)];
    } else {
        h_slot[0] = old1;
        h_slot[1] = old2;
        h_slot[2] = q_base[0];
    }
}

// 9b. Rollback condicional batched de `replayssm.ckpt` nas 36 camadas GDN (`Grid = (64, 36, B)`, `Block = 256`, Occ=4).
//     Slots com `aceitos_por_req[req] >= T` retornam imediatamente (zero tráfego HBM3!). Cópia 4-way desenrolada em
//     `PtrGlobal<F32x4>` (`0 flat_*`) com `carregar_f4_nt`/`armazenar_f4_nt` (zero poluição/write-allocate L2/L3 nos
//     até 24 MiB/camada × 36 camadas, 4× ILP HBM3, 196.608 / 16.384 = 12 = 3 × 4 exato!).
// @llmdoc Salto v16-BoB (Wave 9B) rollback GDN batched (medido `-13,0%` em `task-20150`: `248,0 -> 215,8 µs`):
//         `PtrGlobal<F32x4>` (`1 -> 0 flat_*`), 4-way unroll com `carregar_f4_nt`/`armazenar_f4_nt` (zero write-allocate
//         L2/L3 e 4× ILP HBM3, cópia 100% bit-exata).
__global__ __launch_bounds__(256, 4) void kernel_fn_rollback_gdn_s_batched(
    const uint64_t* __restrict__ gdn_s_ptrs,
    const float* __restrict__ s_snaps_all,
    const int32_t* __restrict__ aceitos_por_req,
    uint32_t B_stride_ptrs,
    uint32_t B_cap,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T
) {
    const uint32_t layer = blockIdx.y;
    const uint32_t req = blockIdx.z;
    if (layer >= kGdnCamadas || req >= B) return;

    const uint32_t aceitos = clampear_aceitos_req(aceitos_por_req[req], T);
    if (aceitos >= T) return;

    const uint32_t snap_idx = aceitos - 1u;
    if (snap_idx >= T_cap) return;
    constexpr uint32_t VEC4_PER_S = (kGdnHv * 128u * 128u) >> 2;  // 196.608
    const F32x4* src = reinterpret_cast<const F32x4*>(
        s_snaps_all + ((uint64_t(layer) * B_cap + req) * T_cap + snap_idx) * (kGdnHv * 128u * 128u)
    );
    const PtrGlobal<F32x4> dst = reinterpret_cast<PtrGlobal<F32x4>>(
        uintptr_t(gdn_s_ptrs[uint64_t(layer) * B_stride_ptrs + req])
    );

    const uint32_t stride = gridDim.x * 256u;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    for (; idx + 3u * stride < VEC4_PER_S; idx += 4u * stride) {
        const F32x4 v0 = carregar_f4_nt(src + idx);
        const F32x4 v1 = carregar_f4_nt(src + idx + stride);
        const F32x4 v2 = carregar_f4_nt(src + idx + 2u * stride);
        const F32x4 v3 = carregar_f4_nt(src + idx + 3u * stride);
        armazenar_f4_nt(dst + idx, v0);
        armazenar_f4_nt(dst + idx + stride, v1);
        armazenar_f4_nt(dst + idx + 2u * stride, v2);
        armazenar_f4_nt(dst + idx + 3u * stride, v3);
    }
    for (; idx < VEC4_PER_S; idx += stride) {
        armazenar_f4_nt(dst + idx, carregar_f4_nt(src + idx));
    }
}

// 9c. Seleciona `x_d_raiz[r]` (`[B, 10240]`) e `mixed_d1[r]` (`[B, 2560]`) em `r * T + (aceitos[r] - 1)`
//     em 1 único launch (`Grid = (40, B)`, `Block = 256`, Occ=4, 0 spill).
__global__ __launch_bounds__(256, 4) void kernel_fn_selecionar_raiz_draft_batched(
    const uint16_t* __restrict__ x_d_sync,
    const uint16_t* __restrict__ mixed_sync,
    const int32_t* __restrict__ aceitos_por_req,
    uint16_t* __restrict__ x_d_raiz_out,
    uint16_t* __restrict__ mixed_d1_out,
    uint32_t B,
    uint32_t T
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t req = blockIdx.y;
    if (c >= kHcLarg || req >= B) return;

    const uint32_t aceitos = clampear_aceitos_req(aceitos_por_req[req], T);
    const uint32_t j_sel = aceitos - 1u;
    const uint32_t src_tok = req * T + j_sel;

    x_d_raiz_out[uint64_t(req) * kHcLarg + c] = x_d_sync[uint64_t(src_tok) * kHcLarg + c];
    if (mixed_sync != nullptr && mixed_d1_out != nullptr && c < kOculto) {
        mixed_d1_out[uint64_t(req) * kOculto + c] = mixed_sync[uint64_t(src_tok) * kOculto + c];
    }
}

// 9c. Verificação greedy `T=4` + preparação 100% GPU de `aceitos`, `ids_draft_sync` e `pos_draft_1/2` (`B=1`).
//     `Grid = 1, Block = 64` (1 wave, `< 2 µs`, 100% CUDAGraph-safe, 0 LDS, 0 spill).
// @llmdoc Salto v10 (ABI v3): permite fundir target + verificação + commit/rollback + draft_sync + cadeia MTP3
//         num único Mega-Grafo `B=1` Greedy `T=4`, eliminando o sync D2H intermediário e o 2º H2D.
//         Confia na garantia do argmax/poda anterior (`id in [0, kVocabQwen38)`); tanto `aceitos` quanto os tokens
//         retornados são validados fail-loud no host após o D2H de 32 B (`runtime/motor_standalone_mi300.py`).
//         As posições de draft aplicam clamp `min(contexto_max - 1, pos + aceitos + k)` (`k in {0, 1}`),
//         idêntico ao caminho host.
__global__ __launch_bounds__(64, 4) void kernel_fn_verificar_greedy_preparar_draft_b1(
    const int32_t* __restrict__ alvos_i32,
    const int32_t* __restrict__ ids_target_i32,
    const int32_t* __restrict__ pos_atual_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int32_t* __restrict__ ids_draft_sync_i32,
    int32_t* __restrict__ pos_draft_1_i32,
    int32_t* __restrict__ pos_draft_2_i32,
    int32_t contexto_max
) {
    if (threadIdx.x != 0u) return;
    const int32_t a0 = alvos_i32[0];
    const int32_t a1 = alvos_i32[1];
    const int32_t a2 = alvos_i32[2];
    const int32_t a3 = alvos_i32[3];

    int32_t nb = 0;
    if (a0 == ids_target_i32[1]) {
        nb = 1;
        if (a1 == ids_target_i32[2]) {
            nb = 2;
            if (a2 == ids_target_i32[3]) {
                nb = 3;
            }
        }
    }
    const int32_t aceitos = nb + 1;
    aceitos_out_i32[0] = aceitos;

    const int32_t a_ult = (aceitos == 1) ? a0 : ((aceitos == 2) ? a1 : ((aceitos == 3) ? a2 : a3));
    ids_draft_sync_i32[0] = a0;
    ids_draft_sync_i32[1] = (aceitos > 1) ? a1 : a_ult;
    ids_draft_sync_i32[2] = (aceitos > 2) ? a2 : a_ult;
    ids_draft_sync_i32[3] = (aceitos > 3) ? a3 : a_ult;

    const int32_t pos = pos_atual_i32[0];
    const int32_t pos_lim = contexto_max - 1;
    const int32_t p1 = pos + aceitos;
    const int32_t p2 = pos + aceitos + 1;
    pos_draft_1_i32[0] = (p1 < pos_lim) ? p1 : pos_lim;
    pos_draft_2_i32[0] = (p2 < pos_lim) ? p2 : pos_lim;
}

// 9d. Empacota `[alvos[0..3], aceitos[0], drafts[0,0], drafts[1,0], drafts[2,0]]` em `[8] int32` contíguos (`32 B`).
//     `Grid = 1, Block = 64` (1 wave, `< 1 µs`, 100% CUDAGraph-safe, 0 LDS, 0 spill).
// @llmdoc Salto v10 (ABI v3): reduz 2 D2H syncs para 1 único D2H de 32 B ao final do Mega-Grafo único `B=1`.
__global__ __launch_bounds__(64, 4) void kernel_fn_empacotar_saida_megagrafo_b1(
    const int32_t* __restrict__ alvos_i32,
    const int32_t* __restrict__ aceitos_i32,
    const int32_t* __restrict__ drafts_i32,
    int32_t* __restrict__ saida8_i32,
    int32_t stride_drafts
) {
    const uint32_t tid = threadIdx.x;
    if (tid < 4u) {
        saida8_i32[tid] = alvos_i32[tid];
    } else if (tid == 4u) {
        saida8_i32[4] = aceitos_i32[0];
    } else if (tid < 8u) {
        saida8_i32[tid] = drafts_i32[int64_t(tid - 5u) * int64_t(stride_drafts)];
    }
}

// 9e. Verificação greedy `T=4` + preparação 100% GPU de `aceitos`, `ids_draft_sync` e `pos_draft_1/2` para `B in 1..8`.
//     `Grid = 1, Block = 64` (1 wave, 1 thread por requisição `r < B`, `< 2 µs`, 100% CUDAGraph-safe, 0 LDS, 0 spill).
// @llmdoc Salto v11 (ABI v4): ponte 100% GPU entre Target e Commit/Rollback + Draft MTP3 dentro do Mega-Grafo Greedy
//         Batched `B in (1, 2, 4, 8)`, eliminando o sync intermediário e o gap host de ~1,0 ms/passo em `B=8`.
//         As posições de draft aplicam clamp `min(contexto_max - 1, pos + aceitos + k)` (`k in {0, 1}`), idêntico ao host.
__global__ __launch_bounds__(64, 4) void kernel_fn_verificar_greedy_preparar_draft_batched(
    const int32_t* __restrict__ alvos_i32,
    const int32_t* __restrict__ ids_target_i32,
    const int32_t* __restrict__ pos_atual_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int32_t* __restrict__ ids_draft_sync_i32,
    int32_t* __restrict__ pos_draft_1_i32,
    int32_t* __restrict__ pos_draft_2_i32,
    uint32_t B,
    int32_t contexto_max
) {
    const uint32_t r = threadIdx.x;
    if (r >= B) return;

    const uint32_t row0 = r * 4u;
    const int32_t a0 = alvos_i32[row0 + 0u];
    const int32_t a1 = alvos_i32[row0 + 1u];
    const int32_t a2 = alvos_i32[row0 + 2u];
    const int32_t a3 = alvos_i32[row0 + 3u];

    int32_t nb = 0;
    if (a0 == ids_target_i32[row0 + 1u]) {
        nb = 1;
        if (a1 == ids_target_i32[row0 + 2u]) {
            nb = 2;
            if (a2 == ids_target_i32[row0 + 3u]) {
                nb = 3;
            }
        }
    }
    const int32_t aceitos = nb + 1;
    aceitos_out_i32[r] = aceitos;

    const int32_t a_ult = (aceitos == 1) ? a0 : ((aceitos == 2) ? a1 : ((aceitos == 3) ? a2 : a3));
    ids_draft_sync_i32[row0 + 0u] = a0;
    ids_draft_sync_i32[row0 + 1u] = (aceitos > 1) ? a1 : a_ult;
    ids_draft_sync_i32[row0 + 2u] = (aceitos > 2) ? a2 : a_ult;
    ids_draft_sync_i32[row0 + 3u] = (aceitos > 3) ? a3 : a_ult;

    const int32_t pos = pos_atual_i32[r];
    const int32_t pos_lim = contexto_max - 1;
    const int32_t p1 = pos + aceitos;
    const int32_t p2 = pos + aceitos + 1;
    pos_draft_1_i32[r] = (p1 < pos_lim) ? p1 : pos_lim;
    pos_draft_2_i32[r] = (p2 < pos_lim) ? p2 : pos_lim;
}

// 9f. Empacota `[B, 8]` `int32` (`[alvos[r*4..r*4+3], aceitos[r], drafts[0,r], drafts[1,r], drafts[2,r]]`) em `<= 256 B`.
//     `Grid = 1, Block = 64` (1 wave, 1 thread por `int32`, `< 1 µs`, 100% CUDAGraph-safe, 0 LDS, 0 spill).
// @llmdoc Salto v11 (ABI v4): fecha o Mega-Grafo Batched `B in (1, 2, 4, 8)` com 1 único D2H de `32..256 B` por passo.
__global__ __launch_bounds__(64, 4) void kernel_fn_empacotar_saida_megagrafo_batched(
    const int32_t* __restrict__ alvos_i32,
    const int32_t* __restrict__ aceitos_i32,
    const int32_t* __restrict__ drafts_i32,
    int32_t* __restrict__ saida_b8_i32,
    uint32_t B,
    int32_t stride_drafts
) {
    const uint32_t tid = threadIdx.x;
    if (tid >= B * 8u) return;
    const uint32_t r = tid >> 3;
    const uint32_t c = tid & 7u;
    int32_t val = 0;
    if (c < 4u) {
        val = alvos_i32[r * 4u + c];
    } else if (c == 4u) {
        val = aceitos_i32[r];
    } else {
        val = drafts_i32[int64_t(c - 5u) * int64_t(stride_drafts) + int64_t(r)];
    }
    saida_b8_i32[tid] = val;
}

// =================================================================================================
// 9g..9k. MEGA-GRAFO B=1..8 `temperatura > 0` E LOTE MISTO (LEVIATHAN `δ = 0` 100% GPU, ABI v6)
// =================================================================================================

constexpr uint32_t kOrdBf16Nan = 0xFFFFFFFFu;
constexpr uint32_t kOrdBf16PosInf = 0xFF80u;  // `bf16_para_ord_seguro(0x7F80u) = 0x7F80u ^ 0x8000u = 0xFF80u`
constexpr uint32_t kFlagVagaDummy = 0u;
constexpr uint32_t kFlagVagaTemp = 1u;
constexpr uint32_t kFlagVagaGreedy = 2u;

// Janelas quentes de histograma 16-bit BF16 em LDS (`5.120` bins = `20 KiB`, 0 contenção de atômicas L2):
// - Positiva: `0xBA00..0xC3FF` (`+2^-11` até `+510.0`, cobre integralmente `[+2^-11, +256.0]`) -> `lds_hist[0..2559]`
// - Negativa: `0x3C00..0x45FF` (`-510.0` até `-2^-11`, cobre integralmente `[-256.0, -2^-11]`) -> `lds_hist[2560..5119]`
// - Fora das duas janelas (`< 0,01%` dos logits): `atomicAdd` direto em `hist[]` global (100% bit-exato).
constexpr uint32_t kOrdPosIni = 0xBA00u;
constexpr uint32_t kOrdPosFim = 0xC3FFu;
constexpr uint32_t kOrdNegIni = 0x3C00u;
constexpr uint32_t kOrdNegFim = 0x45FFu;
constexpr uint32_t kTamJanelaLds = 2560u;
constexpr uint32_t kOrdNegIniU4 = kOrdNegIni >> 2;  // 3840
constexpr uint32_t kOrdPosIniU4 = kOrdPosIni >> 2;  // 11904
constexpr uint32_t kTamJanelaU4 = kTamJanelaLds >> 2;  // 640
static_assert(kOrdPosFim - kOrdPosIni + 1u == kTamJanelaLds, "Janela positiva LDS deve ter 2560 bins");
static_assert(kOrdNegFim - kOrdNegIni + 1u == kTamJanelaLds, "Janela negativa LDS deve ter 2560 bins");
static_assert((kOrdPosIni & 3u) == 0u && (kOrdNegIni & 3u) == 0u && (kTamJanelaLds & 3u) == 0u,
              "Janelas LDS devem ser alinhadas a uint4 (16 bytes)");

// @llmdoc Bijeção monotônica estrita BF16 -> `uint32_t` em `[0, 65535]` (canonicalizando `-0.0 -> +0.0` e `NaN -> kOrdBf16Nan`).
__device__ __forceinline__ uint32_t bf16_para_ord_seguro(uint16_t bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return kOrdBf16Nan;
    if (bits == 0x8000u) bits = 0x0000u;
    return (bits & 0x8000u) ? uint32_t(uint16_t(~bits)) : uint32_t(bits ^ 0x8000u);
}

// @llmdoc Acumula um código `ord` no histograma duplo em LDS (janelas positiva/negativa unificadas num único
//         `ds_add_u32`, eliminando divergência intra-wave entre logits positivos e negativos) ou na L2 global (raro),
//         sinalizando `nao_finito_loc = 1u` para qualquer `NaN` ou `+Inf` (`ord == kOrdBf16Nan || ord >= kOrdBf16PosInf`).
__device__ __forceinline__ void acumular_ord_hist_lds_ou_l2(
    uint32_t ord,
    uint32_t* __restrict__ lds_hist,
    uint32_t* __restrict__ hist,
    uint32_t& nao_finito_loc
) {
    const uint32_t off_pos = ord - kOrdPosIni;
    const uint32_t off_neg = ord - kOrdNegIni;
    const bool em_pos = (off_pos < kTamJanelaLds);
    const bool em_neg = (off_neg < kTamJanelaLds);
    if (ord == kOrdBf16Nan || ord >= kOrdBf16PosInf) {
        nao_finito_loc = 1u;
    } else if (em_pos || em_neg) {
        const uint32_t idx_lds = em_pos ? off_pos : (kTamJanelaLds + off_neg);
        atomicAdd(&lds_hist[idx_lds], 1u);
    } else {
        atomicAdd(&hist[ord], 1u);
    }
}

// @llmdoc Desempacota 8 logits BF16 de um load `uint4` (128-bit) e acumula no histograma duplo em LDS / L2.
//         Laço compacto de 4 palavras (2 BF16/iter) preserva `sgpr_spill = 0` e `vgpr <= 66`.
__device__ __forceinline__ void processar_u4_hist_lds(
    uint4 pack,
    uint32_t* __restrict__ lds_hist,
    uint32_t* __restrict__ hist,
    uint32_t& nao_finito_loc
) {
    #pragma unroll 1
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t w = (p == 0u) ? pack.x : ((p == 1u) ? pack.y : ((p == 2u) ? pack.z : pack.w));
        acumular_ord_hist_lds_ou_l2(bf16_para_ord_seguro(uint16_t(w & 0xFFFFu)), lds_hist, hist, nao_finito_loc);
        acumular_ord_hist_lds_ou_l2(bf16_para_ord_seguro(uint16_t(w >> 16)),      lds_hist, hist, nao_finito_loc);
    }
}

// @llmdoc Máscara de 8 bits (100% branchless) indicando quais dos 8 BF16 em `pack` casam exatamente com `ord_win`
//         (e `v != dk_excluir`), em ordem estritamente crescente `j = 0..7` (bit `j` corresponde ao índice `v_base + j`).
__device__ __forceinline__ uint32_t mascara_match_u4_ord_win(
    uint4 pack,
    uint32_t v_base,
    int32_t dk_excluir,
    uint16_t bits_win,
    uint16_t mask_zero
) {
    const uint32_t bw = uint32_t(bits_win);
    const uint32_t mz = uint32_t(mask_zero);
    const uint32_t m0 = uint32_t(int32_t(v_base + 0u) != dk_excluir && ((pack.x & 0xFFFFu) & mz) == bw);
    const uint32_t m1 = uint32_t(int32_t(v_base + 1u) != dk_excluir && ((pack.x >> 16)     & mz) == bw);
    const uint32_t m2 = uint32_t(int32_t(v_base + 2u) != dk_excluir && ((pack.y & 0xFFFFu) & mz) == bw);
    const uint32_t m3 = uint32_t(int32_t(v_base + 3u) != dk_excluir && ((pack.y >> 16)     & mz) == bw);
    const uint32_t m4 = uint32_t(int32_t(v_base + 4u) != dk_excluir && ((pack.z & 0xFFFFu) & mz) == bw);
    const uint32_t m5 = uint32_t(int32_t(v_base + 5u) != dk_excluir && ((pack.z >> 16)     & mz) == bw);
    const uint32_t m6 = uint32_t(int32_t(v_base + 6u) != dk_excluir && ((pack.w & 0xFFFFu) & mz) == bw);
    const uint32_t m7 = uint32_t(int32_t(v_base + 7u) != dk_excluir && ((pack.w >> 16)     & mz) == bw);
    return m0 | (m1 << 1) | (m2 << 2) | (m3 << 3) | (m4 << 4) | (m5 << 5) | (m6 << 6) | (m7 << 7);
}

// @llmdoc Retorna o índice `j in [0, 7]` do `alvo_local`-ésimo bit ligado (0-indexed, ordem crescente) em `mask8`.
__device__ __forceinline__ uint32_t selecionar_indice_bit_mask8(uint32_t mask8, uint32_t alvo_local) {
    uint32_t m = mask8;
    while (alvo_local > 0u) {
        m &= (m - 1u);
        --alvo_local;
    }
    return uint32_t(__ffs(int(m)) - 1);
}

// @llmdoc Inversa exata de `bf16_para_ord_seguro`: reconstrói o `float` exato representado pelo código `ord in [0, 65535]`.
__device__ __forceinline__ float ord_para_f32(uint32_t ord) {
    const uint16_t bits = (ord & 0x8000u) ? uint16_t(ord ^ 0x8000u) : uint16_t(~ord);
    return bf16_para_f32(bits);
}

// @llmdoc Misturador SplitMix64 (stateless, 100% CUDAGraph-safe) para gerar uniformes independentes de 53 bits.
__device__ __forceinline__ uint64_t splitmix64_amostra(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// @llmdoc Converte `uint64_t` uniforme em `double` uniforme de 53 bits em `[0.0, 1.0)`.
__device__ __forceinline__ double u64_para_uniform01_f64(uint64_t r) {
    return double(r >> 11) * (1.0 / 9007199254740992.0);
}

// @llmdoc Peso exponencial não-normalizado `exp((z - max_z) * inv_temp)` em FP64 com tratamento seguro de `+Inf`/`-Inf`.
__device__ __forceinline__ double calcular_peso_softmax_f64(float z, float max_z, float inv_temp) {
    if (isinf(max_z) && max_z > 0.0f) {
        return (isinf(z) && z > 0.0f) ? 1.0 : 0.0;
    }
    if (!isfinite(z) || !isfinite(max_z)) {
        return 0.0;
    }
    const double arg = double(z - max_z) * double(inv_temp);
    if (arg >= 0.0) return 1.0;
    if (arg < -700.0) return 0.0;
    return exp(arg);
}

// @llmdoc Testa filtro `min_p` preservando sempre o máximo global (`z >= max_z`).
__device__ __forceinline__ bool passa_min_p_f64(double w, float z, float max_z, float min_p) {
    if (min_p <= 0.0f) return true;
    if (z >= max_z) return true;
    return w >= double(min_p);
}

// 9g0. `lm_head` BF16 MFMA `16×16×16` para `1 <= L <= 4` (`Grid = n_blks <= 304`, `Block = 1024`, `Occ=1`, 0 spill):
//      Carrega `mixed[0..L-1, 0..2559]` 1 única vez em `lds_x[4][640]` (`20 KiB`, XOR swizzle), executa 16 waves
//      100% independentes (apenas 2 barreiras totais!) com ping-pong `carregar_k128` (`4× carregar_u4_nt`) contínuo
//      entre tiles, epílogo vetorizado `global_store_dwordx4` via `lds_w[wave]` e redução `fmaxf` sem NaN.
// @llmdoc Ciclo 9B: `lm_head` BF16 `1 <= L <= 4` (`B = 1`) com `lds_x` residente, 2 barreiras totais e store `uint4`.
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_logits_mfma_l4_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    uint16_t* __restrict__ logits_out_bf16,
    float* __restrict__ max_vals_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_x[4][640];      // 20.480 B (K = 2560 BF16 residente, XOR swizzle)
    __shared__ uint64_t lds_w[16][16][16];  // 32.768 B (2 KiB privado/wave, 0 conflito)
    __shared__ float lds_red_v[16][4];      // 256 B -> total 53.504 B <= 64 KiB

    {
        const uint32_t l = tid >> 8;       // 0..3
        const uint32_t x_u4 = tid & 255u;  // 0..255 (primeiros 2048 BF16)
        const uint4 rx0 = (l < L)
            ? reinterpret_cast<const uint4*>(mixed + uint64_t(l) * kOculto)[x_u4]
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t c0 = x_u4 * 2u;
        lds_x[l][c0 ^ l] = uint64_t(rx0.x) | (uint64_t(rx0.y) << 32);
        lds_x[l][(c0 + 1u) ^ l] = uint64_t(rx0.z) | (uint64_t(rx0.w) << 32);
        if (x_u4 < 64u) {
            const uint32_t x_u4_hi = 256u + x_u4;  // últimos 512 BF16 (2048..2559)
            const uint4 rx1 = (l < L)
                ? reinterpret_cast<const uint4*>(mixed + uint64_t(l) * kOculto)[x_u4_hi]
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t c1 = x_u4_hi * 2u;
            lds_x[l][c1 ^ l] = uint64_t(rx1.x) | (uint64_t(rx1.y) << 32);
            lds_x[l][(c1 + 1u) ^ l] = uint64_t(rx1.z) | (uint64_t(rx1.w) << 32);
        }
    }
    __syncthreads();

    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    const uint32_t n_tiles_tot = (V + 15u) >> 4;
    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles_tot) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles_tot) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;

    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t wc0 = w_c_u4 * 2u;
    const uint32_t wc1 = wc0 + 1u;
    const uint32_t a_row = off16 & 3u;
    const bool alinhado_u4 = ((reinterpret_cast<uintptr_t>(logits_out_bf16) & 15u) == 0u) && ((V & 7u) == 0u);

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[4]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 3) + w_c_u4;
        const uint4* p0 = reinterpret_cast<const uint4*>(w_lm + uint64_t(safe_v0) * kOculto) + u4_off;
        const uint4* p1 = reinterpret_cast<const uint4*>(w_lm + uint64_t(safe_v1) * kOculto) + u4_off;
        dst[0] = carregar_u4_nt(p0);
        dst[1] = carregar_u4_nt(p1);
        dst[2] = carregar_u4_nt(p0 + 8u);
        dst[3] = carregar_u4_nt(p1 + 8u);
    };

    auto executar_sub64 = [&](const uint4& w0, const uint4& w1, uint32_t k_sub_u64, F32x4& acc) {
        lds_w[wave][r0][wc0 ^ r0] = uint64_t(w0.x) | (uint64_t(w0.y) << 32);
        lds_w[wave][r0][wc1 ^ r0] = uint64_t(w0.z) | (uint64_t(w0.w) << 32);
        lds_w[wave][r1][wc0 ^ r1] = uint64_t(w1.x) | (uint64_t(w1.y) << 32);
        lds_w[wave][r1][wc1 ^ r1] = uint64_t(w1.z) | (uint64_t(w1.w) << 32);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = k_sub_u64 + col_w;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds_w[wave][off16][col_w ^ off16]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[a_row][col_x ^ a_row]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    if (w_tile_ini < w_tile_fim) {
        uint4 w_a[4];
        uint4 w_b[4];
        carregar_k128(w_tile_ini, 0u, w_a);

        #pragma unroll 1
        for (uint32_t tile_id = w_tile_ini; tile_id < w_tile_fim; ++tile_id) {
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t kt = 0u; kt < 18u; kt += 2u) {
                carregar_k128(tile_id, (kt + 1u) * 128u, w_b);
                executar_sub64(w_a[0], w_a[1], kt * 32u, acc);
                executar_sub64(w_a[2], w_a[3], kt * 32u + 16u, acc);

                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_sub64(w_b[0], w_b[1], (kt + 1u) * 32u, acc);
                executar_sub64(w_b[2], w_b[3], (kt + 1u) * 32u + 16u, acc);
            }

            carregar_k128(tile_id, 19u * 128u, w_b);
            executar_sub64(w_a[0], w_a[1], 18u * 32u, acc);
            executar_sub64(w_a[2], w_a[3], 18u * 32u + 16u, acc);

            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_sub64(w_b[0], w_b[1], 19u * 32u, acc);
            executar_sub64(w_b[2], w_b[3], 19u * 32u + 16u, acc);

            const uint32_t v_tile_base = tile_id * 16u;
            if (alinhado_u4 && (v_tile_base + 16u <= V)) {
                uint16_t* lds_t4 = reinterpret_cast<uint16_t*>(&lds_w[wave][0][0]);
                if (grupo == 0u) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        if (reg < L) {
                            uint16_t bits = f32_para_bf16_rne(acc[reg]);
                            if (bits == 0x8000u) bits = 0x0000u;
                            lds_t4[reg * 16u + off16] = bits;
                            const float val = bf16_para_f32(bits);
                            if (!isnan(val)) {
                                best_v[reg] = fmaxf(best_v[reg], val);
                            }
                        }
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                if (lane < 8u) {
                    const uint32_t st_l = lane >> 1;
                    const uint32_t st_h = lane & 1u;
                    if (st_l < L) {
                        const uint4 out4 = reinterpret_cast<const uint4*>(lds_t4 + st_l * 16u)[st_h];
                        reinterpret_cast<uint4*>(
                            logits_out_bf16 + uint64_t(st_l) * uint64_t(V) + uint64_t(v_tile_base + st_h * 8u)
                        )[0] = out4;
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
            } else if (grupo == 0u) {
                const uint32_t v_id = v_tile_base + off16;
                if (v_id < V) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        if (reg < L) {
                            uint16_t bits = f32_para_bf16_rne(acc[reg]);
                            if (bits == 0x8000u) bits = 0x0000u;
                            logits_out_bf16[uint64_t(reg) * uint64_t(V) + uint64_t(v_id)] = bits;
                            const float val = bf16_para_f32(bits);
                            if (!isnan(val)) {
                                best_v[reg] = fmaxf(best_v[reg], val);
                            }
                        }
                    }
                }
            }
        }
    }

    if (grupo == 0u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            if (reg < L) {
                const float bv = reduzir_max_subwave16_fmax(best_v[reg]);
                if (off16 == 0u) {
                    lds_red_v[wave][reg] = bv;
                }
            }
        }
    }
    __syncthreads();

    if (tid < L) {
        float mv = lds_red_v[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            mv = fmaxf(mv, lds_red_v[w][tid]);
        }
        max_vals_out[uint64_t(tid) * n_blks + bid] = mv;
    }
}

// 9g. `lm_head` BF16 MFMA `16×16×16` (`1 <= L <= 32`, `M_TILES in {1, 2}`, `Grid = n_blks <= 304`, `Block = 1024`,
//     `Occ=1`, 0 spill): lê `w_lm` BF16 1 única vez com `carregar_u4_nt`, grava `logits_out_bf16[l, v]` coalescido
//     em L2/MALL (`1,99 MiB` em `B=1`, `7,95 MiB` em `B=4`, `15,89 MiB` em `B=8`) e reduz o máximo BF16 por CTA em
//     `max_vals_out[l, bid]`. Substitui `poda2 + F.linear` no Mega-Grafo `temp > 0` (`B = 1..8`).
template <uint32_t M_TILES>
__global__ __launch_bounds__(1024, 1) void kernel_fn_lm_head_logits_mfma_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    uint16_t* __restrict__ logits_out_bf16,
    float* __restrict__ max_vals_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_blks
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES deve ser 1 (L<=16) ou 2 (L<=32)");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t X_U64_STRIDE = 33u;  // 128 / 4 = 32 + 1 pad
    constexpr uint32_t W_U64_STRIDE = 17u;  // 64 / 4 = 16 + 1 pad
    constexpr uint32_t GRP_NT = (M_TILES == 1u) ? 4u : 2u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_x[2][L_MAX][X_U64_STRIDE];
    __shared__ union {
        uint64_t w[16][16][W_U64_STRIDE];
        float red_v[16][L_MAX];
    } lds;

    float best_v[M_TILES][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            best_v[mt][reg] = -INFINITY;
        }
    }

    const uint32_t n_tiles_tot = (V + 15u) >> 4;
    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles_tot) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles_tot) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + 15u) >> 4;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;

    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;  // 0..7
    const uint32_t w_c_u4 = lane & 7u;   // 0..7

    auto carregar_tile_w64 = [&](uint32_t tile_id, uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t v_tile_base = tile_id * 16u;
        #pragma unroll
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            const uint32_t v_row = v_tile_base + ri * 8u + w_r_sub;
            dst[ri] = (tile_id < w_tile_fim && v_row < V)
                ? carregar_u4_nt(reinterpret_cast<const uint4*>(w_lm + uint64_t(v_row) * kOculto + k_off) + w_c_u4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto carregar_lds_x = [&](uint32_t buf_idx, uint32_t k_base) {
        if (tid < L_MAX * 16u) {
            const uint32_t l = tid >> 4;
            const uint32_t x_col_u4 = tid & 15u;
            if (l < L) {
                const uint4 rx = reinterpret_cast<const uint4*>(
                    mixed + uint64_t(l) * kOculto + k_base
                )[x_col_u4];
                lds_x[buf_idx][l][x_col_u4 * 2u + 0u] = uint64_t(rx.x) | (uint64_t(rx.y) << 32);
                lds_x[buf_idx][l][x_col_u4 * 2u + 1u] = uint64_t(rx.z) | (uint64_t(rx.w) << 32);
            } else {
                lds_x[buf_idx][l][x_col_u4 * 2u + 0u] = 0ULL;
                lds_x[buf_idx][l][x_col_u4 * 2u + 1u] = 0ULL;
            }
        }
    };

    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT][M_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                acc[nt][mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;

        uint4 reg_w[2];
        carregar_lds_x(0u, 0u);
        carregar_tile_w64(tile_grp_base, 0u, reg_w);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < 20u; ++kt) {
            const uint32_t cur_x = kt & 1u;
            const uint32_t nxt_x = cur_x ^ 1u;
            const uint32_t k_base = kt * 128u;
            if (kt + 1u < 20u) {
                carregar_lds_x(nxt_x, k_base + 128u);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                #pragma unroll
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    #pragma unroll
                    for (uint32_t ri = 0u; ri < 2u; ++ri) {
                        const uint32_t r_loc = ri * 8u + w_r_sub;
                        lds.w[wave][r_loc][w_c_u4 * 2u + 0u] = uint64_t(reg_w[ri].x) | (uint64_t(reg_w[ri].y) << 32);
                        lds.w[wave][r_loc][w_c_u4 * 2u + 1u] = uint64_t(reg_w[ri].z) | (uint64_t(reg_w[ri].w) << 32);
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();

                    if (kh == 0u) {
                        carregar_tile_w64(tile_grp_base + nt, k_base + 64u, reg_w);
                    } else if (nt + 1u < GRP_NT) {
                        carregar_tile_w64(tile_grp_base + nt + 1u, k_base, reg_w);
                    } else if (kt + 1u < 20u) {
                        carregar_tile_w64(tile_grp_base, k_base + 128u, reg_w);
                    }

                    #pragma unroll
                    for (uint32_t mk = 0u; mk < 4u; ++mk) {
                        const uint32_t w_col = (mk << 2) + grupo;
                        const uint32_t x_col = (kh << 4) + w_col;
                        const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w[wave][off16][w_col]);
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[cur_x][(mt << 4) + off16][x_col]);
                            acc[nt][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[nt][mt], 0, 0, 0);
                        }
                    }
                    if (!(nt + 1u == GRP_NT && kh == 1u)) {
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        __builtin_amdgcn_wave_barrier();
                    }
                }
            }
            if (kt + 1u < 20u) __syncthreads();
        }

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t tile_id = tile_grp_base + nt;
            const uint32_t v_id = tile_id * 16u + off16;
            if (tile_id < w_tile_fim && v_id < V) {
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                        if (l < L) {
                            uint16_t bits = f32_para_bf16_rne(acc[nt][mt][reg]);
                            if (bits == 0x8000u) bits = 0x0000u;
                            logits_out_bf16[uint64_t(l) * uint64_t(V) + uint64_t(v_id)] = bits;
                            const float val = bf16_para_f32(bits);
                            if (!isnan(val)) {
                                best_v[mt][reg] = fmaxf(best_v[mt][reg], val);
                            }
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            if (l < L) {
                const float bv = reduzir_max_subwave16_fmax(best_v[mt][reg]);
                if (off16 == 0u) {
                    lds.red_v[wave][l] = bv;
                }
            }
        }
    }
    __syncthreads();

    if (tid < L) {
        float mv = lds.red_v[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            mv = fmaxf(mv, lds.red_v[w][tid]);
        }
        max_vals_out[uint64_t(tid) * n_blks + bid] = mv;
    }
}

// @llmdoc Prefix-max inclusivo exato em FP64 sobre 1024 threads (`0 ds_bpermute`): garante monotonicidade
//         bit-exata IEEE-754 `lds_w[0] <= lds_w[1] <= ... <= lds_w[1023]` sem inversões de ULP.
__device__ __forceinline__ void prefix_max_inclusivo_cta1024_f64(
    double* lds_w,
    double* lds_wave_w,
    double val,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane
) {
    __syncthreads();
    lds_w[tid] = val;
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double v = (lane >= d) ? fmax(lds_w[tid], lds_w[tid - d]) : lds_w[tid];
        __builtin_amdgcn_wave_barrier();
        lds_w[tid] = v;
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 63u) lds_wave_w[wave] = lds_w[tid];
    __syncthreads();

    if (tid == 0u) {
        double mx = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const double mw = lds_wave_w[w];
            lds_wave_w[w] = mx;
            mx = fmax(mx, mw);
        }
    }
    __syncthreads();

    lds_w[tid] = fmax(lds_w[tid], lds_wave_w[wave]);
    __syncthreads();
}

// @llmdoc Converte limiar `z_val` FP32 para código ordinal BF16 seguro (nunca `NaN`/`+Inf`), para o fast-path `top_k`.
__device__ __forceinline__ uint32_t z_cut_para_ord(float z_val) {
    if (!isfinite(z_val)) {
        return (z_val < 0.0f) ? 0u : (kOrdBf16PosInf - 1u);
    }
    const uint32_t ord = bf16_para_ord_seguro(f32_para_bf16_rne(z_val));
    return (ord >= kOrdBf16PosInf) ? (kOrdBf16PosInf - 1u) : ord;
}

// @llmdoc Ordenação bitônica paralela descendente em 1 wave (`tid < 64`, 0 `__syncthreads()`, 0 `ds_bpermute`, `P in {64,128}`).
__device__ __forceinline__ void ordenar_cand_bitonico_desc_wave64(
    uint64_t* __restrict__ cand,
    uint32_t n_cand,
    uint32_t lane
) {
    const uint32_t P = (n_cand <= 64u) ? 64u : 128u;
    if (lane < P && lane >= n_cand) cand[lane] = 0ULL;
    if ((lane + 64u) < P && (lane + 64u) >= n_cand) cand[lane + 64u] = 0ULL;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const uint32_t half_P = P >> 1;
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (lane < half_P) {
                const uint32_t low_mask = j - 1u;
                const uint32_t ix = ((lane & ~low_mask) << 1) | (lane & low_mask);
                const uint32_t iy = ix | j;
                const uint64_t a = cand[ix];
                const uint64_t b = cand[iy];
                const bool desc = ((ix & k) == 0u);
                if (desc ? (a < b) : (a > b)) {
                    cand[ix] = b;
                    cand[iy] = a;
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
        }
    }
}

// @llmdoc Ordenação bitônica paralela descendente in-place em LDS (`0 ds_bpermute`, `P in {128..2048}`) por `(ord DESC, v ASC)`.
__device__ __forceinline__ void ordenar_cand_bitonico_desc_cta1024(
    uint64_t* __restrict__ cand,
    uint32_t n_cand,
    uint32_t tid
) {
    uint32_t P = 64u;
    while (P < n_cand && P < 2048u) P <<= 1;
    if (tid < P && tid >= n_cand) cand[tid] = 0ULL;
    if ((tid + 1024u) < P && (tid + 1024u) >= n_cand) cand[tid + 1024u] = 0ULL;
    __syncthreads();

    const uint32_t half_P = P >> 1;
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < half_P) {
                const uint32_t low_mask = j - 1u;
                const uint32_t ix = ((tid & ~low_mask) << 1) | (tid & low_mask);
                const uint32_t iy = ix | j;
                const uint64_t a = cand[ix];
                const uint64_t b = cand[iy];
                const bool desc = ((ix & k) == 0u);
                if (desc ? (a < b) : (a > b)) {
                    cand[ix] = b;
                    cand[iy] = a;
                }
            }
            __syncthreads();
        }
    }
}

// @llmdoc Núcleo compartilhado de amostragem + verificação especulativa Leviathan `δ = 0` por linha (`Block = 1024`,
//         `~20,5 KiB` LDS `<= 32 KiB`, `0` spill, `0 ds_bpermute`): para `0 < top_k <= 256` usa o K3 fast-path em LDS
//         (`USA_PREFILTRO=true` consome os candidatos/bandas pré-filtrados em L2 pelos `8` shards em `B >= 2`, com 0
//         varredura HBM3 no caminho quente e 0 varredura de 7 bandas em miss), preservando 100% de paridade bit-exata e D-R32-1.
constexpr uint32_t kFnLevShards = 8u;
constexpr uint32_t kFnLevShardCap = 512u;

template <bool USA_PREFILTRO = false>
__device__ __forceinline__ void executar_linha_leviathan_ou_greedy_cta1024(
    const uint16_t* __restrict__ row_logits,
    const float* __restrict__ row_max_blks,
    uint32_t* __restrict__ hist,
    const int32_t* __restrict__ ids_target_req,
    const uint32_t* __restrict__ params_req_u32,
    uint32_t flag_vaga,
    int32_t* __restrict__ sc_req_i32,
    uint32_t l,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;

    alignas(16) __shared__ union {
        uint32_t hist[5120];
        double w[1024];
        struct {
            uint64_t cand[2048];
            double w_topk[256];
        } k3;
        struct {
            uint32_t ord[1024];
            int32_t vid[1024];
        } g;
    } lds;
    __shared__ double lds_wave_w[16];
    __shared__ uint32_t lds_wave_c[2][16];
    __shared__ float lds_max_w[16];
    __shared__ struct {
        float max_z;
        uint32_t nao_finito_tot;
        uint32_t cand_cnt;
        uint32_t c_tot;
        double w_tot;
        uint32_t ord_lim_km;
        uint32_t qtd_lim_km;
        double w_pos_km;
        uint32_t ord_corte;
        uint32_t qtd_corte;
        double w_final;
        uint32_t cnt_antes_dk;
        uint32_t precisa_amostrar;
        double u_samp;
        double u_tie;
        int32_t dk_excluir;
        uint32_t ord_dk_excluir;
        double w_dk;
        double w_res_exato;
        uint32_t ord_win;
        uint32_t rank_win;
    } st;

    if (flag_vaga == kFlagVagaDummy) {
        return;
    }

    // Inicializa sentinela fail-loud antes de qualquer ramo (garante `-1` em replay de HIP Graph se 4b não casar).
    if (tid == 0u) {
        sc_req_i32[l] = -1;
        sc_req_i32[4u + l] = -1;
    }

    if (flag_vaga == kFlagVagaGreedy) {
        // Caminho greedy para vagas `temp == 0` em lotes mistos: 1 passada coalescida `uint4` (8 BF16/load), 0 histograma,
        // paridade exata com `eh_melhor_topk_f32` / `torch.argmax` (`NaN=0xFFFFFFFF > +Inf=0xFF80 > finitos > -Inf`, menor `v`).
        uint32_t best_ord = 0u;
        int32_t best_vid = -1;
        auto testar_greedy = [&](uint16_t bits, uint32_t v) {
            const uint32_t ord = bf16_para_ord_seguro(bits);
            if (best_vid < 0 || ord > best_ord || (ord == best_ord && int32_t(v) < best_vid)) {
                best_ord = ord;
                best_vid = int32_t(v);
            }
        };
        if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
            const uint32_t n_u4 = V >> 3;
            const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
            for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                const uint4 p = row_u4[idx];
                const uint32_t v0 = idx << 3;
                testar_greedy(uint16_t(p.x & 0xFFFFu), v0 + 0u);
                testar_greedy(uint16_t(p.x >> 16),      v0 + 1u);
                testar_greedy(uint16_t(p.y & 0xFFFFu), v0 + 2u);
                testar_greedy(uint16_t(p.y >> 16),      v0 + 3u);
                testar_greedy(uint16_t(p.z & 0xFFFFu), v0 + 4u);
                testar_greedy(uint16_t(p.z >> 16),      v0 + 5u);
                testar_greedy(uint16_t(p.w & 0xFFFFu), v0 + 6u);
                testar_greedy(uint16_t(p.w >> 16),      v0 + 7u);
            }
            const uint32_t tail_v = (n_u4 << 3) + tid;
            if (tail_v < V) {
                testar_greedy(row_logits[tail_v], tail_v);
            }
        } else {
            for (uint32_t v = tid; v < V; v += 1024u) {
                testar_greedy(row_logits[v], v);
            }
        }
        lds.g.ord[tid] = best_ord;
        lds.g.vid[tid] = best_vid;
        __syncthreads();

        #pragma unroll
        for (uint32_t d = 32u; d >= 1u; d >>= 1) {
            if (lane < d) {
                const uint32_t o2 = lds.g.ord[tid + d];
                const int32_t v2 = lds.g.vid[tid + d];
                const uint32_t o1 = lds.g.ord[tid];
                const int32_t v1 = lds.g.vid[tid];
                if (v2 >= 0 && (v1 < 0 || o2 > o1 || (o2 == o1 && v2 < v1))) {
                    lds.g.ord[tid] = o2;
                    lds.g.vid[tid] = v2;
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t win_ord = 0u;
            int32_t win_vid = -1;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t ow = lds.g.ord[w * 64u];
                const int32_t vw = lds.g.vid[w * 64u];
                if (vw >= 0 && (win_vid < 0 || ow > win_ord || (ow == win_ord && vw < win_vid))) {
                    win_ord = ow;
                    win_vid = vw;
                }
            }
            if (win_vid < 0 || win_ord == 0xFFFFFFFFu) {
                sc_req_i32[l] = -1;
                sc_req_i32[4u + l] = -1;
            } else {
                const int32_t dk = (l < 3u) ? ids_target_req[l + 1u] : -1;
                sc_req_i32[l] = win_vid;
                sc_req_i32[4u + l] = (l < 3u && dk == win_vid) ? 1 : 0;
            }
        }
        return;
    }

    if (flag_vaga != kFlagVagaTemp) {
        if (tid == 0u) {
            sc_req_i32[l] = -1;
            sc_req_i32[4u + l] = -1;
        }
        return;
    }

    const float inv_temp = __uint_as_float(params_req_u32[0]);
    const float top_p = __uint_as_float(params_req_u32[1]);
    const float min_p = __uint_as_float(params_req_u32[2]);
    const uint32_t top_k_raw = params_req_u32[3];
    const uint32_t top_k = (top_k_raw >= V) ? 0u : top_k_raw;

    if (!isfinite(inv_temp) || !(inv_temp > 0.0f) ||
        !isfinite(top_p) || !(top_p > 0.0f) || top_p > 1.0f ||
        !isfinite(min_p) || min_p < 0.0f || min_p >= 1.0f) {
        if (tid == 0u) {
            sc_req_i32[l] = -1;
            sc_req_i32[4u + l] = -1;
        }
        return;
    }

    // 0a. Reduz `max_z` antes de decidir entre fast-path `top_k` em LDS e histograma completo.
    float mv_loc = -INFINITY;
    for (uint32_t b = tid; b < n_blks; b += 1024u) {
        const float vv = row_max_blks[b];
        if (!isnan(vv)) mv_loc = fmaxf(mv_loc, vv);
    }
    mv_loc = reduzir_max_wave64_fmax(mv_loc);
    if (lane == 0u) lds_max_w[wave] = mv_loc;
    __syncthreads();

    if (tid == 0u) {
        float mz = lds_max_w[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            mz = fmaxf(mz, lds_max_w[w]);
        }
        st.max_z = mz;
        st.nao_finito_tot = 0u;
        st.cand_cnt = 0u;
    }
    __syncthreads();

    const float max_z = st.max_z;
    if (!isfinite(max_z)) {
        if (tid == 0u) {
            sc_req_i32[l] = -1;
            sc_req_i32[4u + l] = -1;
        }
        return;
    }

    // 0b. K3-v4 Fast-path `top_k` exato (`0 < top_k <= 256`, δ = 0, 0 escrita/leitura em `hist[]` global, 0 Passada 4b):
    //     Passada 1 ultra-enxuta (0 contadores extras, ~44 µs): usa corte adaptativo calibrado nas 48 linhas reais de
    //     Flash-Next (`max_z in [18.75..26.12]`, `z_20 in [7.72..14.94]`; `z_cap = 7.5f` quando `max_z > 17.0f`)
    //     aproveitando `cand[2048]` em LDS e validação D-R32-1 completa em todos os `V` logits. Apenas no caso raro de
    //     erro (`n_cand < top_k || n_cand > 2048`), executa 1 varredura L2 com 7 bandas relativas `{1.0..26.0}` + bisseção
    //     antes de cair no histograma completo.
    if (top_k > 0u && top_k <= 256u) {
        const float z_rel = max_z - 9.5f;
        const float z_cap = (max_z > 17.0f) ? fmaxf(max_z - 24.0f, 7.5f) : z_rel;
        const uint32_t ord_cut = z_cut_para_ord(fminf(z_rel, z_cap));

        uint32_t n_cand = 0u;
        bool tem_bandas_pref = false;
        uint32_t tb_pref[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if constexpr (USA_PREFILTRO) {
            const uint32_t* const q_scr = hist;
            const uint64_t* const q_cands = reinterpret_cast<const uint64_t*>(q_scr + 128u);
            __shared__ uint32_t s_pf_cnt[8];
            __shared__ uint32_t s_pf_off[8];
            __shared__ uint32_t s_pf_tb[7];
            __shared__ uint32_t s_pf_meta[3];
            if (tid < 8u) s_pf_cnt[tid] = q_scr[tid];
            if (tid == 0u) {
                uint32_t nf_tot = 0u;
                uint32_t ov_flag = 0u;
                uint32_t acc = 0u;
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    nf_tot += q_scr[8u + s];
                    const uint32_t c_s = q_scr[s];
                    s_pf_off[s] = acc;
                    if (c_s == 0xFFFFFFFFu) {
                        ov_flag = 1u;
                    } else {
                        acc += c_s;
                    }
                }
                #pragma unroll
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    uint32_t b_sum = 0u;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) b_sum += q_scr[16u + s * 7u + bi];
                    s_pf_tb[bi] = b_sum;
                }
                s_pf_meta[0] = nf_tot;
                s_pf_meta[1] = ov_flag;
                s_pf_meta[2] = acc;
                st.cand_cnt = 0u;
            }
            __syncthreads();

            if (s_pf_meta[0] > 0u) {
                if (tid == 0u) {
                    sc_req_i32[l] = -1;
                    sc_req_i32[4u + l] = -1;
                }
                return;
            }
            tem_bandas_pref = true;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 7u; ++bi) tb_pref[bi] = s_pf_tb[bi];

            const uint32_t ov_pf = s_pf_meta[1];
            const uint32_t tot_pf = s_pf_meta[2];
            if (ov_pf == 0u && tot_pf >= top_k && tot_pf <= 2048u) {
                for (uint32_t idx_c = tid; idx_c < tot_pf; idx_c += 1024u) {
                    uint32_t s_hit = 0u;
                    #pragma unroll
                    for (uint32_t s = 1u; s < 8u; ++s) {
                        if (idx_c >= s_pf_off[s]) s_hit = s;
                    }
                    const uint32_t loc = idx_c - s_pf_off[s_hit];
                    lds.k3.cand[idx_c] = q_cands[uint64_t(s_hit) * kFnLevShardCap + loc];
                }
                __syncthreads();
                n_cand = tot_pf;
            } else if (ov_pf == 0u && tot_pf > 2048u) {
                const uint32_t ob_p[7] = {
                    z_cut_para_ord(max_z - 1.0f), z_cut_para_ord(max_z - 2.5f),
                    z_cut_para_ord(max_z - 4.5f), z_cut_para_ord(max_z - 7.0f),
                    z_cut_para_ord(max_z - 11.0f), z_cut_para_ord(max_z - 17.0f),
                    z_cut_para_ord(max_z - 26.0f),
                };
                uint32_t ord_ref = kOrdBf16Nan;
                #pragma unroll
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    if (tb_pref[bi] >= top_k && tb_pref[bi] <= 2048u && ob_p[bi] >= ord_cut) {
                        ord_ref = ob_p[bi];
                        break;
                    }
                }
                if (ord_ref != kOrdBf16Nan) {
                    for (uint32_t idx_c = tid; idx_c < tot_pf; idx_c += 1024u) {
                        uint32_t s_hit = 0u;
                        #pragma unroll
                        for (uint32_t s = 1u; s < 8u; ++s) {
                            if (idx_c >= s_pf_off[s]) s_hit = s;
                        }
                        const uint32_t loc = idx_c - s_pf_off[s_hit];
                        const uint64_t pair = q_cands[uint64_t(s_hit) * kFnLevShardCap + loc];
                        if (uint32_t(pair >> 32) >= ord_ref) {
                            const uint32_t pos = atomicAdd(&st.cand_cnt, 1u);
                            if (pos < 2048u) lds.k3.cand[pos] = pair;
                        }
                    }
                    __syncthreads();
                    n_cand = st.cand_cnt;
                } else {
                    n_cand = 2049u;
                }
            } else {
                n_cand = (ov_pf != 0u) ? 2049u : tot_pf;
            }
        } else {
            uint32_t nao_finito_k3 = 0u;
            uint32_t overflow_k3 = 0u;
            uint32_t my_hits = 0u;

            auto inspecionar_k3 = [&](uint16_t bits, uint32_t v) {
                const uint32_t ord = bf16_para_ord_seguro(bits);
                if (ord >= ord_cut) {
                    if (ord >= kOrdBf16PosInf) {
                        nao_finito_k3 = 1u;
                    } else if (my_hits < 64u) {
                        ++my_hits;
                        const uint32_t pos = atomicAdd(&st.cand_cnt, 1u);
                        if (pos < 2048u) {
                            lds.k3.cand[pos] = (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - v);
                        }
                    } else {
                        overflow_k3 = 1u;
                    }
                }
            };

            if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
                const uint32_t n_u4 = V >> 3;
                const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
                for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                    const uint4 p = row_u4[idx];
                    const uint32_t v0 = idx << 3;
                    inspecionar_k3(uint16_t(p.x & 0xFFFFu), v0 + 0u);
                    inspecionar_k3(uint16_t(p.x >> 16),      v0 + 1u);
                    inspecionar_k3(uint16_t(p.y & 0xFFFFu), v0 + 2u);
                    inspecionar_k3(uint16_t(p.y >> 16),      v0 + 3u);
                    inspecionar_k3(uint16_t(p.z & 0xFFFFu), v0 + 4u);
                    inspecionar_k3(uint16_t(p.z >> 16),      v0 + 5u);
                    inspecionar_k3(uint16_t(p.w & 0xFFFFu), v0 + 6u);
                    inspecionar_k3(uint16_t(p.w >> 16),      v0 + 7u);
                }
                const uint32_t tail_v = (n_u4 << 3) + tid;
                if (tail_v < V) {
                    inspecionar_k3(row_logits[tail_v], tail_v);
                }
            } else {
                for (uint32_t v = tid; v < V; v += 1024u) {
                    inspecionar_k3(row_logits[v], v);
                }
            }

            const uint32_t nf_w_k3 = varredura_inclusiva_wave64_u32(nao_finito_k3, lane);
            const uint32_t ov_w_k3 = varredura_inclusiva_wave64_u32(overflow_k3, lane);
            if (lane == 63u) {
                lds_wave_c[0][wave] = nf_w_k3;
                lds_wave_c[1][wave] = ov_w_k3;
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t nf_tot = 0u;
                uint32_t ov_tot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    nf_tot += lds_wave_c[0][w];
                    ov_tot += lds_wave_c[1][w];
                }
                st.nao_finito_tot = nf_tot;
                if (ov_tot > 0u) st.cand_cnt = 2049u;
            }
            __syncthreads();

            if (st.nao_finito_tot > 0u) {
                if (tid == 0u) {
                    sc_req_i32[l] = -1;
                    sc_req_i32[4u + l] = -1;
                }
                return;
            }
            n_cand = st.cand_cnt;
        }

        if (n_cand < top_k || n_cand > 2048u) {
            const uint32_t ord_b0 = z_cut_para_ord(max_z - 1.0f);
            const uint32_t ord_b1 = z_cut_para_ord(max_z - 2.5f);
            const uint32_t ord_b2 = z_cut_para_ord(max_z - 4.5f);
            const uint32_t ord_b3 = z_cut_para_ord(max_z - 7.0f);
            const uint32_t ord_b4 = z_cut_para_ord(max_z - 11.0f);
            const uint32_t ord_b5 = z_cut_para_ord(max_z - 17.0f);
            const uint32_t ord_b6 = z_cut_para_ord(max_z - 26.0f);
            if (!tem_bandas_pref) {
                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u;
                auto contar_bandas = [&](uint16_t bits) {
                    const uint32_t ord = bf16_para_ord_seguro(bits);
                    c0 += uint32_t(ord >= ord_b0);
                    c1 += uint32_t(ord >= ord_b1);
                    c2 += uint32_t(ord >= ord_b2);
                    c3 += uint32_t(ord >= ord_b3);
                    c4 += uint32_t(ord >= ord_b4);
                    c5 += uint32_t(ord >= ord_b5);
                    c6 += uint32_t(ord >= ord_b6);
                };
                if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
                    const uint32_t n_u4 = V >> 3;
                    const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
                    for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                        const uint4 p = row_u4[idx];
                        contar_bandas(uint16_t(p.x & 0xFFFFu));
                        contar_bandas(uint16_t(p.x >> 16));
                        contar_bandas(uint16_t(p.y & 0xFFFFu));
                        contar_bandas(uint16_t(p.y >> 16));
                        contar_bandas(uint16_t(p.z & 0xFFFFu));
                        contar_bandas(uint16_t(p.z >> 16));
                        contar_bandas(uint16_t(p.w & 0xFFFFu));
                        contar_bandas(uint16_t(p.w >> 16));
                    }
                    const uint32_t tail_v = (n_u4 << 3) + tid;
                    if (tail_v < V) contar_bandas(row_logits[tail_v]);
                } else {
                    for (uint32_t v = tid; v < V; v += 1024u) contar_bandas(row_logits[v]);
                }
                const uint32_t w0 = varredura_inclusiva_wave64_u32(c0, lane);
                const uint32_t w1 = varredura_inclusiva_wave64_u32(c1, lane);
                const uint32_t w2 = varredura_inclusiva_wave64_u32(c2, lane);
                const uint32_t w3 = varredura_inclusiva_wave64_u32(c3, lane);
                const uint32_t w4 = varredura_inclusiva_wave64_u32(c4, lane);
                const uint32_t w5 = varredura_inclusiva_wave64_u32(c5, lane);
                const uint32_t w6 = varredura_inclusiva_wave64_u32(c6, lane);
                if (lane == 63u) {
                    lds.hist[0u * 16u + wave] = w0;
                    lds.hist[1u * 16u + wave] = w1;
                    lds.hist[2u * 16u + wave] = w2;
                    lds.hist[3u * 16u + wave] = w3;
                    lds.hist[4u * 16u + wave] = w4;
                    lds.hist[5u * 16u + wave] = w5;
                    lds.hist[6u * 16u + wave] = w6;
                }
                __syncthreads();
            }

            if (tid == 0u) {
                uint32_t tb[7];
                if (tem_bandas_pref) {
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 7u; ++bi) tb[bi] = tb_pref[bi];
                } else {
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 7u; ++bi) {
                        uint32_t acc_b = 0u;
                        #pragma unroll
                        for (uint32_t w = 0u; w < 16u; ++w) acc_b += lds.hist[bi * 16u + w];
                        tb[bi] = acc_b;
                    }
                }
                const uint32_t ob[7] = {ord_b0, ord_b1, ord_b2, ord_b3, ord_b4, ord_b5, ord_b6};
                uint32_t escolha = kOrdBf16Nan;
                #pragma unroll
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    if (tb[bi] >= top_k && tb[bi] <= 2048u) {
                        escolha = ob[bi];
                        break;
                    }
                }
                if (escolha == kOrdBf16Nan) {
                    if (tb[0] > 2048u) {
                        escolha = z_cut_para_ord(max_z - 0.4f);
                    } else {
                        #pragma unroll
                        for (uint32_t bi = 0u; bi < 6u; ++bi) {
                            if (tb[bi] < top_k && tb[bi + 1u] > 2048u) {
                                escolha = (ob[bi] + ob[bi + 1u]) >> 1;
                                break;
                            }
                        }
                    }
                }
                lds_wave_c[0][0] = escolha;
                st.cand_cnt = 0u;
            }
            __syncthreads();

            const uint32_t ord_retry = lds_wave_c[0][0];
            if (ord_retry != kOrdBf16Nan) {
                uint32_t ov_r = 0u;
                uint32_t hits_r = 0u;
                auto coletar_retry = [&](uint16_t bits, uint32_t v) {
                    const uint32_t ord = bf16_para_ord_seguro(bits);
                    if (ord >= ord_retry) {
                        if (hits_r < 64u) {
                            ++hits_r;
                            const uint32_t pos = atomicAdd(&st.cand_cnt, 1u);
                            if (pos < 2048u) {
                                lds.k3.cand[pos] = (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - v);
                            }
                        } else {
                            ov_r = 1u;
                        }
                    }
                };
                if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
                    const uint32_t n_u4 = V >> 3;
                    const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
                    for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                        const uint4 p = row_u4[idx];
                        const uint32_t v0 = idx << 3;
                        coletar_retry(uint16_t(p.x & 0xFFFFu), v0 + 0u);
                        coletar_retry(uint16_t(p.x >> 16),      v0 + 1u);
                        coletar_retry(uint16_t(p.y & 0xFFFFu), v0 + 2u);
                        coletar_retry(uint16_t(p.y >> 16),      v0 + 3u);
                        coletar_retry(uint16_t(p.z & 0xFFFFu), v0 + 4u);
                        coletar_retry(uint16_t(p.z >> 16),      v0 + 5u);
                        coletar_retry(uint16_t(p.w & 0xFFFFu), v0 + 6u);
                        coletar_retry(uint16_t(p.w >> 16),      v0 + 7u);
                    }
                    const uint32_t tail_v = (n_u4 << 3) + tid;
                    if (tail_v < V) coletar_retry(row_logits[tail_v], tail_v);
                } else {
                    for (uint32_t v = tid; v < V; v += 1024u) coletar_retry(row_logits[v], v);
                }
                const uint32_t ov_rw = varredura_inclusiva_wave64_u32(ov_r, lane);
                if (lane == 63u) lds_wave_c[1][wave] = ov_rw;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t ov_rtot = 0u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 16u; ++w) ov_rtot += lds_wave_c[1][w];
                    if (ov_rtot > 0u) st.cand_cnt = 2049u;
                }
                __syncthreads();
                n_cand = st.cand_cnt;
            }
        }

        if (n_cand >= top_k && n_cand <= 2048u) {
            if (n_cand <= 128u && top_k <= 64u) {
                if (wave > 0u) return;
                ordenar_cand_bitonico_desc_wave64(lds.k3.cand, n_cand, lane);
                if (lane < top_k) {
                    const uint32_t ord_t = uint32_t(lds.k3.cand[lane] >> 32);
                    lds.k3.w_topk[lane] = calcular_peso_softmax_f64(ord_para_f32(ord_t), max_z, inv_temp);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
            } else {
                ordenar_cand_bitonico_desc_cta1024(lds.k3.cand, n_cand, tid);
                if (tid < top_k) {
                    const uint32_t ord_t = uint32_t(lds.k3.cand[tid] >> 32);
                    lds.k3.w_topk[tid] = calcular_peso_softmax_f64(ord_para_f32(ord_t), max_z, inv_temp);
                }
                __syncthreads();
            }

            if (tid == 0u) {
                uint32_t n_km = 0u;
                double w_pos_km = 0.0;
                {
                    uint32_t i = 0u;
                    while (i < top_k) {
                        const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                        uint32_t j = i + 1u;
                        while (j < top_k && uint32_t(lds.k3.cand[j] >> 32) == ord) ++j;
                        const uint32_t c = j - i;
                        const float z = ord_para_f32(ord);
                        const double w = lds.k3.w_topk[i];
                        if (!passa_min_p_f64(w, z, max_z, min_p)) break;
                        w_pos_km += double(c) * w;
                        n_km = j;
                        i = j;
                    }
                }
                if (n_km == 0u || !(w_pos_km > 0.0) || !isfinite(w_pos_km)) {
                    sc_req_i32[l] = -1;
                    sc_req_i32[4u + l] = -1;
                } else {
                    uint32_t n_final = n_km;
                    double w_final = w_pos_km;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        const double alvo_w = double(top_p) * w_pos_km;
                        if (alvo_w < w_pos_km) {
                            double acc_w = 0.0;
                            uint32_t ult_end = 0u;
                            double ult_w_fim = 0.0;
                            bool achou = false;
                            uint32_t i = 0u;
                            while (i < n_km) {
                                const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                                uint32_t j = i + 1u;
                                while (j < n_km && uint32_t(lds.k3.cand[j] >> 32) == ord) ++j;
                                const uint32_t c = j - i;
                                const double w = lds.k3.w_topk[i];
                                if (w > 0.0) {
                                    const double bw = double(c) * w;
                                    ult_end = j;
                                    ult_w_fim = acc_w + bw;
                                    if (ult_w_fim > alvo_w) {
                                        const double diff = alvo_w - acc_w;
                                        uint32_t m = (diff >= 0.0) ? (uint32_t(floor(diff / w)) + 1u) : 1u;
                                        if (m > c) m = c;
                                        while (m > 1u && acc_w + double(m - 1u) * w > alvo_w) --m;
                                        while (m < c && acc_w + double(m) * w <= alvo_w) ++m;
                                        n_final = i + m;
                                        w_final = acc_w + double(m) * w;
                                        achou = true;
                                        break;
                                    }
                                    acc_w = ult_w_fim;
                                }
                                i = j;
                            }
                            if (!achou && ult_end > 0u) {
                                n_final = ult_end;
                                w_final = ult_w_fim;
                            }
                        }
                    }

                    if (n_final == 0u || !(w_final > 0.0) || !isfinite(w_final)) {
                        sc_req_i32[l] = -1;
                        sc_req_i32[4u + l] = -1;
                    } else {
                        const int32_t dk = (l < 3u) ? ids_target_req[l + 1u] : -1;
                        bool dk_valido = false;
                        double w_dk = 0.0;
                        if (dk >= 0 && uint32_t(dk) < V) {
                            for (uint32_t i = 0u; i < n_final; ++i) {
                                const uint32_t v_i = 0xFFFFFFFFu - uint32_t(lds.k3.cand[i] & 0xFFFFFFFFu);
                                if (int32_t(v_i) == dk) {
                                    const double w_i = lds.k3.w_topk[i];
                                    if (w_i > 0.0) {
                                        dk_valido = true;
                                        w_dk = w_i;
                                    }
                                    break;
                                }
                            }
                        }

                        const uint64_t seed64 = uint64_t(params_req_u32[4]) | (uint64_t(params_req_u32[5]) << 32);
                        const uint64_t r0 = splitmix64_amostra(seed64 ^ (uint64_t(l + 1u) * 0x9e3779b97f4a7c15ULL));
                        const uint64_t r1 = splitmix64_amostra(r0);
                        const uint64_t r2 = splitmix64_amostra(r1);
                        const double u_acc = u64_para_uniform01_f64(r0);
                        const double u_samp = u64_para_uniform01_f64(r1);
                        const double u_tie = u64_para_uniform01_f64(r2);

                        const double p_dk = (w_final > 0.0) ? (w_dk / w_final) : 0.0;
                        if (l < 3u && dk >= 0 && uint32_t(dk) < V && dk_valido && u_acc < p_dk) {
                            sc_req_i32[l] = dk;
                            sc_req_i32[4u + l] = 1;
                        } else {
                            const int32_t dk_excluir = dk_valido ? dk : -1;
                            double w_res_tot = 0.0;
                            {
                                uint32_t i = 0u;
                                while (i < n_final) {
                                    const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                                    uint32_t j = i;
                                    uint32_t c_eff = 0u;
                                    while (j < n_final && uint32_t(lds.k3.cand[j] >> 32) == ord) {
                                        const uint32_t v_j = 0xFFFFFFFFu - uint32_t(lds.k3.cand[j] & 0xFFFFFFFFu);
                                        if (int32_t(v_j) != dk_excluir) ++c_eff;
                                        ++j;
                                    }
                                    if (c_eff > 0u) {
                                        const double w = lds.k3.w_topk[i];
                                        if (w > 0.0) w_res_tot += double(c_eff) * w;
                                    }
                                    i = j;
                                }
                            }
                            if (!(w_res_tot > 0.0) || !isfinite(w_res_tot)) {
                                if (dk_excluir >= 0 && uint32_t(dk_excluir) < V) {
                                    sc_req_i32[l] = dk_excluir;
                                    sc_req_i32[4u + l] = 0;
                                } else {
                                    sc_req_i32[l] = -1;
                                    sc_req_i32[4u + l] = -1;
                                }
                            } else {
                                const double alvo_raw = u_samp * w_res_tot;
                                const double alvo_cap = w_res_tot * 0.99999999999999988898;
                                const double alvo_res = (alvo_raw < w_res_tot) ? alvo_raw : ((alvo_cap < w_res_tot) ? alvo_cap : 0.0);
                                double acc = 0.0;
                                uint32_t win_i = 0u, win_j = 0u, win_ceff = 0u;
                                uint32_t ult_i = 0u, ult_j = 0u, ult_ceff = 0u;
                                bool achou_w = false;
                                uint32_t i = 0u;
                                while (i < n_final) {
                                    const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                                    uint32_t j = i;
                                    uint32_t c_eff = 0u;
                                    while (j < n_final && uint32_t(lds.k3.cand[j] >> 32) == ord) {
                                        const uint32_t v_j = 0xFFFFFFFFu - uint32_t(lds.k3.cand[j] & 0xFFFFFFFFu);
                                        if (int32_t(v_j) != dk_excluir) ++c_eff;
                                        ++j;
                                    }
                                    if (c_eff > 0u) {
                                        const double w = lds.k3.w_topk[i];
                                        if (w > 0.0) {
                                            ult_i = i;
                                            ult_j = j;
                                            ult_ceff = c_eff;
                                            const double cw = double(c_eff) * w;
                                            if (acc + cw > alvo_res) {
                                                win_i = i;
                                                win_j = j;
                                                win_ceff = c_eff;
                                                achou_w = true;
                                                break;
                                            }
                                            acc += cw;
                                        }
                                    }
                                    i = j;
                                }
                                if (!achou_w) {
                                    win_i = ult_i;
                                    win_j = ult_j;
                                    win_ceff = ult_ceff;
                                }
                                if (win_ceff > 0u) {
                                    uint32_t rk = uint32_t(floor(u_tie * double(win_ceff)));
                                    if (rk >= win_ceff) rk = win_ceff - 1u;
                                    uint32_t seen = 0u;
                                    for (uint32_t p = win_i; p < win_j; ++p) {
                                        const uint32_t v_p = 0xFFFFFFFFu - uint32_t(lds.k3.cand[p] & 0xFFFFFFFFu);
                                        if (int32_t(v_p) == dk_excluir) continue;
                                        if (seen == rk) {
                                            sc_req_i32[l] = int32_t(v_p);
                                            sc_req_i32[4u + l] = 0;
                                            break;
                                        }
                                        ++seen;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        __syncthreads();
    }

    // 0c. Fallback histograma completo (`top_k == 0`, `top_k > 256` ou >2.048 empates no topo):
    //     zera histograma duplo em LDS (`5.120` bins = 5 stores/thread) e `hist` global fora das duas janelas LDS.
    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        lds.hist[i * 1024u + tid] = 0u;
    }
    uint4* hist_u4 = reinterpret_cast<uint4*>(hist);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t q = i * 1024u + tid;
        if (!(((q - kOrdNegIniU4) < kTamJanelaU4) || ((q - kOrdPosIniU4) < kTamJanelaU4))) {
            hist_u4[q] = zero4;
        }
    }
    __syncthreads();

    // 1. Constrói histograma exato 16-bit BF16 via cargas `uint4` (8 BF16/load) acumulando nas duas janelas LDS
    //    (0 contenção de atômicas L2) e contando não-finitos D-R32-1 (`NaN`/`+Inf`).
    uint32_t nao_finito_loc = 0u;
    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
            processar_u4_hist_lds(row_u4[idx], lds.hist, hist, nao_finito_loc);
        }
        const uint32_t tail_v = (n_u4 << 3) + tid;
        if (tail_v < V) {
            acumular_ord_hist_lds_ou_l2(bf16_para_ord_seguro(row_logits[tail_v]), lds.hist, hist, nao_finito_loc);
        }
    } else {
        for (uint32_t v = tid; v < V; v += 1024u) {
            acumular_ord_hist_lds_ou_l2(bf16_para_ord_seguro(row_logits[v]), lds.hist, hist, nao_finito_loc);
        }
    }
    const uint32_t nf_w = varredura_inclusiva_wave64_u32(nao_finito_loc, lane);
    if (lane == 63u) lds_wave_c[0][wave] = nf_w;
    __syncthreads();

    // Flush direto `uint4` (sem atomic!) das duas janelas LDS -> `hist[]` global em paralelo com a redução de `nf_tot`.
    if (tid < kTamJanelaU4) {
        const uint4* lds_hist_u4 = reinterpret_cast<const uint4*>(lds.hist);
        hist_u4[kOrdPosIniU4 + tid] = lds_hist_u4[tid];
        hist_u4[kOrdNegIniU4 + tid] = lds_hist_u4[kTamJanelaU4 + tid];
    }
    if (tid == 0u) {
        uint32_t nf_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            nf_tot += lds_wave_c[0][w];
        }
        st.nao_finito_tot = nf_tot;
    }
    __syncthreads();

    if (st.nao_finito_tot > 0u || !isfinite(max_z)) {
        if (tid == 0u) {
            sc_req_i32[l] = -1;
            sc_req_i32[4u + l] = -1;
        }
        return;
    }

    // 2. Varredura paralela decrescente (`ord = 65535 -> 0`, 64 valores por thread) com filtro `min_p`.
    const uint32_t ord_hi = 65535u - tid * 64u;
    const uint32_t ord_lo = ord_hi - 63u;
    uint32_t c_sub = 0u;
    double w_sub = 0.0;
    #pragma unroll 4
    for (uint32_t k = 0u; k < 64u; ++k) {
        const uint32_t ord = ord_hi - k;
        const uint32_t c = hist[ord];
        if (c != 0u) {
            const float z = ord_para_f32(ord);
            const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
            if (passa_min_p_f64(w, z, max_z, min_p)) {
                c_sub += c;
                w_sub += double(c) * w;
            }
        }
    }

    // 2a. Prefix sum exclusivo `uint32_t` (DPP puro) e `double` (LDS intra-wave 6 passos + 16 waves, 0 `ds_bpermute`).
    const uint32_t c_incl = varredura_inclusiva_wave64_u32(c_sub, lane);
    if (lane == 63u) lds_wave_c[0][wave] = c_incl;

    lds.w[tid] = w_sub;
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double val = (lane >= d) ? (lds.w[tid] + lds.w[tid - d]) : lds.w[tid];
        __builtin_amdgcn_wave_barrier();
        lds.w[tid] = val;
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 63u) lds_wave_w[wave] = lds.w[tid];
    __syncthreads();

    if (tid == 0u) {
        uint32_t ac_c = 0u;
        double ac_w = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint32_t cw = lds_wave_c[0][w];
            const double ww = lds_wave_w[w];
            lds_wave_c[0][w] = ac_c;
            lds_wave_w[w] = ac_w;
            ac_c += cw;
            ac_w += ww;
        }
        st.c_tot = ac_c;
        st.w_tot = ac_w;
        st.ord_lim_km = 0u;
        st.qtd_lim_km = 0u;
        st.w_pos_km = 0.0;
    }
    __syncthreads();

    const uint32_t c_tot = st.c_tot;
    const double w_tot = st.w_tot;
    if (c_tot == 0u || !(w_tot > 0.0) || !isfinite(w_tot)) {
        if (tid == 0u) {
            sc_req_i32[l] = -1;
            sc_req_i32[4u + l] = -1;
        }
        return;
    }

    const uint32_t pref_c = (c_incl - c_sub) + lds_wave_c[0][wave];
    const double pref_w = ((lane > 0u) ? lds.w[tid - 1u] : 0.0) + lds_wave_w[wave];
    const double incl_w = lds.w[tid] + lds_wave_w[wave];

    // 2b. Aplica `top_k` (ou identifica o menor `ord` válido sob `min_p` quando `top_k == 0 || top_k >= c_tot`).
    if (top_k > 0u && top_k < c_tot) {
        if (pref_c < top_k && pref_c + c_sub >= top_k) {
            uint32_t acc_c = pref_c;
            double acc_w = pref_w;
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t ord = ord_hi - k;
                const uint32_t c = hist[ord];
                if (c == 0u) continue;
                const float z = ord_para_f32(ord);
                const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
                if (!passa_min_p_f64(w, z, max_z, min_p)) continue;
                if (acc_c + c >= top_k) {
                    const uint32_t q = top_k - acc_c;
                    st.ord_lim_km = ord;
                    st.qtd_lim_km = q;
                    st.w_pos_km = acc_w + double(q) * w;
                    break;
                }
                acc_c += c;
                acc_w += double(c) * w;
            }
        }
    } else {
        if (c_sub > 0u && pref_c + c_sub == c_tot) {
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t ord = ord_lo + k;
                const uint32_t c = hist[ord];
                if (c == 0u) continue;
                const float z = ord_para_f32(ord);
                const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
                if (!passa_min_p_f64(w, z, max_z, min_p)) continue;
                st.ord_lim_km = ord;
                st.qtd_lim_km = c;
                st.w_pos_km = w_tot;
                break;
            }
        }
    }
    __syncthreads();

    const uint32_t ord_lim_km = st.ord_lim_km;
    const uint32_t qtd_lim_km = st.qtd_lim_km;
    const double w_pos_km = st.w_pos_km;

    if (tid == 0u) {
        st.ord_corte = ord_lim_km;
        st.qtd_corte = qtd_lim_km;
        st.w_final = w_pos_km;
    }
    const uint32_t tid_lim_km = (65535u - ord_lim_km) >> 6;
    // Garante monotonicidade bit-exata IEEE-754 via prefix-max inclusivo FP64 (`0 <= m[0] <= ... <= m[1023] == w_pos_km`)
    // com `b[t] = 0` quando `w_sub == 0` (`tid < tid_lim_km`), eliminando qualquer inversão ULP do Hillis-Steele.
    const double b_top_p = (tid < tid_lim_km)
        ? ((w_sub > 0.0) ? fmin(incl_w, w_pos_km) : 0.0)
        : w_pos_km;
    prefix_max_inclusivo_cta1024_f64(lds.w, lds_wave_w, b_top_p, tid, wave, lane);

    // 2c. Aplica `top_p` (`0 < top_p < 1`) usando partição contígua estritamente monotônica `[p_ini, p_fim)` (0 corrida ULP).
    if (top_p > 0.0f && top_p < 1.0f && w_pos_km > 0.0) {
        const double alvo_w = double(top_p) * w_pos_km;
        const double p_ini = (tid == 0u) ? 0.0 : lds.w[tid - 1u];
        const double p_fim = lds.w[tid];
        if (p_ini < p_fim && p_ini <= alvo_w && alvo_w < p_fim) {
            double acc_w = p_ini;
            uint32_t ult_ord = kOrdBf16Nan;
            uint32_t ult_c = 0u;
            double ult_acc = p_ini;
            bool achou = false;
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t ord = ord_hi - k;
                if (ord < ord_lim_km) break;
                uint32_t c = hist[ord];
                if (c == 0u) continue;
                if (ord == ord_lim_km && c > qtd_lim_km) c = qtd_lim_km;
                if (c == 0u) continue;
                const float z = ord_para_f32(ord);
                const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
                if (!passa_min_p_f64(w, z, max_z, min_p) || !(w > 0.0)) continue;
                const double bw = double(c) * w;
                ult_ord = ord;
                ult_c = c;
                ult_acc = acc_w + bw;
                if (acc_w + bw > alvo_w) {
                    const double diff = alvo_w - acc_w;
                    uint32_t m = (diff >= 0.0) ? (uint32_t(floor(diff / w)) + 1u) : 1u;
                    if (m > c) m = c;
                    while (m > 1u && acc_w + double(m - 1u) * w > alvo_w) --m;
                    while (m < c && acc_w + double(m) * w <= alvo_w) ++m;
                    st.ord_corte = ord;
                    st.qtd_corte = m;
                    st.w_final = acc_w + double(m) * w;
                    achou = true;
                    break;
                }
                acc_w += bw;
            }
            if (!achou && ult_ord != kOrdBf16Nan) {
                st.ord_corte = ult_ord;
                st.qtd_corte = ult_c;
                st.w_final = ult_acc;
            }
        }
        __syncthreads();
    }

    const uint32_t ord_corte = st.ord_corte;
    const uint32_t qtd_corte = st.qtd_corte;
    const double w_final = st.w_final;

    // 3. Verificação especulativa exata Leviathan (`δ = 0`) para o rascunho `dk = ids_target_req[l + 1]` (`l < 3`).
    const int32_t dk = (l < 3u) ? ids_target_req[l + 1u] : -1;
    const uint32_t ord_dk = (dk >= 0 && uint32_t(dk) < V) ? bf16_para_ord_seguro(row_logits[dk]) : kOrdBf16Nan;
    const bool precisa_contar_empate_dk =
        (ord_dk != kOrdBf16Nan) && (ord_dk == ord_corte) && (qtd_corte < hist[ord_corte]);

    if (precisa_contar_empate_dk) {
        const uint16_t bits_corte = (ord_corte & 0x8000u) ? uint16_t(ord_corte ^ 0x8000u) : uint16_t(~ord_corte);
        const uint16_t mask_zero_corte = (ord_corte == 0x8000u) ? 0x7FFFu : 0xFFFFu;
        uint32_t cnt_loc = 0u;
        const uint32_t lim_dk = uint32_t(dk);
        if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
            const uint32_t n_u4_dk = lim_dk >> 3;
            const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
            for (uint32_t idx = tid; idx < n_u4_dk; idx += 1024u) {
                cnt_loc += __popc(mascara_match_u4_ord_win(row_u4[idx], idx << 3, -1, bits_corte, mask_zero_corte));
            }
            const uint32_t tail_v = (n_u4_dk << 3) + tid;
            if (tail_v < lim_dk && uint16_t(row_logits[tail_v] & mask_zero_corte) == bits_corte) {
                ++cnt_loc;
            }
        } else {
            for (uint32_t v = tid; v < lim_dk; v += 1024u) {
                if (uint16_t(row_logits[v] & mask_zero_corte) == bits_corte) {
                    ++cnt_loc;
                }
            }
        }
        const uint32_t s_w = varredura_inclusiva_wave64_u32(cnt_loc, lane);
        if (lane == 63u) lds_wave_c[0][wave] = s_w;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot_ant = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                tot_ant += lds_wave_c[0][w];
            }
            st.cnt_antes_dk = tot_ant;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        bool dk_valido = false;
        double w_dk = 0.0;
        if (ord_dk != kOrdBf16Nan && ord_dk < kOrdBf16PosInf && ord_dk >= ord_corte) {
            if (ord_dk > ord_corte || !precisa_contar_empate_dk || st.cnt_antes_dk < qtd_corte) {
                const float z_dk = ord_para_f32(ord_dk);
                const double w_cand = calcular_peso_softmax_f64(z_dk, max_z, inv_temp);
                if (passa_min_p_f64(w_cand, z_dk, max_z, min_p)) {
                    dk_valido = true;
                    w_dk = w_cand;
                }
            }
        }

        const uint64_t seed64 = uint64_t(params_req_u32[4]) | (uint64_t(params_req_u32[5]) << 32);
        const uint64_t r0 = splitmix64_amostra(seed64 ^ (uint64_t(l + 1u) * 0x9e3779b97f4a7c15ULL));
        const uint64_t r1 = splitmix64_amostra(r0);
        const uint64_t r2 = splitmix64_amostra(r1);
        const double u_acc = u64_para_uniform01_f64(r0);
        const double u_samp = u64_para_uniform01_f64(r1);
        const double u_tie = u64_para_uniform01_f64(r2);

        const double p_dk = (w_final > 0.0) ? (w_dk / w_final) : 0.0;
        if (l < 3u && dk >= 0 && uint32_t(dk) < V && dk_valido && u_acc < p_dk) {
            sc_req_i32[l] = dk;
            sc_req_i32[4u + l] = 1;
            st.precisa_amostrar = 0u;
        } else {
            st.precisa_amostrar = 1u;
            st.u_samp = u_samp;
            st.u_tie = u_tie;
            st.dk_excluir = dk_valido ? dk : -1;
            st.ord_dk_excluir = dk_valido ? ord_dk : kOrdBf16Nan;
            st.w_dk = w_dk;
            st.ord_win = kOrdBf16Nan;
            st.rank_win = 0u;
        }
    }
    __syncthreads();

    if (st.precisa_amostrar == 0u) return;

    // 4a. Seleciona o grupo `ord_win` e o `rank_win` exatos na distribuição residual `S_l \ {dk}` usando
    //     prefix sum exato não-negativo + prefix-max FP64 monotônico `[p_ini, p_fim)` (0 cancelamento, 0 corrida de ULP).
    const double u_samp = st.u_samp;
    const double u_tie = st.u_tie;
    const int32_t dk_excluir = st.dk_excluir;
    const uint32_t ord_dk_exc = st.ord_dk_excluir;

    const uint32_t tid_corte = (65535u - ord_corte) >> 6;
    const uint32_t tid_dk = (ord_dk_exc != kOrdBf16Nan) ? ((65535u - ord_dk_exc) >> 6) : 1024u;
    double w_bloco_res = 0.0;
    if (tid < tid_corte && tid != tid_dk) {
        w_bloco_res = w_sub;
    } else if (tid == tid_corte || tid == tid_dk) {
        double acc_bin = 0.0;
        for (uint32_t k = 0u; k < 64u; ++k) {
            const uint32_t ord = ord_hi - k;
            if (ord < ord_corte) break;
            uint32_t c = hist[ord];
            if (c == 0u) continue;
            if (ord == ord_corte && c > qtd_corte) c = qtd_corte;
            if (ord == ord_dk_exc && c > 0u) c -= 1u;
            if (c == 0u) continue;
            const float z = ord_para_f32(ord);
            const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
            if (passa_min_p_f64(w, z, max_z, min_p) && w > 0.0) {
                acc_bin += double(c) * w;
            }
        }
        w_bloco_res = acc_bin;
    }

    lds.w[tid] = w_bloco_res;
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double val = (lane >= d) ? (lds.w[tid] + lds.w[tid - d]) : lds.w[tid];
        __builtin_amdgcn_wave_barrier();
        lds.w[tid] = val;
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 63u) lds_wave_w[wave] = lds.w[tid];
    __syncthreads();

    if (tid == 0u) {
        double ac_r = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const double ww = lds_wave_w[w];
            lds_wave_w[w] = ac_r;
            ac_r += ww;
        }
        st.w_res_exato = ac_r;
    }
    __syncthreads();

    const double w_res_exato = st.w_res_exato;
    if (!(w_res_exato > 0.0) || !isfinite(w_res_exato)) {
        if (tid == 0u) {
            if (dk_excluir >= 0 && uint32_t(dk_excluir) < V) {
                sc_req_i32[l] = dk_excluir;
                sc_req_i32[4u + l] = 0;
            } else {
                sc_req_i32[l] = -1;
                sc_req_i32[4u + l] = -1;
            }
        }
        return;
    }

    const double incl_res_loc = lds.w[tid] + lds_wave_w[wave];
    const double b_res = (w_bloco_res > 0.0) ? fmin(incl_res_loc, w_res_exato) : 0.0;
    prefix_max_inclusivo_cta1024_f64(lds.w, lds_wave_w, b_res, tid, wave, lane);

    const double w_res_mon = lds.w[1023];
    const double alvo_raw = u_samp * w_res_mon;
    const double alvo_cap = w_res_mon * 0.99999999999999988898;  // 1.0 - 2^-53 exato em IEEE-754 FP64
    const double alvo_res = (alvo_raw < w_res_mon) ? alvo_raw : ((alvo_cap < w_res_mon) ? alvo_cap : 0.0);
    const double p_ini = (tid == 0u) ? 0.0 : lds.w[tid - 1u];
    const double p_fim = lds.w[tid];

    if (p_ini < p_fim && p_ini <= alvo_res && alvo_res < p_fim) {
        double acc = p_ini;
        uint32_t ult_ord = kOrdBf16Nan;
        uint32_t ult_c = 0u;
        for (uint32_t k = 0u; k < 64u; ++k) {
            const uint32_t ord = ord_hi - k;
            if (ord < ord_corte) break;
            uint32_t c = hist[ord];
            if (c == 0u) continue;
            if (ord == ord_corte && c > qtd_corte) c = qtd_corte;
            if (ord == ord_dk_exc && c > 0u) c -= 1u;
            if (c == 0u) continue;
            const float z = ord_para_f32(ord);
            const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
            if (!passa_min_p_f64(w, z, max_z, min_p) || !(w > 0.0)) continue;
            ult_ord = ord;
            ult_c = c;
            const double cw = double(c) * w;
            if (acc + cw > alvo_res) {
                uint32_t rk = uint32_t(floor(u_tie * double(c)));
                if (rk >= c) rk = c - 1u;
                st.ord_win = ord;
                st.rank_win = rk;
                break;
            }
            acc += cw;
        }
        if (st.ord_win == kOrdBf16Nan && ult_ord != kOrdBf16Nan) {
            uint32_t rk = uint32_t(floor(u_tie * double(ult_c)));
            if (rk >= ult_c) rk = ult_c - 1u;
            st.ord_win = ult_ord;
            st.rank_win = rk;
        }
    }
    __syncthreads();

    // Guarda defensiva (A5/A11) caso `alvo_res` tenha atingido exatamente a borda superior por 1 ULP FP64:
    // seleciona estritamente o último `ord` com peso positivo (`w > 0.0`) dentro do suporte residual.
    if (st.ord_win == kOrdBf16Nan) {
        uint32_t ult_pos_ord = kOrdBf16Nan;
        uint32_t ult_pos_c = 0u;
        if (tid <= tid_corte) {
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t ord = ord_lo + k;
                if (ord < ord_corte) continue;
                uint32_t c_ef = hist[ord];
                if (c_ef == 0u) continue;
                if (ord == ord_corte && c_ef > qtd_corte) c_ef = qtd_corte;
                if (ord == ord_dk_exc && c_ef > 0u) c_ef -= 1u;
                if (c_ef == 0u) continue;
                const float z = ord_para_f32(ord);
                const double w = calcular_peso_softmax_f64(z, max_z, inv_temp);
                if (w > 0.0 && passa_min_p_f64(w, z, max_z, min_p)) {
                    ult_pos_ord = ord;
                    ult_pos_c = c_ef;
                    break;
                }
            }
        }
        uint32_t* lds_fb_ord = reinterpret_cast<uint32_t*>(lds.w);
        uint32_t* lds_fb_c = lds_fb_ord + 1024u;
        lds_fb_ord[tid] = ult_pos_ord;
        lds_fb_c[tid] = ult_pos_c;
        __syncthreads();
        if (tid == 0u) {
            for (int32_t t_idx = int32_t(tid_corte); t_idx >= 0; --t_idx) {
                const uint32_t cand_ord = lds_fb_ord[t_idx];
                const uint32_t cand_c = lds_fb_c[t_idx];
                if (cand_ord != kOrdBf16Nan && cand_c > 0u) {
                    uint32_t rk = uint32_t(floor(u_tie * double(cand_c)));
                    if (rk >= cand_c) rk = cand_c - 1u;
                    st.ord_win = cand_ord;
                    st.rank_win = rk;
                    break;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t ord_win = st.ord_win;
    const uint32_t rank_win = st.rank_win;
    if (ord_win == kOrdBf16Nan) {
        if (tid == 0u) {
            sc_req_i32[l] = -1;
            sc_req_i32[4u + l] = -1;
        }
        return;
    }

    // 4b. Busca paralela coalescida `uint4` (8 BF16/load, chunks de 8.192 tokens com early-exit uniforme e ping-pong
    //     em `lds_wave_c[2][16]`) pelo `rank_win`-ésimo `v != dk_excluir` com `ord == ord_win` em ordem crescente `0..V-1`.
    const uint16_t bits_win = (ord_win & 0x8000u) ? uint16_t(ord_win ^ 0x8000u) : uint16_t(~ord_win);
    const uint16_t mask_zero = (ord_win == 0x8000u) ? 0x7FFFu : 0xFFFFu;
    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        uint32_t acc_antes = 0u;
        bool achou_vencedor = false;
        uint32_t ping = 0u;
        for (uint32_t base_u4 = 0u; base_u4 < n_u4; base_u4 += 1024u) {
            const uint32_t idx_u4 = base_u4 + tid;
            uint32_t mask8 = 0u;
            if (idx_u4 < n_u4) {
                mask8 = mascara_match_u4_ord_win(row_u4[idx_u4], idx_u4 << 3, dk_excluir, bits_win, mask_zero);
            }
            const uint32_t c_loc = __popc(mask8);
            const uint32_t m_incl = varredura_inclusiva_wave64_u32(c_loc, lane);
            if (lane == 63u) lds_wave_c[ping][wave] = m_incl;
            __syncthreads();

            uint32_t wave_pref = 0u;
            uint32_t chunk_tot = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t cw = lds_wave_c[ping][w];
                if (w < wave_s) wave_pref += cw;
                chunk_tot += cw;
            }
            if (acc_antes + chunk_tot > rank_win) {
                const uint32_t pref_t = acc_antes + wave_pref + (m_incl - c_loc);
                if (c_loc > 0u && pref_t <= rank_win && pref_t + c_loc > rank_win) {
                    const uint32_t j_bit = selecionar_indice_bit_mask8(mask8, rank_win - pref_t);
                    sc_req_i32[l] = int32_t((idx_u4 << 3) + j_bit);
                    sc_req_i32[4u + l] = 0;
                }
                achou_vencedor = true;
                break;
            }
            acc_antes += chunk_tot;
            ping ^= 1u;
        }
        if (!achou_vencedor && tid == 0u) {
            uint32_t idx_local = acc_antes;
            for (uint32_t v = n_u4 << 3; v < V; ++v) {
                if (int32_t(v) != dk_excluir && uint16_t(row_logits[v] & mask_zero) == bits_win) {
                    if (idx_local == rank_win) {
                        sc_req_i32[l] = int32_t(v);
                        sc_req_i32[4u + l] = 0;
                        break;
                    }
                    ++idx_local;
                }
            }
        }
    } else {
        uint32_t acc_antes = 0u;
        uint32_t ping = 0u;
        for (uint32_t base_v = 0u; base_v < V; base_v += 1024u) {
            const uint32_t v = base_v + tid;
            const uint32_t hit = (v < V && int32_t(v) != dk_excluir &&
                                  uint16_t(row_logits[v] & mask_zero) == bits_win) ? 1u : 0u;
            const uint32_t m_incl = varredura_inclusiva_wave64_u32(hit, lane);
            if (lane == 63u) lds_wave_c[ping][wave] = m_incl;
            __syncthreads();

            uint32_t wave_pref = 0u;
            uint32_t chunk_tot = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t cw = lds_wave_c[ping][w];
                if (w < wave_s) wave_pref += cw;
                chunk_tot += cw;
            }
            if (acc_antes + chunk_tot > rank_win) {
                if (hit != 0u && (acc_antes + wave_pref + m_incl - 1u) == rank_win) {
                    sc_req_i32[l] = int32_t(v);
                    sc_req_i32[4u + l] = 0;
                }
                break;
            }
            acc_antes += chunk_tot;
            ping ^= 1u;
        }
    }
}

// 9h. Amostragem + Verificação Especulativa Exata Leviathan (`δ = 0`) por linha (`B=1`, `Grid = 4`, `Block = 1024`,
//     ~20,5 KiB LDS `<= 32 KiB`, 0 spill, `0 ds_bpermute`, 100% CUDAGraph-safe).
__global__ __launch_bounds__(1024, 1) void kernel_fn_amostrar_leviathan_b1_linhas(
    const uint16_t* __restrict__ logits_bf16,
    const float* __restrict__ max_vals_blks,
    uint32_t* __restrict__ hist_bf16_scratch,
    const int32_t* __restrict__ ids_target_i32,
    const uint32_t* __restrict__ params_u32,
    int32_t* __restrict__ scratch_linhas_i32,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t l = blockIdx.x;
    if (l >= 4u) return;
    const uint32_t flag_b1 = (params_u32[0] == 0u) ? kFlagVagaGreedy : kFlagVagaTemp;
    executar_linha_leviathan_ou_greedy_cta1024(
        logits_bf16 + uint64_t(l) * uint64_t(V),
        max_vals_blks + uint64_t(l) * n_blks,
        hist_bf16_scratch + uint64_t(l) * 65536u,
        ids_target_i32,
        params_u32,
        flag_b1,
        scratch_linhas_i32,
        l,
        V,
        n_blks
    );
}

// 9i. Consolida cascata Leviathan `T=4` e prepara `alvos_out`, `aceitos`, `ids_draft_sync` e `pos_draft_1/2` (`B=1`).
//     `Grid = 1, Block = 64` (1 wave, `< 2 µs`, 0 LDS, 0 spill, 100% CUDAGraph-safe, fail-loud D-R32-1).
__global__ __launch_bounds__(64, 4) void kernel_fn_consolidar_leviathan_preparar_draft_b1(
    const int32_t* __restrict__ scratch_linhas_i32,
    const int32_t* __restrict__ pos_atual_i32,
    int32_t* __restrict__ alvos_out_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int32_t* __restrict__ ids_draft_sync_i32,
    int32_t* __restrict__ pos_draft_1_i32,
    int32_t* __restrict__ pos_draft_2_i32,
    int32_t contexto_max
) {
    if (threadIdx.x != 0u) return;
    const int32_t t0 = scratch_linhas_i32[0];
    const int32_t t1 = scratch_linhas_i32[1];
    const int32_t t2 = scratch_linhas_i32[2];
    const int32_t t3 = scratch_linhas_i32[3];
    const int32_t f0 = scratch_linhas_i32[4];
    const int32_t f1 = scratch_linhas_i32[5];
    const int32_t f2 = scratch_linhas_i32[6];
    const int32_t f3 = scratch_linhas_i32[7];

    const int32_t pos = pos_atual_i32[0];
    const int32_t pos_lim = contexto_max - 1;

    if (t0 < 0 || t1 < 0 || t2 < 0 || t3 < 0 || f0 < 0 || f1 < 0 || f2 < 0 || f3 < 0) {
        alvos_out_i32[0] = -1;
        alvos_out_i32[1] = -1;
        alvos_out_i32[2] = -1;
        alvos_out_i32[3] = -1;
        aceitos_out_i32[0] = 0;
        ids_draft_sync_i32[0] = 0;
        ids_draft_sync_i32[1] = 0;
        ids_draft_sync_i32[2] = 0;
        ids_draft_sync_i32[3] = 0;
        const int32_t p1 = pos + 1;
        const int32_t p2 = pos + 2;
        pos_draft_1_i32[0] = (p1 < 0) ? 0 : ((p1 < pos_lim) ? p1 : pos_lim);
        pos_draft_2_i32[0] = (p2 < 0) ? 0 : ((p2 < pos_lim) ? p2 : pos_lim);
        return;
    }

    int32_t nb = 0;
    if (f0 != 0) {
        nb = 1;
        if (f1 != 0) {
            nb = 2;
            if (f2 != 0) {
                nb = 3;
            }
        }
    }
    const int32_t aceitos = nb + 1;

    alvos_out_i32[0] = t0;
    alvos_out_i32[1] = t1;
    alvos_out_i32[2] = t2;
    alvos_out_i32[3] = t3;
    aceitos_out_i32[0] = aceitos;

    const int32_t t_ult = (aceitos == 1) ? t0 : ((aceitos == 2) ? t1 : ((aceitos == 3) ? t2 : t3));
    ids_draft_sync_i32[0] = t0;
    ids_draft_sync_i32[1] = (aceitos > 1) ? t1 : t_ult;
    ids_draft_sync_i32[2] = (aceitos > 2) ? t2 : t_ult;
    ids_draft_sync_i32[3] = (aceitos > 3) ? t3 : t_ult;

    const int32_t p1 = pos + aceitos;
    const int32_t p2 = pos + aceitos + 1;
    pos_draft_1_i32[0] = (p1 < 0) ? 0 : ((p1 < pos_lim) ? p1 : pos_lim);
    pos_draft_2_i32[0] = (p2 < 0) ? 0 : ((p2 < pos_lim) ? p2 : pos_lim);
}

// @llmdoc Onda 3C-2 (Pré-filtro K3 Sharded 8× Flash-Next para `B >= 2`): `Grid = (8, 4*B)` (`256` CTAs em `B=8`
//         = 84% da MI300X), `Block = 512`, `0 B` VRAM extra (reutiliza `hist_bf16_scratch[row]`), `<= 64 VGPRs`,
//         `0` spill, `0 ds_bpermute` e `0-ULP` bit-exato frente ao caminho 1-CTA.
__global__ __launch_bounds__(512, 2) void kernel_fn_leviathan_k3_prefiltro_sharded(
    const uint16_t* __restrict__ logits_bf16,
    const float* __restrict__ max_vals_blks,
    uint32_t* __restrict__ hist_bf16_scratch,
    const uint32_t* __restrict__ params_lote_u32,
    const uint32_t* __restrict__ flags_vaga_u32,
    uint32_t B,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (s_id >= kFnLevShards || row >= B * 4u) return;

    const uint32_t r = row >> 2;
    if (flags_vaga_u32[r] != kFlagVagaTemp) return;

    const uint32_t* params = params_lote_u32 + uint64_t(r) * 6u;
    const float inv_temp = __uint_as_float(params[0]);
    const float top_p = __uint_as_float(params[1]);
    const float min_p = __uint_as_float(params[2]);
    const uint32_t top_k_raw = params[3];
    const uint32_t top_k = (top_k_raw >= V) ? 0u : top_k_raw;
    if (top_k == 0u || top_k > 256u) return;
    if (!isfinite(inv_temp) || !(inv_temp > 0.0f) ||
        !isfinite(top_p) || !(top_p > 0.0f) || top_p > 1.0f ||
        !isfinite(min_p) || min_p < 0.0f || min_p >= 1.0f) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t lane = tid & 63u;

    __shared__ float s_max_w[8];
    __shared__ uint64_t s_cand[kFnLevShardCap];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_wave_b[9][8];

    float mv_loc = -INFINITY;
    const float* row_m = max_vals_blks + uint64_t(row) * n_blks;
    for (uint32_t b_idx = tid; b_idx < n_blks; b_idx += 512u) {
        const float vv = row_m[b_idx];
        if (!isnan(vv)) mv_loc = fmaxf(mv_loc, vv);
    }
    mv_loc = reduzir_max_wave64_fmax(mv_loc);
    if (lane == 0u) s_max_w[wave] = mv_loc;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    float max_z = s_max_w[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) max_z = fmaxf(max_z, s_max_w[w]);

    uint32_t* const q_scr = hist_bf16_scratch + uint64_t(row) * 65536u;
    if (!isfinite(max_z)) {
        if (tid == 0u) {
            q_scr[s_id] = 0u;
            q_scr[8u + s_id] = 1u;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 7u; ++bi) q_scr[16u + s_id * 7u + bi] = 0u;
        }
        return;
    }

    const float z_rel = max_z - 9.5f;
    const float z_cap = (max_z > 17.0f) ? fmaxf(max_z - 24.0f, 7.5f) : z_rel;
    const uint32_t ord_cut = z_cut_para_ord(fminf(z_rel, z_cap));
    const uint32_t ord_b0 = z_cut_para_ord(max_z - 1.0f);
    const uint32_t ord_b1 = z_cut_para_ord(max_z - 2.5f);
    const uint32_t ord_b2 = z_cut_para_ord(max_z - 4.5f);
    const uint32_t ord_b3 = z_cut_para_ord(max_z - 7.0f);
    const uint32_t ord_b4 = z_cut_para_ord(max_z - 11.0f);
    const uint32_t ord_b5 = z_cut_para_ord(max_z - 17.0f);
    const uint32_t ord_b6 = z_cut_para_ord(max_z - 26.0f);

    const uint32_t v_chunk = ((V + 63u) >> 6) << 3;
    const uint32_t v_ini = s_id * v_chunk;
    const uint32_t v_fim = (v_ini < V) ? ((v_ini + v_chunk < V) ? (v_ini + v_chunk) : V) : v_ini;
    const uint32_t v_len = v_fim - v_ini;

    uint32_t nf_loc = 0u;
    uint32_t ov_loc = 0u;
    uint32_t my_hits = 0u;
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u;

    auto inspecionar_s = [&](uint16_t bits, uint32_t v) {
        const uint32_t ord = bf16_para_ord_seguro(bits);
        c0 += uint32_t(ord >= ord_b0);
        c1 += uint32_t(ord >= ord_b1);
        c2 += uint32_t(ord >= ord_b2);
        c3 += uint32_t(ord >= ord_b3);
        c4 += uint32_t(ord >= ord_b4);
        c5 += uint32_t(ord >= ord_b5);
        c6 += uint32_t(ord >= ord_b6);
        if (ord >= ord_cut) {
            if (ord >= kOrdBf16PosInf) {
                nf_loc = 1u;
            } else if (my_hits < 64u) {
                ++my_hits;
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kFnLevShardCap) {
                    s_cand[pos] = (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - v);
                }
            } else {
                ov_loc = 1u;
            }
        }
    };

    const uint16_t* row_logits = logits_bf16 + uint64_t(row) * uint64_t(V) + v_ini;
    const uint32_t n_u4 = v_len >> 3;
    const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
    for (uint32_t idx = tid; idx < n_u4; idx += 512u) {
        const uint4 p = row_u4[idx];
        const uint32_t v0 = v_ini + (idx << 3);
        inspecionar_s(uint16_t(p.x & 0xFFFFu), v0 + 0u);
        inspecionar_s(uint16_t(p.x >> 16),      v0 + 1u);
        inspecionar_s(uint16_t(p.y & 0xFFFFu), v0 + 2u);
        inspecionar_s(uint16_t(p.y >> 16),      v0 + 3u);
        inspecionar_s(uint16_t(p.z & 0xFFFFu), v0 + 4u);
        inspecionar_s(uint16_t(p.z >> 16),      v0 + 5u);
        inspecionar_s(uint16_t(p.w & 0xFFFFu), v0 + 6u);
        inspecionar_s(uint16_t(p.w >> 16),      v0 + 7u);
    }
    const uint32_t tail_off = (n_u4 << 3) + tid;
    if (tail_off < v_len) {
        inspecionar_s(row_logits[tail_off], v_ini + tail_off);
    }

    const uint32_t w0 = varredura_inclusiva_wave64_u32(c0, lane);
    const uint32_t w1 = varredura_inclusiva_wave64_u32(c1, lane);
    const uint32_t w2 = varredura_inclusiva_wave64_u32(c2, lane);
    const uint32_t w3 = varredura_inclusiva_wave64_u32(c3, lane);
    const uint32_t w4 = varredura_inclusiva_wave64_u32(c4, lane);
    const uint32_t w5 = varredura_inclusiva_wave64_u32(c5, lane);
    const uint32_t w6 = varredura_inclusiva_wave64_u32(c6, lane);
    const uint32_t wnf = varredura_inclusiva_wave64_u32(nf_loc, lane);
    const uint32_t wov = varredura_inclusiva_wave64_u32(ov_loc, lane);
    if (lane == 63u) {
        s_wave_b[0][wave] = w0;
        s_wave_b[1][wave] = w1;
        s_wave_b[2][wave] = w2;
        s_wave_b[3][wave] = w3;
        s_wave_b[4][wave] = w4;
        s_wave_b[5][wave] = w5;
        s_wave_b[6][wave] = w6;
        s_wave_b[7][wave] = wnf;
        s_wave_b[8][wave] = wov;
    }
    __syncthreads();

    uint32_t cnt = s_cnt;
    uint32_t nf_tot = 0u;
    uint32_t ov_tot = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        nf_tot += s_wave_b[7][w];
        ov_tot += s_wave_b[8][w];
    }
    const bool ok_cnt = (nf_tot == 0u && ov_tot == 0u && cnt <= kFnLevShardCap);
    if (ok_cnt && tid < cnt) {
        uint64_t* const dst_cands = reinterpret_cast<uint64_t*>(q_scr + 128u) + uint64_t(s_id) * kFnLevShardCap;
        dst_cands[tid] = s_cand[tid];
    }
    if (tid < 7u) {
        uint32_t acc = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) acc += s_wave_b[tid][w];
        q_scr[16u + s_id * 7u + tid] = acc;
    }
    if (tid == 0u) {
        q_scr[8u + s_id] = (nf_tot > 0u) ? 1u : 0u;
        q_scr[s_id] = ok_cnt ? cnt : 0xFFFFFFFFu;
    }
}

// 9j. Amostragem + Verificação Especulativa Exata Leviathan (`δ = 0`) e Lote Misto em `B = 1..8` (`Grid = (4, B)`,
//     `Block = 1024`, ~20,5 KiB LDS `<= 32 KiB`, 0 spill, `0 ds_bpermute`, 100% CUDAGraph-safe).
//     Suporta parâmetros por vaga `[inv_temp, top_p, min_p, top_k, seed_lo, seed_hi]` e `flags_vaga_u32[r]`
//     (`0 = dummy`, `1 = temp > 0`, `2 = greedy`), com fail-loud D-R32-1 em `NaN`/`+Inf`.
template <bool USA_PREFILTRO = false>
__global__ __launch_bounds__(1024, 1) void kernel_fn_amostrar_leviathan_lote_linhas(
    const uint16_t* __restrict__ logits_bf16,
    const float* __restrict__ max_vals_blks,
    uint32_t* __restrict__ hist_bf16_scratch,
    const int32_t* __restrict__ ids_target_i32,
    const uint32_t* __restrict__ params_lote_u32,
    const uint32_t* __restrict__ flags_vaga_u32,
    int32_t* __restrict__ scratch_lote_i32,
    uint32_t B,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t l = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (l >= 4u || r >= B) return;
    const uint32_t row = r * 4u + l;
    executar_linha_leviathan_ou_greedy_cta1024<USA_PREFILTRO>(
        logits_bf16 + uint64_t(row) * uint64_t(V),
        max_vals_blks + uint64_t(row) * n_blks,
        hist_bf16_scratch + uint64_t(row) * 65536u,
        ids_target_i32 + uint64_t(r) * 4u,
        params_lote_u32 + uint64_t(r) * 6u,
        flags_vaga_u32[r],
        scratch_lote_i32 + uint64_t(r) * 8u,
        l,
        V,
        n_blks
    );
}

// 9k. Consolida cascata Leviathan/mista `T=4` para `B in 1..8` e prepara `alvos_out`, `aceitos`, `ids_draft_sync`
//     e `pos_draft_1/2`. `Grid = 1, Block = 64` (1 thread por vaga `r < B`, 0 LDS, 0 spill, fail-loud D-R32-1).
__global__ __launch_bounds__(64, 4) void kernel_fn_consolidar_leviathan_preparar_draft_lote(
    const int32_t* __restrict__ scratch_lote_i32,
    const int32_t* __restrict__ pos_atual_i32,
    const uint32_t* __restrict__ flags_vaga_u32,
    int32_t* __restrict__ alvos_out_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int32_t* __restrict__ ids_draft_sync_i32,
    int32_t* __restrict__ pos_draft_1_i32,
    int32_t* __restrict__ pos_draft_2_i32,
    uint32_t B,
    int32_t contexto_max
) {
    const uint32_t r = threadIdx.x;
    if (r >= B) return;

    const uint32_t flag_vaga = flags_vaga_u32[r];
    const uint32_t row0 = r * 4u;
    const int32_t pos = pos_atual_i32[r];
    const int32_t pos_lim = contexto_max - 1;

    if (flag_vaga == kFlagVagaDummy) {
        alvos_out_i32[row0 + 0u] = 0;
        alvos_out_i32[row0 + 1u] = 0;
        alvos_out_i32[row0 + 2u] = 0;
        alvos_out_i32[row0 + 3u] = 0;
        aceitos_out_i32[r] = 1;
        ids_draft_sync_i32[row0 + 0u] = 0;
        ids_draft_sync_i32[row0 + 1u] = 0;
        ids_draft_sync_i32[row0 + 2u] = 0;
        ids_draft_sync_i32[row0 + 3u] = 0;
        const int32_t p1 = pos + 1;
        const int32_t p2 = pos + 2;
        pos_draft_1_i32[r] = (p1 < pos_lim) ? p1 : pos_lim;
        pos_draft_2_i32[r] = (p2 < pos_lim) ? p2 : pos_lim;
        return;
    }

    const int32_t* sc = scratch_lote_i32 + uint64_t(r) * 8u;
    const int32_t t0 = sc[0];
    const int32_t t1 = sc[1];
    const int32_t t2 = sc[2];
    const int32_t t3 = sc[3];
    const int32_t f0 = sc[4];
    const int32_t f1 = sc[5];
    const int32_t f2 = sc[6];
    const int32_t f3 = sc[7];

    if (t0 < 0 || t1 < 0 || t2 < 0 || t3 < 0 || f0 < 0 || f1 < 0 || f2 < 0 || f3 < 0) {
        alvos_out_i32[row0 + 0u] = -1;
        alvos_out_i32[row0 + 1u] = -1;
        alvos_out_i32[row0 + 2u] = -1;
        alvos_out_i32[row0 + 3u] = -1;
        aceitos_out_i32[r] = 0;
        ids_draft_sync_i32[row0 + 0u] = 0;
        ids_draft_sync_i32[row0 + 1u] = 0;
        ids_draft_sync_i32[row0 + 2u] = 0;
        ids_draft_sync_i32[row0 + 3u] = 0;
        const int32_t p1 = pos + 1;
        const int32_t p2 = pos + 2;
        pos_draft_1_i32[r] = (p1 < pos_lim) ? p1 : pos_lim;
        pos_draft_2_i32[r] = (p2 < pos_lim) ? p2 : pos_lim;
        return;
    }

    int32_t nb = 0;
    if (f0 != 0) {
        nb = 1;
        if (f1 != 0) {
            nb = 2;
            if (f2 != 0) {
                nb = 3;
            }
        }
    }
    const int32_t aceitos = nb + 1;

    alvos_out_i32[row0 + 0u] = t0;
    alvos_out_i32[row0 + 1u] = t1;
    alvos_out_i32[row0 + 2u] = t2;
    alvos_out_i32[row0 + 3u] = t3;
    aceitos_out_i32[r] = aceitos;

    const int32_t t_ult = (aceitos == 1) ? t0 : ((aceitos == 2) ? t1 : ((aceitos == 3) ? t2 : t3));
    ids_draft_sync_i32[row0 + 0u] = t0;
    ids_draft_sync_i32[row0 + 1u] = (aceitos > 1) ? t1 : t_ult;
    ids_draft_sync_i32[row0 + 2u] = (aceitos > 2) ? t2 : t_ult;
    ids_draft_sync_i32[row0 + 3u] = (aceitos > 3) ? t3 : t_ult;

    const int32_t p1 = pos + aceitos;
    const int32_t p2 = pos + aceitos + 1;
    pos_draft_1_i32[r] = (p1 < pos_lim) ? p1 : pos_lim;
    pos_draft_2_i32[r] = (p2 < pos_lim) ? p2 : pos_lim;
}

}  // namespace

// =================================================================================================
// EXPORTS C (`extern "C"`) PARA `runtime/motor_standalone_mi300.py` (ABI v7)
// =================================================================================================

/**
 * Retorna a versão da ABI binária de `flash_decode_aux.so` (`7`).
 *
 * @return Inteiro sem sinal `7u`.
 * @llmdoc Validado em tempo de carregamento fail-loud por `_carregar_lib_flash_decode`.
 */
extern "C" uint32_t mk_fn_decode_abi_versao() {
    return kFlashDecodeAbiVersao;
}

/**
 * Executa lookup de embedding + expansão nos 4 ramos HC (`[L] -> [L, 10240]`) em 1 launch (CUDAGraph-safe).
 *
 * @param ids_in Vetor GPU `int32 [L]` com os IDs de token.
 * @param w_embed Tabela `model.embed_tokens.weight` BF16 `[VOCAB, 2560]`.
 * @param x_hc_out Saída GPU BF16 `[L, 10240]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Substitui `F.embedding + expand + copy_` por 1 launch `Occ=4`.
 */
extern "C" int mk_fn_embed_hc_expand_bf16(
    const int32_t* ids_in,
    const uint16_t* w_embed,
    uint16_t* x_hc_out,
    int L,
    void* stream_ptr
) {
    if (!ids_in || !w_embed || !x_hc_out || L <= 0 || L > int(kMaxLDec)) return -1;
    hipLaunchKernelGGL(
        kernel_fn_embed_hc_expand_bf16,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_in, w_embed, x_hc_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Executa lookup puro de embedding `[L] -> [L, 2560]` em 1 launch (prólogo draft MTP, CUDAGraph-safe).
 *
 * @param ids_in Vetor GPU `int32 [L]` com os IDs de token.
 * @param w_embed Tabela `model.embed_tokens.weight` BF16 `[VOCAB, 2560]`.
 * @param emb_out Saída GPU BF16 `[L, 2560]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Evita indexação PyTorch e conversão `int64` dentro do HIP Graph do draft MTP (`Occ=4`, 0 spill).
 */
extern "C" int mk_fn_embed_gather_bf16(
    const int32_t* ids_in,
    const uint16_t* w_embed,
    uint16_t* emb_out,
    int L,
    void* stream_ptr
) {
    if (!ids_in || !w_embed || !emb_out || L <= 0 || L > int(kMaxLDec)) return -1;
    hipLaunchKernelGGL(
        kernel_fn_embed_gather_bf16,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_in, w_embed, emb_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Executa o Kernel 1 de Hyper-Connections Flash-Next (`Gemma RMSNorm por ramo H=2560` + `w_down [320, 10240]`).
 *
 * @param x Ponteiro GPU BF16 `[L, 10240]` com o resíduo HC de entrada.
 * @param w_norm Ponteiro GPU BF16 `[10240]` com pesos da Gemma RMSNorm.
 * @param w_down Ponteiro GPU BF16 `[320, 10240]` com a projeção low-rank de entrada.
 * @param normed_out Ponteiro GPU BF16 `[L, 10240]` de saída (consumido pelo Kernel 2).
 * @param down_out Ponteiro GPU BF16 `[L, 320]` (usado em `L == 1`).
 * @param parcial_down_opt Buffer scratch GPU FP32 `[20, L, 320]` (usado em `2 <= L <= 4` com 20 fatias Split-K=5 e `5 <= L <= 32` com 16 fatias Split-K=4).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc `L == 1` usa 320 CTAs × 320 threads (`Occ=4`); `2 <= L <= 4` usa Split-K=5 `K_TILE=512` (20 fatias, 400 CTAs `Occ=3`,
 *         2 barreiras e zero re-leitura de `x`); `5 <= L <= 32` usa Split-K=4 `K_TILE=128` (16 fatias, 320 CTAs `Occ=4` com
 *         `w_down` cacheado em L2/L3). A ordem associativa BF16/FP32 difere entre `L == 1` e MFMA `L >= 2` e entre este
 *         caminho e `persistente.hsaco`; a verificação de divergência numérica em silício depende de medição A/B real na MI300X.
 */
extern "C" int mk_fn_hc_norm_down_silu_bf16(
    const uint16_t* x,
    const uint16_t* w_norm,
    const uint16_t* w_down,
    uint16_t* normed_out,
    uint16_t* down_out,
    float* parcial_down_opt,
    int L,
    void* stream_ptr
) {
    if (!x || !w_norm || !w_down || !normed_out || L <= 0 || L > int(kMaxLDec)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        if (!down_out) return -1;
        hipLaunchKernelGGL(
            kernel_fn_hc_norm_down_silu_l1_bf16,
            dim3(kHcLowRank), dim3(320), 0, stream,
            x, w_norm, w_down, normed_out, down_out
        );
        return int(hipGetLastError());
    }
    if (!parcial_down_opt) return -1;
    if (down_out != nullptr) {
        // Frente P2 Ciclo-2: `Block=1024` (4 waves/SIMD), `N_BLK=32`, 200 CTAs (`25/XCD`, 1 onda exata!),
        // 0 K-loop em `2 <= L <= 32`. Em `2 <= L <= 8`, K2 `sk4_w16<4u/8u, true>` reduz `parcial_down_opt` inline
        // sem lançamento isolado (eliminando 96 launches/passo em `B=1 T=8` DFlash2 e `B=2 T=4`!); em `9 <= L <= 32`,
        // `kernel_fn_hc_parcial_down_silu_bf16` materializa `down_out` para K2 `sk4_w16<16u/32u, false>`.
        if (L <= 4) {
            hipLaunchKernelGGL(
                kernel_fn_hc_norm_down_mfma_w16_n32_l4_bf16,
                dim3(10u, 4u, 5u), dim3(1024), 0, stream,
                x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
            );
        } else if (L <= 8) {
            hipLaunchKernelGGL(
                kernel_fn_hc_norm_down_mfma_w16_n32_l16_bf16,
                dim3(10u, 4u, 5u), dim3(1024), 0, stream,
                x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
            );
        } else {
            if (L <= 16) {
                hipLaunchKernelGGL(
                    kernel_fn_hc_norm_down_mfma_w16_n32_l16_bf16,
                    dim3(10u, 4u, 5u), dim3(1024), 0, stream,
                    x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
                );
            } else {
                hipLaunchKernelGGL(
                    kernel_fn_hc_norm_down_mfma_w16_n32_l32_bf16,
                    dim3(10u, 4u, 5u), dim3(1024), 0, stream,
                    x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
                );
            }
            const hipError_t err_k1 = hipGetLastError();
            if (err_k1 != hipSuccess) return int(err_k1);
            hipLaunchKernelGGL(
                kernel_fn_hc_parcial_down_silu_bf16,
                dim3(uint32_t(L), 5u), dim3(320), 0, stream,
                parcial_down_opt, down_out, uint32_t(L)
            );
        }
        return int(hipGetLastError());
    }
    // Fallback seguro quando `down_out == nullptr` (pareado com fallback `down == nullptr` em K2).
    if (L <= 4) {
        hipLaunchKernelGGL(
            kernel_fn_hc_norm_down_mfma_splitk5_l4_bf16,
            dim3(20u, 4u, 5u), dim3(256), 0, stream,
            x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_hc_norm_down_mfma_splitk4_bf16<1u>),
            dim3(20u, 4u, 4u), dim3(256), 0, stream,
            x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_hc_norm_down_mfma_splitk4_bf16<2u>),
            dim3(20u, 4u, 4u), dim3(256), 0, stream,
            x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa o Kernel 2 de Hyper-Connections (`w_up [10240, 320] + sigmoid + hc_mix` + `w_inject [4, 10240]` paralelo).
 *
 * @param normed Ponteiro GPU BF16 `[L, 10240]` produzido pelo Kernel 1.
 * @param down Ponteiro GPU BF16 `[L, 320]` (usado em `L == 1`).
 * @param parcial_down_opt Ponteiro GPU FP32 `[20, L, 320]` (obrigatório em `2 <= L <= 4` porque K1 nunca grava
 *                         `down_out` nessa faixa; 20 fatias para `2 <= L <= 4`, 16/20 fatias para `5 <= L <= 32`).
 * @param w_up Peso `input_mix_weight_up` BF16 `[10240, 320]`.
 * @param w_inject Peso opcional `block_inject_weight` BF16 `[4, 10240]` (`nullptr` no mixer final).
 * @param mixed_out Saída BF16 `[L, 2560]`.
 * @param raw_inject_out Saída opcional BF16 `[L, 4]` (`nullptr` quando `w_inject == nullptr`).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Funde redução de `parcial_down` (`<1, 5>` em `L<=4` e `<1|2, 4>` em `L>4`), `silu`, MFMA `w_up`, `sigmoid`,
 *         `hc_mix` e `raw_inject` em 1 launch. A ordem associativa BF16/FP32 difere entre `L == 1` (`fmaf` escalar) e
 *         MFMA `L >= 2` (`((m0+m1)+m2)+m3`) e em relação a `persistente.hsaco`; sem afirmação de igualdade bit-a-bit não medida em silício.
 */
extern "C" int mk_fn_hc_up_mix_inject_bf16(
    const uint16_t* normed,
    const uint16_t* down,
    const float* parcial_down_opt,
    const uint16_t* w_up,
    const uint16_t* w_inject,
    uint16_t* mixed_out,
    uint16_t* raw_inject_out,
    int L,
    void* stream_ptr
) {
    if (!normed || !w_up || !mixed_out || L <= 0 || L > int(kMaxLDec)) return -1;
    if ((w_inject != nullptr) != (raw_inject_out != nullptr)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        if (!down) return -1;
        const uint32_t gx = (w_inject != nullptr) ? 644u : 640u;
        hipLaunchKernelGGL(
            kernel_fn_hc_up_mix_inject_l1_bf16,
            dim3(gx), dim3(256), 0, stream,
            normed, down, w_up, w_inject, mixed_out, raw_inject_out
        );
        return int(hipGetLastError());
    }
    if (!parcial_down_opt && !down) return -1;
    // Contrato fail-loud K1↔K2: em `2 <= L <= 8`, K1 nunca escreve `down_out`, apenas `parcial_down_opt`.
    if (L <= 4 && !parcial_down_opt) return -1;
    if (L <= 8 && !parcial_down_opt) return -1;
    if (down != nullptr) {
        // Frente P2 Ciclo-2: `Block=1024` (Split-K=4, 16 waves/CU), 0 K-loop, 100% cachelines `128 B` em `w_up`,
        // `raw_inject` 1 CTA/token (`160 + L <= 192 CTAs` = 1 onda!). Em `2 <= L <= 8`, reduz `parcial_down_opt`
        // inline em 2 barreiras (`<4u/8u, true>`); em `9 <= L <= 32`, lê `down` pré-reduzido (`<16u/32u, false>`).
        const uint32_t gx_w16 = (w_inject != nullptr) ? (160u + uint32_t(L)) : 160u;
        if (L <= 4) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16<4u, true>),
                dim3(gx_w16), dim3(1024), 0, stream,
                normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
            );
        } else if (L <= 8) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16<8u, true>),
                dim3(gx_w16), dim3(1024), 0, stream,
                normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
            );
        } else if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16<16u, false>),
                dim3(gx_w16), dim3(1024), 0, stream,
                normed, down, nullptr, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16<32u, false>),
                dim3(gx_w16), dim3(1024), 0, stream,
                normed, down, nullptr, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
            );
        }
        return int(hipGetLastError());
    }
    // Fallback seguro quando `down == nullptr` (pareado com fallback `down_out == nullptr` em K1).
    const uint32_t gx = (w_inject != nullptr) ? (160u + 4u * uint32_t(L)) : 160u;
    if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_bf16<1u, 5u>),
            dim3(gx), dim3(512), 0, stream,
            normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_bf16<1u, 4u>),
            dim3(gx), dim3(512), 0, stream,
            normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_hc_up_mix_inject_mfma_bf16<2u, 4u>),
            dim3(gx), dim3(512), 0, stream,
            normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Aplica Gemma RMSNorm BF16 sobre dimensão `D` múltipla de 512 (`D = 2560` ou `D = 10240` no prólogo draft MTP).
 *
 * @param x Entrada GPU BF16 `[L, D]`.
 * @param w Peso Gemma RMSNorm GPU BF16 `[D]`.
 * @param out Saída GPU BF16 `[L, D]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param D Dimensão normalizada (múltiplo de 512, `> 0`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc CUDAGraph-safe, `Occ=4`, 0 spill.
 */
extern "C" int mk_fn_gemma_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* w,
    uint16_t* out,
    int L,
    int D,
    void* stream_ptr
) {
    if (!x || !w || !out || L <= 0 || D <= 0 || (D & 511) != 0) return -1;
    hipLaunchKernelGGL(
        kernel_fn_gemma_rmsnorm_bf16,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, w, out, uint32_t(L), uint32_t(D)
    );
    return int(hipGetLastError());
}

/**
 * Soma broadcast do prólogo draft MTP: `x_d[t, r, d] = bf16(h_fc[t, r, d] + e_fc[t, d])` (`H=2560, HC=10240`).
 *
 * @param h_fc Entrada GPU BF16 `[L, 10240]`.
 * @param e_fc Entrada GPU BF16 `[L, 2560]`.
 * @param x_d_out Saída GPU BF16 `[L, 10240]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc CUDAGraph-safe, `Occ=4`, 0 spill.
 */
extern "C" int mk_fn_draft_somar_h_e_bf16(
    const uint16_t* h_fc,
    const uint16_t* e_fc,
    uint16_t* x_d_out,
    int L,
    void* stream_ptr
) {
    if (!h_fc || !e_fc || !x_d_out || L <= 0 || L > int(kMaxLDec)) return -1;
    hipLaunchKernelGGL(
        kernel_fn_draft_somar_h_e_bf16,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        h_fc, e_fc, x_d_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Executa hash n-gram + gather zero-copy (`ptr_ple_device`, 160 cols) + LUT BF16 da camada 1 PLE em lote.
 *
 * @param ids_ple_ext Tensor GPU `int64 [B, T + 2]`.
 * @param tabela_ple_dev Ponteiro device da tabela PLE Engram (`hipHostGetDevicePointer`, `[N_rows, 160]` uint8).
 * @param lut_bf16 LUT BF16 `[256]`.
 * @param mult_i64,sizes_i64,offs_i64 Constantes de hash PLE em GPU `int64`.
 * @param emb_out_bf16 Saída GPU BF16 `[B * T, 2560]`.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Acessa diretamente a tabela Engram de 47,68 GiB em RAM zero-copy sem duplicar 1 byte na HBM3.
 */
extern "C" int mk_fn_ple_hash_gather_batched_bf16(
    const int64_t* ids_ple_ext,
    const uint8_t* tabela_ple_dev,
    const uint16_t* lut_bf16,
    const int64_t* mult_i64,
    const int64_t* sizes_i64,
    const int64_t* offs_i64,
    uint16_t* emb_out_bf16,
    int B,
    int T,
    void* stream_ptr
) {
    if (!ids_ple_ext || !tabela_ple_dev || !lut_bf16 || !mult_i64 || !sizes_i64 || !offs_i64 ||
        !emb_out_bf16 || B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    const uint64_t total_wh = uint64_t(B * T) * 16u;
    const uint32_t gx = uint32_t((total_wh + 3u) >> 2);
    hipLaunchKernelGGL(
        kernel_fn_ple_hash_gather_batched_bf16,
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ple_ext, tabela_ple_dev, lut_bf16, mult_i64, sizes_i64, offs_i64,
        emb_out_bf16, uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa hash n-gram + gather híbrido `0-ULP` (HBM3 + cauda RAM zero-copy) da tabela PLE em lote (`B * T <= 32`).
 *
 * @param ids_ple_ext Tensor GPU `int64 [B, T + 2]` (`2` tokens de contexto + `T` novos por requisição).
 * @param tabela_ple_hbm3_dev Prefixo FP8 residente em HBM3 `[linhas_hbm3, 160]` (`nullptr` permitido se `linhas_hbm3 == 0`).
 * @param tabela_ple_host_cauda_dev Cauda FP8 em RAM zero-copy `[total_linhas - linhas_hbm3, 160]` (`nullptr` se `100%` HBM3).
 * @param lut_bf16 LUT de dequantização BF16 `[256]`.
 * @param mult_i64,sizes_i64,offs_i64 Metadados de hash PLE da camada 1.
 * @param emb_out_bf16 Saída BF16 `[B * T, 2560]`.
 * @param total_linhas Total de linhas físicas da tabela PLE (`320.001.536` no Flash-Next).
 * @param linhas_hbm3 Quantidade de linhas iniciais `[0, linhas_hbm3)` residentes em HBM3 (`0 <= linhas_hbm3 <= total_linhas`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Export opcional retrocompatível com ABI v8; `0-ULP` bit-idêntico a `mk_fn_ple_hash_gather_batched_bf16`.
 */
extern "C" int mk_fn_ple_hash_gather_hibrido_batched_bf16(
    const int64_t* ids_ple_ext,
    const uint8_t* tabela_ple_hbm3_dev,
    const uint8_t* tabela_ple_host_cauda_dev,
    const uint16_t* lut_bf16,
    const int64_t* mult_i64,
    const int64_t* sizes_i64,
    const int64_t* offs_i64,
    uint16_t* emb_out_bf16,
    uint64_t total_linhas,
    uint64_t linhas_hbm3,
    int B,
    int T,
    void* stream_ptr
) {
    if (!ids_ple_ext || !lut_bf16 || !mult_i64 || !sizes_i64 || !offs_i64 || !emb_out_bf16 ||
        total_linhas == 0ULL || linhas_hbm3 > total_linhas ||
        (linhas_hbm3 > 0ULL && !tabela_ple_hbm3_dev) ||
        (linhas_hbm3 < total_linhas && !tabela_ple_host_cauda_dev) ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    const uint64_t total_wh = uint64_t(B * T) * 16u;
    const uint32_t gx = uint32_t((total_wh + 3u) >> 2);
    hipLaunchKernelGGL(
        kernel_fn_ple_hash_gather_hibrido_batched_bf16,
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ple_ext, tabela_ple_hbm3_dev, tabela_ple_host_cauda_dev,
        lut_bf16, mult_i64, sizes_i64, offs_i64, emb_out_bf16,
        total_linhas, linhas_hbm3, uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa PLE gate/norm + conv1d dilatada + SiLU + soma residual in-place em lote (`H=2560, HC=10240`).
 *
 * @param x_hc Resíduo HC BF16 `[B * T, 10240]` atualizado in-place.
 * @param key_in,val_in Projeções `key_proj [B * T, 10240]` e `value_proj [B * T, 2560]`.
 * @param w_norm_key,w_norm_query,w_norm_conv,w_conv Pesos da camada 1 PLE.
 * @param conv_slot_ptrs Vetor GPU `uint64 [B]` de ponteiros para `ple_conv_state[slot_r]`.
 * @param gated_scratch Buffer temporário BF16 `[B * T, 10240]`.
 * @param ent_conv_out Saída BF16 `[B, 10240, 9 + T]` preservada para commit/rollback exato.
 * @param ple_conv_stride Stride de colunas de `ple_conv_state` no pool compartilhado (`16` no Flash-Next).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Lê diretamente as colunas `0..8` de `ple_conv_state[slot_r]` respeitando `ple_conv_stride >= 9`.
 */
extern "C" int mk_fn_ple_decode_batched_bf16(
    uint16_t* x_hc,
    const uint16_t* key_in,
    const uint16_t* val_in,
    const uint16_t* w_norm_key,
    const uint16_t* w_norm_query,
    const uint16_t* w_norm_conv,
    const uint16_t* w_conv,
    const uint64_t* conv_slot_ptrs,
    uint16_t* gated_scratch,
    uint16_t* ent_conv_out,
    int ple_conv_stride,
    int B,
    int T,
    void* stream_ptr
) {
    if (!x_hc || !key_in || !val_in || !w_norm_key || !w_norm_query || !w_norm_conv || !w_conv ||
        !conv_slot_ptrs || !gated_scratch || !ent_conv_out || ple_conv_stride < 9 ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t L = uint32_t(B * T);
    hipLaunchKernelGGL(
        kernel_fn_ple_gate_norm_batched_bf16,
        dim3(L * 4u), dim3(256), 0, stream,
        x_hc, key_in, val_in, w_norm_key, w_norm_query, w_norm_conv, conv_slot_ptrs,
        gated_scratch, ent_conv_out, uint32_t(ple_conv_stride), uint32_t(B), uint32_t(T)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_fn_ple_conv_silu_res_batched_bf16,
        dim3(40u, L), dim3(256), 0, stream,
        x_hc, gated_scratch, ent_conv_out, w_conv, x_hc, uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa conv1d+SiLU + recorrência DeltaNet (`H_V=48, H_K=16, D=128`) + RMSNorm*sigmoid(z) em lote para `B` slots.
 *
 * @param qkvzba Entrada projetada BF16 `[B * T, 16480]`.
 * @param conv_out_scratch Buffer intermediário BF16 `[B * T, 10240]`.
 * @param conv_ptrs Vetor GPU `uint64 [B]` de ponteiros para `conv_state[layer][slot_r]`.
 * @param s_ptrs Vetor GPU `uint64 [B]` de ponteiros para `replayssm.ckpt[layer][slot_r]` (`[48, 128, 128]` FP32).
 * @param s_snaps_opt Buffer opcional FP32 `[B, T_cap, 48, 128, 128]` para rollback exato por slot.
 * @param w_conv,a_log,dt_bias,w_norm Pesos da camada GDN.
 * @param gated_out Saída BF16 `[B * T, 6144]` pronta para `mk_fn_out_proj_hc_injetar_bf16`.
 * @param gdn_conv_stride Stride de colunas de `conv_state` no pool compartilhado (`10` no Flash-Next).
 * @param T_cap Capacidade de snapshots por requisição em `s_snaps_opt` (`>= T - 1` quando `s_snaps_opt != nullptr`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Compartilha 100% dos pools `conv_state` e `replayssm.ckpt` com `persistente.hsaco`. Melhor de dois mundos v9:
 *         `SPLIT_DV=6/3/2` em `B=1/2/3` (`288` CTAs = `94,7%` das 304 CUs, 4 barreiras/token + epílogo in-place L2 `0 B` LDS `Occ=8`)
 *         e single-launch `float4` (`Block=512, Occ>=2`) em `B >= 4`, 100% DPP (`0 ds_bpermute`), `<= 128 VGPRs`, `0` spill.
 */
extern "C" int mk_fn_gdn_passo_batched_bf16(
    const uint16_t* qkvzba,
    uint16_t* conv_out_scratch,
    const uint64_t* conv_ptrs,
    const uint64_t* s_ptrs,
    float* s_snaps_opt,
    const uint16_t* w_conv,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* w_norm,
    uint16_t* gated_out,
    int gdn_conv_stride,
    int T_cap,
    int B,
    int T,
    void* stream_ptr
) {
    (void)conv_out_scratch;
    if (!qkvzba || !conv_ptrs || !s_ptrs || !w_conv || !a_log ||
        !dt_bias || !w_norm || !gated_out || gdn_conv_stride < 3 || T_cap < 0 ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if (T > 1 && (!s_snaps_opt || T_cap < T - 1)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (B <= 3) {
        if (B == 1) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gdn_passo_fundido_splitdv_bf16<6u>),
                dim3(kGdnHv, 1u, 6u), dim3(256), 0, stream,
                qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs, s_snaps_opt,
                gated_out, uint32_t(gdn_conv_stride), uint32_t(T_cap), 1u, uint32_t(T)
            );
        } else if (B == 2) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gdn_passo_fundido_splitdv_bf16<3u>),
                dim3(kGdnHv, 2u, 3u), dim3(512), 0, stream,
                qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs, s_snaps_opt,
                gated_out, uint32_t(gdn_conv_stride), uint32_t(T_cap), 2u, uint32_t(T)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gdn_passo_fundido_splitdv_bf16<2u>),
                dim3(kGdnHv, uint32_t(B), 2u), dim3(512), 0, stream,
                qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs, s_snaps_opt,
                gated_out, uint32_t(gdn_conv_stride), uint32_t(T_cap), uint32_t(B), uint32_t(T)
            );
        }
        const hipError_t err1 = hipGetLastError();
        if (err1 != hipSuccess) return int(err1);
        const uint32_t L = uint32_t(B) * uint32_t(T);
        hipLaunchKernelGGL(
            kernel_fn_gdn_rmsnorm_gate_inplace_bf16,
            dim3(kGdnHv, L), dim3(64), 0, stream,
            qkvzba, w_norm, gated_out, L
        );
        return int(hipGetLastError());
    }
    hipLaunchKernelGGL(
        kernel_fn_gdn_passo_fundido_batched_bf16,
        dim3(kGdnHv, uint32_t(B)), dim3(512), 0, stream,
        qkvzba, conv_ptrs, w_conv, a_log, dt_bias, w_norm, s_ptrs, s_snaps_opt,
        gated_out, uint32_t(gdn_conv_stride), uint32_t(T_cap), uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa atenção QSA completa multi-slot (`HQ=24, HKV=2, D=256`) em lote: `norm+rope+scatter+pool` fundido,
 * `indexer+radix_top512` opcional (`eh_longo != 0`) e `splitkv + sigmoid(gate)`.
 *
 * @param qkv,idx_qk Projeções BF16 `[B * T, 13312]` e `[B * T, 640]`.
 * @param w_q_norm,w_k_norm,w_iq_norm,w_k_ln Pesos Gemma RMSNorm da camada QSA.
 * @param cos_cache,sin_cache Tabelas RoPE BF16 `[max_rope_pos, 32]`.
 * @param paginas_por_req Tabela paginada GPU `int64 [B, pag_stride]`.
 * @param pos_por_req Posição inicial lógica GPU `int32 [B]`.
 * @param mrope_delta_por_req Deslocamento M-RoPE assinado GPU `int32 [B]` (opcional).
 * @param q_rope_scratch,iq_rope_scratch Buffers intermediários BF16 `[B * T, 24, 256]` e `[B * T, 4, 128]`.
 * @param k_cache,v_cache,raw_key_cache,comp_key_cache Pools físicos paginados QSA compartilhados.
 * @param scores_scratch,top_g_scratch Buffers do indexer (`[B * T, g_stride]` FP32 e `[B * T, k_top]` `int64`).
 * @param tmp_o_scratch,tmp_ml_scratch Buffers parciais Split-KV FP32 (`[L, 24, 16, 256]` e `[L, 24, 16, 2]`).
 * @param gated_out Saída BF16 `[B * T, 6144]` pronta para `mk_fn_out_proj_hc_injetar_bf16`.
 * @param rope_desl Deslocamento base assinado (`0` target, `1` draft).
 * @param max_rope_pos Limite superior da tabela RoPE.
 * @param pag_stride Stride de colunas em `paginas_por_req`.
 * @param g_stride Stride em grupos por token em `scores_scratch`.
 * @param k_top Quantidade de grupos Top-K (`512` quando `eh_longo > 0`).
 * @param eh_longo `< 0` = QSA denso 1-pass `T6-Flash` (sem `tmp_o`/`tmp_ml` nem `combinar_gate`); `0` = Split-KV denso; `> 0` = Indexer paginado Radix Top-512 + Split-KV esparso.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc 100% CUDAGraph-safe e compatível com lotes mistos curto+longo e `mrope_delta` negativo/positivo.
 *         Seleção adaptativa zero-VRAM de `NSPLIT` no caminho esparso (`eh_longo != 0`, buffer scratch com `512` slices)
 *         pelo total `L = B * T` (`L <= 8 -> 64`, `9 <= L <= 16 -> 32`, `L > 16 -> 16`, garantindo `L * NSPLIT <= 512`):
 *         logo qualquer bucket com `L <= 8` (`B=1 T=1..8`, `B=2 T=4`, `B=8 T=1`) executa `NSPLIT=64` (100% bit-idêntico
 *         entre todos os modos greedy/MTP3/Lookup/DFlash2 de `B=1`), enquanto buckets com `L > 8` (`B=2 T=8`,
 *         `B=4 T=4`, `B=8 T=4`) usam `NSPLIT=32/16` dentro do contrato associativo FP32 `D-R28-4` (equivalente aos
 *         demais kernels batched por `L`).
 *         As guardas device em `pag_stride` (`p_log >= pag_stride`, `g_lim_pag = pag_stride << 2`, `max_toks_pag`)
 *         são proteção defensiva complementar dentro de HIP Graph (onde não há exceção de device); o host Python
 *         valida fail-loud `pos_atual + t_passo <= colunas_qsa * PAGINA_QSA` antes do H2D.
 */
template <bool CAUDA_POR_SLOT>
static int lancar_fn_qsa_batched_impl(
    const uint16_t* qkv,
    const uint16_t* idx_qk,
    const uint16_t* w_q_norm,
    const uint16_t* w_k_norm,
    const uint16_t* w_iq_norm,
    const uint16_t* w_k_ln,
    const uint16_t* cos_cache,
    const uint16_t* sin_cache,
    const int64_t* paginas_por_req,
    const int32_t* pos_por_req,
    const int32_t* mrope_delta_por_req,
    uint16_t* q_rope_scratch,
    uint16_t* iq_rope_scratch,
    uint16_t* k_cache,
    uint16_t* v_cache,
    uint16_t* raw_key_cache,
    uint16_t* comp_key_cache,
    float* scores_scratch,
    int64_t* top_g_scratch,
    float* tmp_o_scratch,
    float* tmp_ml_scratch,
    uint16_t* gated_out,
    int32_t rope_desl,
    int32_t max_rope_pos,
    int pag_stride,
    int g_stride,
    int k_top,
    int eh_longo,
    int B,
    int T,
    const int32_t* slot_ids_por_req,
    int n_slots_fis,
    void* stream_ptr
) {
    if (!qkv || !idx_qk || !w_q_norm || !w_k_norm || !w_iq_norm || !w_k_ln ||
        !cos_cache || !sin_cache || !paginas_por_req || !pos_por_req ||
        !q_rope_scratch || !iq_rope_scratch || !k_cache || !v_cache || !raw_key_cache || !comp_key_cache ||
        !gated_out ||
        (eh_longo >= 0 && (!tmp_o_scratch || !tmp_ml_scratch)) ||
        max_rope_pos <= 0 || pag_stride <= 0 || B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if constexpr (CAUDA_POR_SLOT) {
        if (!slot_ids_por_req || n_slots_fis <= 0) {
            return -1;
        }
    }
    if (eh_longo > 0 && (!scores_scratch || !top_g_scratch || g_stride <= 0 || k_top <= 0)) {
        return -1;
    }

    const uint32_t L = uint32_t(B * T);
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_fn_qsa_norm_rope_scatter_pool_lote_bf16<CAUDA_POR_SLOT>),
        dim3(L, 31u), dim3(256), 0, stream,
        qkv, idx_qk, w_q_norm, w_k_norm, w_iq_norm, w_k_ln, cos_cache, sin_cache,
        paginas_por_req, pos_por_req, mrope_delta_por_req,
        q_rope_scratch, iq_rope_scratch, k_cache, v_cache, raw_key_cache, comp_key_cache,
        rope_desl, uint32_t(max_rope_pos), uint32_t(pag_stride), uint32_t(B), uint32_t(T),
        slot_ids_por_req, CAUDA_POR_SLOT ? uint32_t(n_slots_fis) : 0u
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    if (eh_longo > 0) {
        if (B >= 2 && T <= 4 && L <= 32u) {
            hipLaunchKernelGGL(
                kernel_fn_qsa_indexer_scores_cow_lote_bf16,
                dim3(1216u), dim3(256), 0, stream,
                iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
            );
        } else {
            const uint32_t gx_idx = 1216u / uint32_t(B);
            const bool usar_nt_comp = (rope_desl == 0);
            if (T == 1) {
                if (usar_nt_comp) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kernel_fn_qsa_indexer_scores_batched<1u, true>),
                        dim3(gx_idx, uint32_t(B)), dim3(256), 0, stream,
                        iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                        uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kernel_fn_qsa_indexer_scores_batched<1u, false>),
                        dim3(gx_idx, uint32_t(B)), dim3(256), 0, stream,
                        iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                        uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
                    );
                }
            } else if (T <= 4) {
                if (usar_nt_comp) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kernel_fn_qsa_indexer_scores_batched<4u, true>),
                        dim3(gx_idx, uint32_t(B)), dim3(256), 0, stream,
                        iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                        uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kernel_fn_qsa_indexer_scores_batched<4u, false>),
                        dim3(gx_idx, uint32_t(B)), dim3(256), 0, stream,
                        iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                        uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
                    );
                }
            } else {
                // `T_CAP == 8u` (106 VGPRs -> máx 2 CTAs/CU = 608 CTAs/onda): 1 onda exata elimina -0,98 us de tail wave!
                const uint32_t gx_idx_t8 = 608u / uint32_t(B);
                if (usar_nt_comp) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kernel_fn_qsa_indexer_scores_batched<8u, true>),
                        dim3(gx_idx_t8, uint32_t(B)), dim3(256), 0, stream,
                        iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                        uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kernel_fn_qsa_indexer_scores_batched<8u, false>),
                        dim3(gx_idx_t8, uint32_t(B)), dim3(256), 0, stream,
                        iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                        uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
                    );
                }
            }
        }
        err = hipGetLastError();
        if (err != hipSuccess) return int(err);

        if (L >= 16u && k_top <= 512 && (reinterpret_cast<uintptr_t>(scores_scratch) & 15u) == 0u &&
            (uint32_t(g_stride) & 3u) == 0u && uint32_t(g_stride) <= 131072u) {
            uint32_t* const radix_scratch_u32 = reinterpret_cast<uint32_t*>(tmp_o_scratch);
            hipLaunchKernelGGL(
                kernel_fn_qsa_radix_top512_sharded_fase1,
                dim3(kFnQsaRadixShards, L), dim3(512), 0, stream,
                scores_scratch, pos_por_req, radix_scratch_u32, top_g_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                kernel_fn_qsa_radix_top512_sharded_fase2,
                dim3(L), dim3(1024), 0, stream,
                radix_scratch_u32, top_g_scratch, L, uint32_t(k_top)
            );
        } else {
            hipLaunchKernelGGL(
                kernel_fn_qsa_radix_top512_batched,
                dim3(L), dim3(1024), 0, stream,
                scores_scratch, pos_por_req, top_g_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride), uint32_t(k_top)
            );
        }
        err = hipGetLastError();
        if (err != hipSuccess) return int(err);
    }

    if (eh_longo > 0) {
        if (L <= 8u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched<64u>),
                dim3(64u, kQsaHkv, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                top_g_scratch, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_combinar_gate_bf16<64u>),
                dim3(kQsaHq, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else if (L <= 16u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched<32u>),
                dim3(32u, kQsaHkv, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                top_g_scratch, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_combinar_gate_bf16<32u>),
                dim3(kQsaHq, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched<16u>),
                dim3(kQsaNSplit, kQsaHkv, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                top_g_scratch, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_combinar_gate_bf16<16u>),
                dim3(kQsaHq, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        }
    } else if (eh_longo < 0) {
        hipLaunchKernelGGL(
            kernel_fn_qsa_curto_1pass_gate_batched_bf16,
            dim3(kQsaHq, L), dim3(512), 0, stream,
            q_rope_scratch, k_cache, v_cache, paginas_por_req,
            pos_por_req, qkv, gated_out,
            uint32_t(pag_stride), uint32_t(B), uint32_t(T)
        );
        return int(hipGetLastError());
    } else {
        if (L <= 8u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched<64u, true>),
                dim3(64u, kQsaHkv, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                nullptr, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), 0u
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_combinar_gate_bf16<64u>),
                dim3(kQsaHq, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else if (L <= 16u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched<32u, true>),
                dim3(32u, kQsaHkv, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                nullptr, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), 0u
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_combinar_gate_bf16<32u>),
                dim3(kQsaHq, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched<16u, true>),
                dim3(kQsaNSplit, kQsaHkv, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                nullptr, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), 0u
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_qsa_splitkv_combinar_gate_bf16<16u>),
                dim3(kQsaHq, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        }
    }
}

extern "C" int mk_fn_qsa_batched_bf16(
    const uint16_t* qkv,
    const uint16_t* idx_qk,
    const uint16_t* w_q_norm,
    const uint16_t* w_k_norm,
    const uint16_t* w_iq_norm,
    const uint16_t* w_k_ln,
    const uint16_t* cos_cache,
    const uint16_t* sin_cache,
    const int64_t* paginas_por_req,
    const int32_t* pos_por_req,
    const int32_t* mrope_delta_por_req,
    uint16_t* q_rope_scratch,
    uint16_t* iq_rope_scratch,
    uint16_t* k_cache,
    uint16_t* v_cache,
    uint16_t* raw_key_cache,
    uint16_t* comp_key_cache,
    float* scores_scratch,
    int64_t* top_g_scratch,
    float* tmp_o_scratch,
    float* tmp_ml_scratch,
    uint16_t* gated_out,
    int32_t rope_desl,
    int32_t max_rope_pos,
    int pag_stride,
    int g_stride,
    int k_top,
    int eh_longo,
    int B,
    int T,
    void* stream_ptr
) {
    return lancar_fn_qsa_batched_impl<false>(
        qkv, idx_qk, w_q_norm, w_k_norm, w_iq_norm, w_k_ln, cos_cache, sin_cache,
        paginas_por_req, pos_por_req, mrope_delta_por_req,
        q_rope_scratch, iq_rope_scratch, k_cache, v_cache, raw_key_cache, comp_key_cache,
        scores_scratch, top_g_scratch, tmp_o_scratch, tmp_ml_scratch, gated_out,
        rope_desl, max_rope_pos, pag_stride, g_stride, k_top, eh_longo, B, T,
        nullptr, 0, stream_ptr
    );
}

/**
 * Variante `0-ULP` de `mk_fn_qsa_batched_bf16` com buffer circular de cauda por slot `raw_key_cache [n_slots_fis, 64, 128]`.
 *
 * @param slot_ids_por_req Vetor GPU `int32 [B]` com o slot físico de cada requisição (`-1` = dummy; OOB = `0x7FC0`).
 * @param n_slots_fis Quantidade de slots físicos em `raw_key_cache`.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Elimina `3,25 GiB` de HBM3 paginada e `-10,81%` de Tier-2 RAM no Flash-Next `B=1..8`.
 */
extern "C" int mk_fn_qsa_batched_cauda_bf16(
    const uint16_t* qkv,
    const uint16_t* idx_qk,
    const uint16_t* w_q_norm,
    const uint16_t* w_k_norm,
    const uint16_t* w_iq_norm,
    const uint16_t* w_k_ln,
    const uint16_t* cos_cache,
    const uint16_t* sin_cache,
    const int64_t* paginas_por_req,
    const int32_t* pos_por_req,
    const int32_t* mrope_delta_por_req,
    uint16_t* q_rope_scratch,
    uint16_t* iq_rope_scratch,
    uint16_t* k_cache,
    uint16_t* v_cache,
    uint16_t* raw_key_cache,
    uint16_t* comp_key_cache,
    float* scores_scratch,
    int64_t* top_g_scratch,
    float* tmp_o_scratch,
    float* tmp_ml_scratch,
    uint16_t* gated_out,
    int32_t rope_desl,
    int32_t max_rope_pos,
    int pag_stride,
    int g_stride,
    int k_top,
    int eh_longo,
    int B,
    int T,
    const int32_t* slot_ids_por_req,
    int n_slots_fis,
    void* stream_ptr
) {
    return lancar_fn_qsa_batched_impl<true>(
        qkv, idx_qk, w_q_norm, w_k_norm, w_iq_norm, w_k_ln, cos_cache, sin_cache,
        paginas_por_req, pos_por_req, mrope_delta_por_req,
        q_rope_scratch, iq_rope_scratch, k_cache, v_cache, raw_key_cache, comp_key_cache,
        scores_scratch, top_g_scratch, tmp_o_scratch, tmp_ml_scratch, gated_out,
        rope_desl, max_rope_pos, pag_stride, g_stride, k_top, eh_longo, B, T,
        slot_ids_por_req, n_slots_fis, stream_ptr
    );
}

/**
 * Roteamento Top-10 (`E=512`) + Softmax FP32 + Agrupamento em tarefas MoE (`cnt <= 16`) em 1 CTA sem `bincount`.
 *
 * @param proj_gate Saída da projeção `gate.weight` BF16 `[L, stride_proj]` (`stride_proj >= 512`, tipicamente `513`).
 * @param tok_ord_out,w_ord_out Rotas ordenadas por expert (`int64 [L*10]` e `float [L*10]`).
 * @param tarefas_e_out,tarefas_m0_out,tarefas_cnt_out Descritores de tarefas MoE (`int32 [max_blocos]`).
 * @param n_tarefas_out Ponteiro GPU `int32 [1]` recebendo a contagem exata de blocos ativos.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stride_proj Stride de colunas em `proj_gate` (`513`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Especializa `<64, 256>` (`L <= 4`), `<32, 256>` (`5..8`), `<64, 1024>` (`9..16`) e `<32, 1024>` (`17..32`),
 *         chave `uint32_t` (`v_max_u32`), softmax 10× paralelo em lanes `0..9`, 0 `atomicAdd`, 0 spill.
 */
extern "C" int mk_fn_moe_rotear_agrupar(
    const uint16_t* proj_gate,
    int64_t* tok_ord_out,
    float* w_ord_out,
    int32_t* tarefas_e_out,
    int32_t* tarefas_m0_out,
    int32_t* tarefas_cnt_out,
    int32_t* n_tarefas_out,
    int L,
    int stride_proj,
    void* stream_ptr
) {
    if (!proj_gate || !tok_ord_out || !w_ord_out || !tarefas_e_out || !tarefas_m0_out ||
        !tarefas_cnt_out || !n_tarefas_out || L <= 0 || L > int(kMaxLDec) || stride_proj < int(kMoeExperts)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_agrupar<64u, 256u>),
            dim3(1u), dim3(256), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            uint32_t(L), uint32_t(stride_proj)
        );
    } else if (L <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_agrupar<64u, 512u>),
            dim3(1u), dim3(512), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            uint32_t(L), uint32_t(stride_proj)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_agrupar<64u, 1024u>),
            dim3(1u), dim3(1024), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            uint32_t(L), uint32_t(stride_proj)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_agrupar<32u, 1024u>),
            dim3(1u), dim3(1024), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            uint32_t(L), uint32_t(stride_proj)
        );
    }
    return int(hipGetLastError());
}

/**
 * Funde `shared_silu_mul [I=640]` + `quant_a 1×128 FP8 E4M3FNUZ [K=2560]` em 1 único launch (`Occ=4`).
 *
 * @param sh_gu Saída de `shared_expert.gate_up_proj` BF16 `[L, stride_shgu]` (`stride_shgu >= 1280`).
 * @param sh_act_out Saída ativada BF16 `[L, 640]`.
 * @param mixed_bf16 Entrada misturada HC BF16 `[L, 2560]`.
 * @param a_fp8_out Saída quantizada FP8 E4M3FNUZ `uint8 [L, 2560]`.
 * @param sa_out Escalas por bloco 1×128 `float [L, 20]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stride_shgu Stride de colunas em `sh_gu` (`1280`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc `Grid = 6 * L`, 0 LDS, 0 spill.
 */
extern "C" int mk_fn_moe_shared_silu_e_quant_a_bf16(
    const uint16_t* sh_gu,
    uint16_t* sh_act_out,
    const uint16_t* mixed_bf16,
    uint8_t* a_fp8_out,
    float* sa_out,
    int L,
    int stride_shgu,
    void* stream_ptr
) {
    if (!sh_gu || !sh_act_out || !mixed_bf16 || !a_fp8_out || !sa_out ||
        L <= 0 || L > int(kMaxLDec) || stride_shgu < int(2u * kMoeInter)) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_fn_moe_shared_silu_e_quant_a_bf16,
        dim3(uint32_t(6 * L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out, uint32_t(L), uint32_t(stride_shgu)
    );
    return int(hipGetLastError());
}

/**
 * Macro-kernel MoE fundido: executa `rotear_agrupar` (CTA 0) em paralelo com `shared_silu_mul + quant_a` (CTAs 1..6*L).
 *
 * @param proj_gate Saída de `gate.weight` BF16 `[L, stride_proj]` (`stride_proj >= 512`, tipicamente `513`).
 * @param tok_ord_out,w_ord_out Rotas ordenadas por expert (`int64 [L*10]` e `float [L*10]`).
 * @param tarefas_e_out,tarefas_m0_out,tarefas_cnt_out Descritores de tarefas MoE (`int32 [max_blocos]`).
 * @param n_tarefas_out Ponteiro GPU `int32 [1]` recebendo a contagem exata de blocos ativos.
 * @param sh_gu Saída de `shared_expert.gate_up_proj` BF16 `[L, stride_shgu]` (`1280`).
 * @param sh_act_out Saída ativada BF16 `[L, 640]`.
 * @param mixed_bf16 Entrada misturada HC BF16 `[L, 2560]`.
 * @param a_fp8_out Saída quantizada FP8 E4M3FNUZ `uint8 [L, 2560]`.
 * @param sa_out Escalas por bloco 1×128 `float [L, 20]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stride_proj Stride de colunas em `proj_gate` (`513`).
 * @param stride_shgu Stride de colunas em `sh_gu` (`1280`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Esconde 100% da latência de `shared_silu + quant_a` nas CUs ociosas durante o roteador, eliminando 49 launches/passo.
 */
extern "C" int mk_fn_moe_rotear_silu_quant_a(
    const uint16_t* proj_gate,
    int64_t* tok_ord_out,
    float* w_ord_out,
    int32_t* tarefas_e_out,
    int32_t* tarefas_m0_out,
    int32_t* tarefas_cnt_out,
    int32_t* n_tarefas_out,
    const uint16_t* sh_gu,
    uint16_t* sh_act_out,
    const uint16_t* mixed_bf16,
    uint8_t* a_fp8_out,
    float* sa_out,
    int L,
    int stride_proj,
    int stride_shgu,
    void* stream_ptr
) {
    if (!proj_gate || !tok_ord_out || !w_ord_out || !tarefas_e_out || !tarefas_m0_out ||
        !tarefas_cnt_out || !n_tarefas_out || !sh_gu || !sh_act_out || !mixed_bf16 ||
        !a_fp8_out || !sa_out || L <= 0 || L > int(kMaxLDec) ||
        stride_proj < int(kMoeExperts) || stride_shgu < int(2u * kMoeInter)) {
        return -1;
    }
    const uint32_t gx = uint32_t(1 + 6 * L);
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_silu_quant_a<64u, 256u>),
            dim3(gx), dim3(256), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uint32_t(L), uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    } else if (L <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_silu_quant_a<64u, 512u>),
            dim3(gx), dim3(512), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uint32_t(L), uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_silu_quant_a<64u, 1024u>),
            dim3(gx), dim3(1024), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uint32_t(L), uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_rotear_silu_quant_a<32u, 1024u>),
            dim3(gx), dim3(1024), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uint32_t(L), uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa MoE Gate+Up+SiLU+Quant FP8 MFMA indireto sobre `w13_weight [512, 1280, 2560]` (`shuffle16x16`).
 *
 * @param mixed_fp8,s_mixed Entrada quantizada `uint8 [L, 2560]` e escalas `float [L, 20]`.
 * @param tok_ord Mapeamento `int64 [R]` de rota para token `0..L-1`.
 * @param w13_banco,s13_banco Bancos HBM3 compartilhados `[512, 1280, 2560]` e `[512, 10, 20]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param inter_fp8,s_inter Saída intermediária quantizada `uint8 [R, 640]` e escalas `float [R, 5]`.
 * @param max_blocos Limite superior de `gridDim.y` (`R = L * 10`, `max_blocos <= 320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Despacha `sk8` balanceado 4×4 (`Block=1024`, 16 KiB LDS) para `max_blocos <= 40` (`L <= 4`),
 *         `sk4` contíguo (`Block=512, Occ=2`) para `40 < max_blocos <= 320` (`L <= 32`) e `sk2` contíguo (`Block=256, Occ=4`) acima.
 */
extern "C" int mk_fn_moe_decode_gate_up_indireto_fp8(
    const uint8_t* mixed_fp8,
    const float* s_mixed,
    const int64_t* tok_ord,
    const uint8_t* w13_banco,
    const float* s13_banco,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    uint8_t* inter_fp8,
    float* s_inter,
    int max_blocos,
    void* stream_ptr
) {
    if (!mixed_fp8 || !s_mixed || !tok_ord || !w13_banco || !s13_banco ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr ||
        !inter_fp8 || !s_inter || max_blocos <= 0) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 40) {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_gate_up_sk8_fp8,
            dim3(5u, uint32_t(max_blocos)), dim3(1024), 0, stream,
            mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, inter_fp8, s_inter
        );
    } else if (max_blocos <= 320) {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_gate_up_sk4_fp8,
            dim3(5u, uint32_t(max_blocos)), dim3(512), 0, stream,
            mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, inter_fp8, s_inter
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_gate_up_fp8,
            dim3(5u, uint32_t(max_blocos)), dim3(256), 0, stream,
            mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, inter_fp8, s_inter
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa MoE Gate+Up+SiLU FP8 indireto Split-N=40 × Split-K=5 gravando `inter_f32 [R, 640]` (FP32 residente em L2).
 *
 * @param mixed_fp8,s_mixed Entrada quantizada `uint8 [L, 2560]` e escalas `float [L, 20]`.
 * @param tok_ord Mapeamento `int64 [R]` de rota para token `0..L-1`.
 * @param w13_banco,s13_banco Bancos HBM3 compartilhados `[512, 1280, 2560]` (`shuffle16x16`) e `[512, 10, 20]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param inter_f32 Buffer FP32 dedicado `[R, 640]` (`R <= 40`) consumido diretamente por `mk_fn_moe_decode_down_scatter_n64_f32_fp8`.
 * @param max_blocos Limite superior de `gridDim.y` (`1 <= max_blocos <= 40`, condizente com `L <= 4` e `4 * kMoeTopK = 40` linhas de `moe_inter_f32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing de buffers, ou código `hipError_t`.
 * @llmdoc Salto v10 (ABI v3): lança `kernel_fn_moe_decode_gate_up_sn40_sk5_fp8` (`Grid=(40, max_blocos)`, `Block=320`,
 *         2.560 B LDS `Occ=4`, `<= 128 VGPRs`, 0 spill) saturando 100% das 304 CUs em `B=1` e eliminando a quantização
 *         separada de `inter_fp8`. Restringe `max_blocos <= 40` (`L_max = (max_blocos + kMoeTopK - 1) / kMoeTopK <= 4`)
 *         e valida fail-loud contra aliasing entre `inter_f32` (`max_blocos * 640 * 4` B) e todos os `L_max` tokens de
 *         `mixed_fp8` (`L_max * 2560` B) e `s_mixed` (`L_max * 20 * 4` B), além de `tok_ord`, `tarefas_*` e `n_tarefas_ptr`.
 */
extern "C" int mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8(
    const uint8_t* mixed_fp8,
    const float* s_mixed,
    const int64_t* tok_ord,
    const uint8_t* w13_banco,
    const float* s13_banco,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* inter_f32,
    int max_blocos,
    void* stream_ptr
) {
    if (!mixed_fp8 || !s_mixed || !tok_ord || !w13_banco || !s13_banco ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr ||
        !inter_f32 || max_blocos <= 0 || max_blocos > 40) {
        return -1;
    }
    const uint64_t L_max = uint64_t((max_blocos + int(kMoeTopK) - 1) / int(kMoeTopK));
    const uint64_t out0 = uint64_t(reinterpret_cast<uintptr_t>(inter_f32));
    const uint64_t out1 = out0 + uint64_t(max_blocos) * uint64_t(kMoeInter) * sizeof(float);
    if (out1 < out0) return -1;
    auto sobrepoe = [&](const void* ptr, uint64_t bytes) -> bool {
        const uint64_t p0 = uint64_t(reinterpret_cast<uintptr_t>(ptr));
        const uint64_t p1 = p0 + bytes;
        return (p1 < p0) || (out0 < p1 && p0 < out1);
    };
    if (sobrepoe(mixed_fp8, L_max * uint64_t(kOculto)) ||
        sobrepoe(s_mixed, L_max * uint64_t(kOculto / 128u) * sizeof(float)) ||
        sobrepoe(tok_ord, uint64_t(max_blocos) * sizeof(int64_t)) ||
        sobrepoe(tarefas_e, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe(tarefas_m0, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe(tarefas_cnt, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe(n_tarefas_ptr, sizeof(int32_t))) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_fn_moe_decode_gate_up_sn40_sk5_fp8,
        dim3(40u, uint32_t(max_blocos)), dim3(320), 0, stream,
        mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, inter_f32
    );
    return int(hipGetLastError());
}

/**
 * Executa MoE Down FP8 Split-K×5 `N_BLK = 64` com quantização 1×128 FP8 E4M3FNUZ fundida sobre `inter_f32 [R, 640]`.
 *
 * @param inter_f32 Ativações intermediárias FP32 `[R, 640]` produzidas por `mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8`
 *                  (NÃO pode aliasar `parcial_rotas`).
 * @param w2_banco,s2_banco Bancos HBM3 compartilhados `[512, 2560, 640]` (`shuffle16x16`) e `[512, 20, 5]`.
 * @param w_ord Pesos softmax `float [R]` por rota.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param parcial_rotas Saída FP32 `[R, 2560]` consumida pelo epílogo 4-em-1 (0 `atomicAdd`).
 * @param max_blocos Limite superior de `gridDim.y` (`1 <= max_blocos <= 40`, condizente com `L <= 4` e `4 * kMoeTopK = 40` linhas em `inter_f32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou sobreposição de buffers, ou código `hipError_t`.
 * @llmdoc Salto v10 (ABI v3): lança `kernel_fn_moe_decode_down_scatter_n64_f32_fp8` (`Grid=(40, max_blocos)`,
 *         `Block=320`, `11.200 B` LDS `Occ=4`, 0 `__syncthreads()` extra, 0 spill, 0 `ds_bpermute`). Guarda fail-loud
 *         para `max_blocos <= 40` e contra aliasing entre `[inter_f32, +R*640*4)` e `[parcial_rotas, +R*2560*4)` (e `w_ord`/`tarefas_*`).
 */
extern "C" int mk_fn_moe_decode_down_scatter_n64_f32_fp8(
    const float* inter_f32,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial_rotas,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_f32 || !w2_banco || !s2_banco || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr ||
        !parcial_rotas || max_blocos <= 0 || max_blocos > 40) {
        return -1;
    }
    const uint64_t a0 = uint64_t(reinterpret_cast<uintptr_t>(inter_f32));
    const uint64_t b0 = uint64_t(reinterpret_cast<uintptr_t>(parcial_rotas));
    const uint64_t a1 = a0 + uint64_t(max_blocos) * uint64_t(kMoeInter) * sizeof(float);
    const uint64_t b1 = b0 + uint64_t(max_blocos) * uint64_t(kOculto) * sizeof(float);
    if (a1 < a0 || b1 < b0 || (a0 < b1 && b0 < a1)) {
        return -1;
    }
    auto sobrepoe_out = [&](const void* ptr, uint64_t bytes) -> bool {
        const uint64_t p0 = uint64_t(reinterpret_cast<uintptr_t>(ptr));
        const uint64_t p1 = p0 + bytes;
        return (p1 < p0) || (b0 < p1 && p0 < b1);
    };
    if (sobrepoe_out(w_ord, uint64_t(max_blocos) * sizeof(float)) ||
        sobrepoe_out(tarefas_e, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe_out(tarefas_m0, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe_out(tarefas_cnt, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe_out(n_tarefas_ptr, sizeof(int32_t))) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_fn_moe_decode_down_scatter_n64_f32_fp8,
        dim3(40u, uint32_t(max_blocos)), dim3(320), 0, stream,
        inter_f32, w2_banco, s2_banco, w_ord,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial_rotas
    );
    return int(hipGetLastError());
}

/**
 * Executa MoE Gate+Up+SiLU FP8 indireto em lote (`1 <= max_blocos <= 320`, `L <= 32`) gravando `inter_f32 [R, 640]`.
 *
 * @param mixed_fp8,s_mixed Entrada quantizada `uint8 [L, 2560]` e escalas `float [L, 20]`.
 * @param tok_ord Mapeamento `int64 [R]` de rota para token `0..L-1`.
 * @param w13_banco,s13_banco Bancos HBM3 compartilhados `[512, 1280, 2560]` (`shuffle16x16`) e `[512, 10, 20]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param inter_f32 Buffer FP32 dedicado `[R, 640]` (`R <= 320`, `<= 819 KiB` residente em L2) consumido por `mk_fn_moe_decode_down_scatter_f32_lote_fp8`.
 * @param max_blocos Limite superior de `gridDim.y` (`1 <= max_blocos <= 320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing de buffers, ou código `hipError_t`.
 * @llmdoc Salto v13 (Wave 6A, ABI v5): despacha `sn40_sk5` (`Grid=(40, max_blocos)`, `Block=320`, `Occ=4`, `2.560 B` LDS)
 *         para `max_blocos <= 80` (`L <= 8`: padrão do host `FLASH_MOE_F32_LOTE_MAX_L=8`, `B=1/B=2` e drafts `d2/d3`) e
 *         `sn20_sk5` (`Grid=(20, max_blocos)`, `Block=320`, `Occ=4 = 20 waves/CU`, `5.120 B` LDS, 2 tiles N/CTA) disponível
 *         para `80 < max_blocos <= 320` quando `FLASH_MOE_F32_LOTE_MAX_L > 8`.
 *         Valida fail-loud `1 <= max_blocos <= 320` e anti-aliasing integral de `inter_f32` contra todas as entradas.
 */
extern "C" int mk_fn_moe_decode_gate_up_f32_lote_fp8(
    const uint8_t* mixed_fp8,
    const float* s_mixed,
    const int64_t* tok_ord,
    const uint8_t* w13_banco,
    const float* s13_banco,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* inter_f32,
    int max_blocos,
    void* stream_ptr
) {
    if (!mixed_fp8 || !s_mixed || !tok_ord || !w13_banco || !s13_banco ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr ||
        !inter_f32 || max_blocos <= 0 || max_blocos > int(kMaxRDec)) {
        return -1;
    }
    const uint64_t L_max = uint64_t((max_blocos + int(kMoeTopK) - 1) / int(kMoeTopK));
    const uint64_t out0 = uint64_t(reinterpret_cast<uintptr_t>(inter_f32));
    const uint64_t out1 = out0 + uint64_t(max_blocos) * uint64_t(kMoeInter) * sizeof(float);
    if (out1 < out0) return -1;
    auto sobrepoe = [&](const void* ptr, uint64_t bytes) -> bool {
        const uint64_t p0 = uint64_t(reinterpret_cast<uintptr_t>(ptr));
        const uint64_t p1 = p0 + bytes;
        return (p1 < p0) || (out0 < p1 && p0 < out1);
    };
    if (sobrepoe(mixed_fp8, L_max * uint64_t(kOculto)) ||
        sobrepoe(s_mixed, L_max * uint64_t(kOculto / 128u) * sizeof(float)) ||
        sobrepoe(tok_ord, uint64_t(max_blocos) * sizeof(int64_t)) ||
        sobrepoe(tarefas_e, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe(tarefas_m0, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe(tarefas_cnt, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe(n_tarefas_ptr, sizeof(int32_t))) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 80) {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_gate_up_sn40_sk5_fp8,
            dim3(40u, uint32_t(max_blocos)), dim3(320), 0, stream,
            mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, inter_f32
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_gate_up_sn20_sk5_fp8,
            dim3(20u, uint32_t(max_blocos)), dim3(320), 0, stream,
            mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, inter_f32
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa MoE Down FP8 Split-K×5 em lote (`1 <= max_blocos <= 320`, `L <= 32`) com quantização 1×128 fundida sobre `inter_f32`.
 *
 * @param inter_f32 Ativações intermediárias FP32 `[R, 640]` produzidas por `mk_fn_moe_decode_gate_up_f32_lote_fp8`.
 * @param w2_banco,s2_banco Bancos HBM3 compartilhados `[512, 2560, 640]` (`shuffle16x16`) e `[512, 20, 5]`.
 * @param w_ord Pesos softmax `float [R]` por rota.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param parcial_rotas Saída FP32 `[R, 2560]` consumida pelo epílogo 4-em-1 (0 `atomicAdd`).
 * @param max_blocos Limite superior de `gridDim.y` (`1 <= max_blocos <= 320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing de buffers, ou código `hipError_t`.
 * @llmdoc Salto v13 (Wave 6A, ABI v5): despacha `down_scatter_n64_f32` (`Grid=(40, max_blocos)`) para `max_blocos <= 80`
 *         (`L <= 8`: padrão do host `FLASH_MOE_F32_LOTE_MAX_L=8`) e `down_scatter_n128_f32` (`Grid=(20, max_blocos)`,
 *         `11.200 B` LDS `Occ=4`, mesma afinidade XCD de `sn20_sk5`) disponível para `80 < max_blocos <= 320` quando
 *         `FLASH_MOE_F32_LOTE_MAX_L > 8`, com validação fail-loud contra aliasing.
 */
extern "C" int mk_fn_moe_decode_down_scatter_f32_lote_fp8(
    const float* inter_f32,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial_rotas,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_f32 || !w2_banco || !s2_banco || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr ||
        !parcial_rotas || max_blocos <= 0 || max_blocos > int(kMaxRDec)) {
        return -1;
    }
    const uint64_t a0 = uint64_t(reinterpret_cast<uintptr_t>(inter_f32));
    const uint64_t b0 = uint64_t(reinterpret_cast<uintptr_t>(parcial_rotas));
    const uint64_t a1 = a0 + uint64_t(max_blocos) * uint64_t(kMoeInter) * sizeof(float);
    const uint64_t b1 = b0 + uint64_t(max_blocos) * uint64_t(kOculto) * sizeof(float);
    if (a1 < a0 || b1 < b0 || (a0 < b1 && b0 < a1)) {
        return -1;
    }
    auto sobrepoe_out = [&](const void* ptr, uint64_t bytes) -> bool {
        const uint64_t p0 = uint64_t(reinterpret_cast<uintptr_t>(ptr));
        const uint64_t p1 = p0 + bytes;
        return (p1 < p0) || (b0 < p1 && p0 < b1);
    };
    if (sobrepoe_out(w_ord, uint64_t(max_blocos) * sizeof(float)) ||
        sobrepoe_out(tarefas_e, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe_out(tarefas_m0, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe_out(tarefas_cnt, uint64_t(max_blocos) * sizeof(int32_t)) ||
        sobrepoe_out(n_tarefas_ptr, sizeof(int32_t))) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 80) {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_down_scatter_n64_f32_fp8,
            dim3(40u, uint32_t(max_blocos)), dim3(320), 0, stream,
            inter_f32, w2_banco, s2_banco, w_ord,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial_rotas
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_down_scatter_n128_f32_fp8,
            dim3(20u, uint32_t(max_blocos)), dim3(320), 0, stream,
            inter_f32, w2_banco, s2_banco, w_ord,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial_rotas
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa MoE Down FP8 Split-K×5 (`K=640, N=2560`) gravando cada rota em `parcial_rotas [R, 2560]` (0 `atomicAdd`).
 *
 * @param inter_fp8,s_inter Entrada intermediária `uint8 [R, 640]` e escalas `float [R, 5]`.
 * @param w2_banco,s2_banco Bancos HBM3 compartilhados `[512, 2560, 640]` e `[512, 20, 5]`.
 * @param w_ord Pesos softmax `float [R]` por rota.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param parcial_rotas Saída FP32 `[R, 2560]` consumida pelo epílogo 4-em-1.
 * @param max_blocos Limite superior de `gridDim.y` (`R = L * 10`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc `Block = 320` (5 waves = 5 blocos K=128): `N_BLK = 64` (`Grid.x = 40`, 5 KiB LDS) em `max_blocos <= 40`
 *         para saturar 100% das 304 CUs em B=1 e `N_BLK = 128` (`Grid.x = 20`, 10 KiB LDS) em `max_blocos > 40`.
 */
extern "C" int mk_fn_moe_decode_down_scatter_rotas_fp8(
    const uint8_t* inter_fp8,
    const float* s_inter,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial_rotas,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr ||
        !parcial_rotas || max_blocos <= 0) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 40) {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_down_scatter_n64_fp8,
            dim3(40u, uint32_t(max_blocos)), dim3(320), 0, stream,
            inter_fp8, s_inter, w2_banco, s2_banco, w_ord,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial_rotas
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_moe_decode_down_scatter_fp8,
            dim3(20u, uint32_t(max_blocos)), dim3(320), 0, stream,
            inter_fp8, s_inter, w2_banco, s2_banco, w_ord,
            tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial_rotas
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa o epílogo MoE 4-em-1 MFMA (`shared_down [2560,640] + shared_sigmoid + moe_reduce + hc_injetar`) em 1 launch.
 *
 * @param sh_act Entrada BF16 `[L, 640]`.
 * @param w_sh_dn Peso `shared_expert.down_proj.weight` BF16 `[2560, 640]`.
 * @param proj_gate Saída de `gate.weight` BF16 `[L, stride_proj]` (shared gate na coluna `512`).
 * @param tok_ord Mapeamento `int64 [L * 10]`.
 * @param parcial_rotas Saídas por rota FP32 `[L * 10, 2560]`.
 * @param raw_inject Logits HC BF16 `[L, 4]`.
 * @param x_hc Resíduo HC BF16 `[L, 10240]` atualizado in-place.
 * @param stride_proj Stride de colunas em `proj_gate` (`513`).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc `320` CTAs (100% das 304 CUs): Split-K=5 sem K-loop (`Block=320`) em `L <= 16` e Split-L `dim3(160, 2)`
 *         (`Block=256, Occ=4`, 9,4 KiB LDS) em `17 <= L <= 32`, busca paralela `__ballot`, 0 `atomicAdd`, 0 spill.
 */
extern "C" int mk_fn_moe_shared_down_reduce_hc_injetar_bf16(
    const uint16_t* sh_act,
    const uint16_t* w_sh_dn,
    const uint16_t* proj_gate,
    const int64_t* tok_ord,
    const float* parcial_rotas,
    const uint16_t* raw_inject,
    uint16_t* x_hc,
    int stride_proj,
    int L,
    void* stream_ptr
) {
    if (!sh_act || !w_sh_dn || !proj_gate || !tok_ord || !parcial_rotas || !raw_inject || !x_hc ||
        stride_proj <= int(kMoeExperts) || L <= 0 || L > int(kMaxLDec)) {
        return -1;
    }
    const uint32_t R = uint32_t(L) * kMoeTopK;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_shared_down_reduce_hc_injetar_sk5_bf16<8u>),
            dim3(320u), dim3(320), 0, stream,
            sh_act, w_sh_dn, proj_gate, tok_ord, parcial_rotas, raw_inject, x_hc,
            uint32_t(stride_proj), R, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_moe_shared_down_reduce_hc_injetar_sk5_bf16<16u>),
            dim3(320u), dim3(320), 0, stream,
            sh_act, w_sh_dn, proj_gate, tok_ord, parcial_rotas, raw_inject, x_hc,
            uint32_t(stride_proj), R, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_moe_shared_down_reduce_hc_injetar_splitl_bf16,
            dim3(160u, 2u), dim3(512), 0, stream,
            sh_act, w_sh_dn, proj_gate, tok_ord, parcial_rotas, raw_inject, x_hc,
            uint32_t(stride_proj), R, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Funde projeção de saída `[2560, 6144]` (GDN `out_proj` e QSA `o_proj`) + injeção residual HC in-place (`Occ=4`).
 *
 * @param x_in Ativação de entrada BF16 `[L, 6144]`.
 * @param w_out Peso `out_proj`/`o_proj` BF16 `[2560, 6144]`.
 * @param raw_inject Logits HC BF16 `[L, 4]`.
 * @param x_hc Resíduo HC BF16 `[L, 10240]` atualizado in-place.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc `L == 1` vetorizado NT; `2 <= L <= 8` usa Split-K=16 `Grid = 320, K_TILE = 1024, Block = 1024` (6 tiles,
 *         `32 KiB` LDS `Occ=2`, `ds_write_b128`, NT em `w_out`); `9 <= L <= 16` usa Split-K=8 `Grid = 320` (`24 KiB` LDS
 *         `Occ=2`, NT em `w_out`); `17 <= L <= 32` usa Split-K=16 `Grid = 160, K_TILE = 512, Block = 1024` (`49.664 B` LDS
 *         `Occ=1`, `__launch_bounds__(1024, 1)`, reuso de `b_w`, `ds_write_b128` + swizzle XOR que reduz conflitos de banco
 *         LDS [a verificar em PMC], NT em `w_out`, `<= 64 VGPRs`, `0` spill).
 */
extern "C" int mk_fn_out_proj_hc_injetar_bf16(
    const uint16_t* x_in,
    const uint16_t* w_out,
    const uint16_t* raw_inject,
    uint16_t* x_hc,
    int L,
    void* stream_ptr
) {
    if (!x_in || !w_out || !raw_inject || !x_hc || L <= 0 || L > int(kMaxLDec)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        hipLaunchKernelGGL(
            kernel_fn_out_proj_hc_injetar_l1_bf16,
            dim3(640u), dim3(256), 0, stream,
            x_in, w_out, raw_inject, x_hc
        );
    } else if (L <= 8) {
        hipLaunchKernelGGL(
            kernel_fn_out_proj_hc_injetar_mfma_sk16_k1024_l8_bf16,
            dim3(320u), dim3(1024), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_out_proj_hc_injetar_mfma_sk8_bf16<16u>),
            dim3(320u), dim3(512), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_out_proj_hc_injetar_mfma_sk16_l32_bf16,
            dim3(160u), dim3(1024), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Ciclo 5B — `out_proj` + `hc_injetar` Split-K=2 (`Grid = 320`, `Block = 512`, `24 KiB` LDS `Occ = 2`) para `17 <= L <= 32`,
 * reutilizando scratch FP32 L2-residente `[2, L, 2560]` (`<= 640 KiB`, 0 `atomicAdd`) + epílogo `Grid = 320, Block = 256`.
 * Para `1 <= L <= 16`, delega direto ao caminho 1-launch já saturado em `320/640` CTAs (`mk_fn_out_proj_hc_injetar_bf16`).
 *
 * @param x_in Ativação BF16 `[L, 6144]`.
 * @param w_out Peso `out_proj`/`o_proj` BF16 `[2560, 6144]`.
 * @param raw_inject Logits HC BF16 `[L, 4]`.
 * @param x_hc Resíduo HC BF16 `[L, 10240]` atualizado in-place.
 * @param parcial_out_proj Scratch GPU FP32 `[2, L, 2560]` (`>= 640 KiB`, pode reutilizar `moe_parcial_rotas`).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t`.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Export A/B Ciclo 5B para `FLASH_OUT_PROJ_SK2`: dobra CTAs em `B=8` (`160 -> 320`), `Occ=2`, 100% lossless e determinístico.
 */
extern "C" int mk_fn_out_proj_hc_injetar_sk2_bf16(
    const uint16_t* x_in,
    const uint16_t* w_out,
    const uint16_t* raw_inject,
    uint16_t* x_hc,
    float* parcial_out_proj,
    int L,
    void* stream_ptr
) {
    if (!x_in || !w_out || !raw_inject || !x_hc || L <= 0 || L > int(kMaxLDec)) return -1;
    if (L <= 16) {
        return mk_fn_out_proj_hc_injetar_bf16(x_in, w_out, raw_inject, x_hc, L, stream_ptr);
    }
    if (!parcial_out_proj) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t uL = uint32_t(L);
    hipLaunchKernelGGL(
        kernel_fn_out_proj_sk2_mfma_l32_bf16,
        dim3(320u), dim3(512), 0, stream,
        x_in, w_out, parcial_out_proj, uL
    );
    const hipError_t err_f1 = hipGetLastError();
    if (err_f1 != hipSuccess) return int(err_f1);
    hipLaunchKernelGGL(
        kernel_fn_out_proj_sk2_epilogo_hc_injetar_bf16,
        dim3(320u), dim3(256), 0, stream,
        parcial_out_proj, raw_inject, x_hc, uL
    );
    return int(hipGetLastError());
}

/**
 * GEMM skinny BF16 MFMA `C [L, N] = A [L, K] @ W [N, K]^T` (`1 <= L <= 32`, `K % 64 == 0`, qualquer `N`, `Occ=4`).
 *
 * @param A Ativação BF16 `[L, K]` contígua (alinhada a 16 B).
 * @param W Peso BF16 `[N, K]` contíguo (alinhado a 16 B).
 * @param C Saída BF16 `[L, N]` contígua.
 * @param L,N,K Dimensões da multiplicação.
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Split-K=16 (`K_TILE=512`) para `gx16 <= 200`, `N_BLK=8 K_TILE=512` (`Occ=3`) para `L <= 8, K % 512 == 0`,
 *         `N_BLK=32 K_TILE=256` (`Occ=2`, XOR-swizzle) para `9 <= L <= 32, K % 256 == 0` e fallback `K_TILE=128` (`N = 513` seguro).
 */
extern "C" int mk_fn_gemm_skinny_bf16(
    const uint16_t* A,
    const uint16_t* W,
    uint16_t* C,
    int L,
    int N,
    int K,
    void* stream_ptr
) {
    if (!A || !W || !C || L <= 0 || L > int(kMaxLDec) || N <= 0 || K <= 0 || (K & 63) != 0) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        const uint32_t gx = (uint32_t(N) + 3u) >> 2;
        if (N > 3072) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_l1_bf16<true>),
                dim3(gx), dim3(256), 0, stream,
                A, W, C, uint32_t(N), uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_l1_bf16<false>),
                dim3(gx), dim3(256), 0, stream,
                A, W, C, uint32_t(N), uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    const uint32_t gx16 = (uint32_t(N) + 15u) >> 4;
    if (gx16 <= 200u && (K & 511) == 0) {
        if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk16_bf16<1u>),
                dim3(gx16), dim3(1024), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk16_bf16<2u>),
                dim3(gx16), dim3(1024), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    if (N > 9728 && (K & 255) == 0) {
        // Caminho Onda 2 `N_COLS = 64` (`4 Split-N × 4 Split-K`, `Block = 1024`): `258 CTAs` em GDN `16480` e
        // `208 CTAs` em QSA `13312` (1 onda exata sem tail wave em B=1/2/4/8, 10 barreiras em `K = 2560`!).
        const uint32_t gx64 = (uint32_t(N) + 63u) >> 6;
        if (L <= 4) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk4n4_k256_bf16<4u>),
                dim3(gx64), dim3(1024), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        } else if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk4n4_k256_bf16<16u>),
                dim3(gx64), dim3(1024), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk4n4_k256_bf16<32u>),
                dim3(gx64), dim3(1024), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    if (L <= 16 && (K & 511) == 0) {
        if (L <= 4) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk8_k512_bf16<4u>),
                dim3(gx16), dim3(512), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        } else if (L <= 8) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk8_k512_bf16<8u>),
                dim3(gx16), dim3(512), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_sk8_k512_bf16<16u>),
                dim3(gx16), dim3(512), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    if ((K & 255) == 0) {
        const uint32_t gx32 = (uint32_t(N) + 31u) >> 5;
        if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_k256_n32_bf16<1u>),
                dim3(gx32), dim3(512), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_k256_n32_bf16<2u>),
                dim3(gx32), dim3(512), 0, stream,
                A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    // Fallback genérico (`K % 64 == 0`, não múltiplo de 256): `N_TILES = 1`, `K_TILE = 128`, `Occ = 4`.
    if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_bf16<1u, 1u>),
            dim3(gx16), dim3(256), 0, stream,
            A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_gemm_skinny_mfma_bf16<2u, 1u>),
            dim3(gx16), dim3(256), 0, stream,
            A, W, C, uint32_t(L), uint32_t(N), uint32_t(K)
        );
    }
    return int(hipGetLastError());
}

/**
 * GEMM skinny duplo BF16 MFMA (`C1 = A @ W1^T`, `C2 = A @ W2^T` em 1 único launch, `Occ=4`, zero cópia de peso).
 *
 * @param A Ativação compartilhada BF16 `[L, K]`.
 * @param W1,W2 Pesos residentes HBM3 BF16 `[N1, K]` e `[N2, K]` (ex.: `gate [513, 2560]` e `shared_gu [1280, 2560]`).
 * @param C1,C2 Saídas BF16 `[L, N1]` e `[L, N2]`.
 * @param L,N1,N2,K Dimensões (`1 <= L <= 32`, `K % 64 == 0`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Elimina 49 lançamentos/passo no MoE sem duplicar 1 byte de peso na HBM3.
 */
extern "C" int mk_fn_gemm_skinny_duplo_bf16(
    const uint16_t* A,
    const uint16_t* W1,
    const uint16_t* W2,
    uint16_t* C1,
    uint16_t* C2,
    int L,
    int N1,
    int N2,
    int K,
    void* stream_ptr
) {
    if (!A || !W1 || !W2 || !C1 || !C2 || L <= 0 || L > int(kMaxLDec) ||
        N1 <= 0 || N2 <= 0 || K <= 0 || (K & 63) != 0) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        const uint32_t blks1 = (uint32_t(N1) + 3u) >> 2;
        const uint32_t blks2 = (uint32_t(N2) + 3u) >> 2;
        if ((N1 + N2) > 3072) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_l1_bf16<true>),
                dim3(blks1 + blks2), dim3(256), 0, stream,
                A, W1, W2, C1, C2, uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_l1_bf16<false>),
                dim3(blks1 + blks2), dim3(256), 0, stream,
                A, W1, W2, C1, C2, uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    const uint32_t blks8_1 = (uint32_t(N1) + 7u) >> 3;
    const uint32_t blks8_2 = (uint32_t(N2) + 7u) >> 3;
    if ((blks8_1 + blks8_2) <= 240u && (K & 511) == 0) {
        // Ciclo 7B (`77eab502` #2: teto apertado para `<= 240` CTAs = `MoE gate [513] + shared_gu [1280]` -> `225 CTAs`,
        // sem capturar pares não medidos como `PLE [1280+1280]=320` ou `QSA [7680+640]=1040`; paridade 0/49 em silício).
        if (L <= 8) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk8_n8_bf16<8u>),
                dim3(blks8_1 + blks8_2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks8_1, uint32_t(K)
            );
        } else if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk8_n8_bf16<16u>),
                dim3(blks8_1 + blks8_2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks8_1, uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk8_n8_bf16<32u>),
                dim3(blks8_1 + blks8_2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks8_1, uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    const uint32_t blks1 = (uint32_t(N1) + 15u) >> 4;
    const uint32_t blks2 = (uint32_t(N2) + 15u) >> 4;
    if ((blks1 + blks2) <= 200u && (K & 511) == 0) {
        if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk16_bf16<1u>),
                dim3(blks1 + blks2), dim3(1024), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk16_bf16<2u>),
                dim3(blks1 + blks2), dim3(1024), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    if (L <= 16 && (K & 511) == 0) {
        if (L <= 4) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk8_k512_bf16<4u>),
                dim3(blks1 + blks2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        } else if (L <= 8) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk8_k512_bf16<8u>),
                dim3(blks1 + blks2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_sk8_k512_bf16<16u>),
                dim3(blks1 + blks2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    if ((K & 255) == 0) {
        if (L > 16 && (uint64_t(N1) + uint64_t(N2)) > 9728ull) {
            const uint32_t b1_64 = (uint32_t(N1) + 63u) >> 6;
            const uint32_t b2_64 = (uint32_t(N2) + 63u) >> 6;
            hipLaunchKernelGGL(
                kernel_fn_gemm_skinny_duplo_mfma_sk4n4_k256_l32_bf16,
                dim3(b1_64 + b2_64), dim3(1024), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), b1_64, uint32_t(K)
            );
            return int(hipGetLastError());
        }
        const uint32_t b1_32 = (uint32_t(N1) + 31u) >> 5;
        const uint32_t b2_32 = (uint32_t(N2) + 31u) >> 5;
        if (L <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_k256_n32_bf16<1u>),
                dim3(b1_32 + b2_32), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), b1_32, uint32_t(K)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_k256_n32_bf16<2u>),
                dim3(b1_32 + b2_32), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), b1_32, uint32_t(K)
            );
        }
        return int(hipGetLastError());
    }
    if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_bf16<1u>),
            dim3(blks1 + blks2), dim3(256), 0, stream,
            A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_gemm_skinny_duplo_mfma_bf16<2u>),
            dim3(blks1 + blks2), dim3(256), 0, stream,
            A, W1, W2, C1, C2, uint32_t(L), uint32_t(N1), uint32_t(N2), blks1, uint32_t(K)
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa `lm_head [V, 2560]` + `argmax` determinístico em 2 fases sem gravar logits na HBM3.
 *
 * @param mixed Entrada misturada final BF16 `[L, 2560]`.
 * @param w_lm Peso `lm_head.weight` BF16 `[V, 2560]`.
 * @param max_vals_scratch,max_ids_scratch Buffers parciais `[L, ceil(V / 512)]` FP32 e `int32`.
 * @param alvos_out Saída GPU `int32 [L]` com os IDs vencedores.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário (`248320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc `Grid <= 304`, `Block = 1024` (16 waves/CTA = 4 waves/SIMD), `L=1` em registradores + NT streaming,
 *         MFMA `GRP_NT = 4` (`n_grps = 1`) com `lds_x` double-buffered e desempate NaN-aware idêntico a `torch.argmax`.
 */
extern "C" int mk_fn_lm_head_argmax_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    float* max_vals_scratch,
    int32_t* max_ids_scratch,
    int32_t* alvos_out,
    int L,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_lm || !max_vals_scratch || !max_ids_scratch || !alvos_out ||
        L <= 0 || L > int(kMaxLDec) || V <= 0) {
        return -1;
    }
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : n_blks_cap;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_argmax_l1_fase1_bf16,
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_lm, max_vals_scratch, max_ids_scratch, uint32_t(V), n_blks
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_argmax_mfma_fase1_bf16<1u>),
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_lm, max_vals_scratch, max_ids_scratch, uint32_t(L), uint32_t(V), n_blks
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_argmax_mfma_fase1_bf16<2u>),
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_lm, max_vals_scratch, max_ids_scratch, uint32_t(L), uint32_t(V), n_blks
        );
    }
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_fn_lm_head_argmax_fase2,
        dim3(uint32_t(L)), dim3(256), 0, stream,
        max_vals_scratch, max_ids_scratch, alvos_out, uint32_t(L), n_blks
    );
    return int(hipGetLastError());
}

/**
 * Executa `lm_head + argmax` greedy via CABECA-PODA (`poda2` INT8 com poda exata `δ = 0` frente à Fase 3, `K = 2560`).
 *
 * @param mixed Entrada misturada final BF16 `[L, 2560]`.
 * @param w_q8 Peso `lm_head.poda.q8` empacotado `uint8 [V * 2560]` gerado por `runtime/cabeca_poda_mi300.py`.
 * @param w_escala Escalas por linha `lm_head.poda.escala` FP32 `[V]`.
 * @param w_cota Cotas rigorosas por linha `lm_head.poda.cota` FP32 `[V]`.
 * @param w_lm Peso original `lm_head.weight` BF16 `[V, 2560]` usado no refinamento dos tiles sobreviventes na Fase 3.
 * @param tile_sup_scratch Scratch GPU FP32 `[L, V / 16]` com limites superiores por tile de 16 colunas.
 * @param blk_lmax_scratch Scratch GPU FP32 `[L, min(V / 16, 304)]` com limites inferiores parciais por CTA.
 * @param cand_tiles_scratch Scratch GPU `int32 [L, V / 16]` com a lista determinística de tiles candidatos.
 * @param cand_cnt_scratch Scratch GPU `int32 [L]` com a contagem de tiles sobreviventes por token.
 * @param alvos_out Saída GPU `int32 [L]` com os IDs vencedores (`δ = 0` frente à aritmética da Fase 3 = kernel `L = 1`).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário (múltiplo de 16, `248320` no Qwen3.8-Flash-Next).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Poda exata `δ = 0` em relação à aritmética de referência da própria Fase 3 (`= kernel L = 1`, `fmaf` por
 *         lane + redução por wave64): `|L_v - Â_v| <= B_v` com `B_v = (cota_v * N_l + 2^-20*|Â_v| + 2^-100)*(1 + 2^-16)`;
 *         um tile só é descartado se `rne(max_{tile}(Â_v + B_v)) < rne(Lmax_l)` estritamente. Já `mk_fn_lm_head_argmax_bf16`
 *         com `L >= 2` acumula via MFMA 16×16×16 em ordem FP32 distinta (podendo divergir em empates de 1 ULP BF16).
 *         ZERO `atomicAdd`, ZERO `__shfl*` (`0 ds_bpermute`), `<= 128 VGPRs`, `0` spill.
 */
extern "C" int mk_fn_lm_head_poda2_argmax_bf16(
    const uint16_t* mixed,
    const uint8_t* w_q8,
    const float* w_escala,
    const float* w_cota,
    const uint16_t* w_lm,
    float* tile_sup_scratch,
    float* blk_lmax_scratch,
    int32_t* cand_tiles_scratch,
    int32_t* cand_cnt_scratch,
    int32_t* alvos_out,
    int L,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_q8 || !w_escala || !w_cota || !w_lm || !tile_sup_scratch || !blk_lmax_scratch ||
        !cand_tiles_scratch || !cand_cnt_scratch || !alvos_out ||
        L <= 0 || L > int(kMaxLDec) || V <= 0 || (V & 15) != 0) {
        return -1;
    }
    const uint32_t n_tiles = uint32_t(V) >> 4;
    const uint32_t n_blks = (n_tiles > 304u) ? 304u : n_tiles;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    if (L == 1) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_poda2_l1_fase1_i8,
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else if (L <= 8) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_poda2_l8_fase1_i8,
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_poda2_mfma_fase1_i8<1u>),
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_poda2_mfma_fase1_i8<2u>),
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    hipLaunchKernelGGL(
        kernel_fn_lm_head_poda2_fase2_filtrar,
        dim3(uint32_t(L)), dim3(1024), 0, stream,
        tile_sup_scratch, blk_lmax_scratch, cand_tiles_scratch, cand_cnt_scratch,
        uint32_t(L), n_tiles, n_blks
    );
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    const uint32_t n_split_alvo = (L <= 4) ? 32u : ((L <= 16) ? 16u : 8u);
    const uint32_t n_split = (n_blks < n_split_alvo) ? n_blks : n_split_alvo;
    int32_t* parcial_ids_scratch = reinterpret_cast<int32_t*>(tile_sup_scratch);

    hipLaunchKernelGGL(
        kernel_fn_lm_head_poda2_fase3_refinar_bf16,
        dim3(n_split, uint32_t(L)), dim3(256), 0, stream,
        mixed, w_lm, cand_tiles_scratch, cand_cnt_scratch,
        blk_lmax_scratch, parcial_ids_scratch, alvos_out,
        uint32_t(L), uint32_t(V), n_tiles, n_split
    );
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    if (n_split > 1u) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_poda2_fase3_reduzir,
            dim3(uint32_t(L)), dim3(64), 0, stream,
            blk_lmax_scratch, parcial_ids_scratch, alvos_out,
            uint32_t(L), n_split
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa o pipeline de Logits Esparsos Podados com Penalidade Fundida (`CABECA-PODA Top-K Exata 0-ULP`,
 * `1 <= top_k <= 64` + `greedy` + `presence_penalty`) para o Flash-Next (`H = 2560`, `B = 1..8`, `T_passo = 1..16`,
 * `L = B * T_passo <= 32`): substituto drop-in `100% CUDAGraph-safe` e `0-ULP` de `mk_fn_lm_head_logits_bf16` +
 * `mk_fn_aplicar_presence_penalty_lote_bf16`, alimentando diretamente `mk_fn_amostrar_leviathan_preparar_draft_{b1,lote}`
 * e `mk_dflash2_verificar_bloco_dev`.
 *
 * @param mixed Entrada misturada final BF16 `[B * T_passo, 2560]`.
 * @param w_q8 Cópia quantizada `lm_head.poda.q8` empacotada `uint8 [(V / 16) * 40960]`.
 * @param w_escala Escalas FP32 `[V]` (`lm_head.poda.escala`).
 * @param w_cota Cotas rigorosas FP32 `[V]` (`lm_head.poda.cota`).
 * @param w_lm Peso original `lm_head.weight` BF16 `[V, 2560]` (lido via `carregar_u4_nt` apenas nos tiles sobreviventes).
 * @param tile_sup_scratch Scratch GPU FP32 `[B * T_passo, V / 16]`.
 * @param wave_lmax_scratch Scratch GPU FP32 `[B * T_passo, min(V / 16, 304) * 16]`.
 * @param cand_tiles_scratch Scratch GPU `int32 [B * T_passo, V / 16]`.
 * @param cand_cnt_scratch Scratch GPU `int32 [B * T_passo]`.
 * @param logits_out_bf16 Saída BF16 `[B * T_passo, V]` (`0xFF80u = -Inf` fora dos candidatos, logits BF16 RNE penalizados nos candidatos).
 * @param max_vals_out Saída opcional FP32 `[B * T_passo, min(ceil(V / 512), 304)]` com máximos por split (`nullptr` permitido no DFlash2).
 * @param slot_ids_i32 Índices físicos das vagas `int32 [B]` (`< 0` ou `>= n_slots` = vaga dummy ignorada; `nullptr` assume `0..B-1`).
 * @param params_u32 Parâmetros empacotados opcionais `uint32 [B, 6]` do MTP3 Flash-Next (`params_amostragem_b1` ou `params_amostragem_lote`).
 * @param flags_vaga_u32 Flags por vaga opcionais `uint32 [B]` (`0=dummy, 1=temp>0, 2=greedy`; `nullptr` em `B=1` ou DFlash2).
 * @param top_k_por_req_i32 Vetor GPU opcional `int32 [B]` de `top_k` por vaga (usado no DFlash2 ou chamadas diretas quando `params_u32 == nullptr`).
 * @param greedy_mask_i32 Vetor GPU opcional `int32 [B]` (`!= 0` = vaga greedy `K = 1`; usado quando `params_u32 == nullptr`).
 * @param presenca_bits_u32 Bitmask persistente opcional `uint32 [n_slots, (V + 31) / 32]` de tokens já vistos por vaga.
 * @param ids_spec_i32 Rascunhos especulativos opcionais `int32 [B, stride_spec]` (`ids_target` em MTP3 ou `ids_bloco_out` em DFlash2).
 * @param stride_spec Stride por vaga em `ids_spec_i32` (`<= 0` assume `T_passo`).
 * @param usar_ancora_zero Diferente de `0` quando `ids_spec_i32[b, 0]` é a âncora (`j in [1, l_local]`); `0` quando `ids_spec_i32[b, 0]` já é `d_0` (`j in [0, l_local - 1]`).
 * @param pp_lote_f32 Penalidades `presence_penalty` opcionais `float32 [B]` (`nullptr` equivale a `0.0f`; `NaN`/`Inf` aciona fail-loud D-R32-1).
 * @param B Tamanho do lote (`1 <= B <= 8`).
 * @param T_passo Linhas por vaga (`1 <= T_passo <= 16`, com `B * T_passo <= 32`).
 * @param n_slots Capacidade total de vagas em `presenca_bits_u32` (`n_slots > 0`).
 * @param V Tamanho do vocabulário (múltiplo de 16, `248320` no Flash-Next).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Preserva ABI v8 intacta (export opcional adicional), `<= 128 VGPRs` (`Occ = 4` em init/Fase 3),
 *         `<= 64 KiB` LDS (`19,1 KiB` na Fase 2), `0` spill, `0 B` private_seg e `0 ds_bpermute`.
 */
extern "C" int mk_fn_lm_head_poda2_topk_logits_bf16(
    const uint16_t* mixed,
    const uint8_t* w_q8,
    const float* w_escala,
    const float* w_cota,
    const uint16_t* w_lm,
    float* tile_sup_scratch,
    float* wave_lmax_scratch,
    int32_t* cand_tiles_scratch,
    int32_t* cand_cnt_scratch,
    uint16_t* logits_out_bf16,
    float* max_vals_out,
    const int32_t* slot_ids_i32,
    const uint32_t* params_u32,
    const uint32_t* flags_vaga_u32,
    const int32_t* top_k_por_req_i32,
    const int32_t* greedy_mask_i32,
    const uint32_t* presenca_bits_u32,
    const int32_t* ids_spec_i32,
    int stride_spec,
    int usar_ancora_zero,
    const float* pp_lote_f32,
    int B,
    int T_passo,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_q8 || !w_escala || !w_cota || !w_lm ||
        !tile_sup_scratch || !wave_lmax_scratch || !cand_tiles_scratch || !cand_cnt_scratch || !logits_out_bf16 ||
        B <= 0 || B > int(kMaxBLote) || T_passo <= 0 || T_passo > 16 ||
        (B * T_passo) > int(kMaxLDec) || n_slots <= 0 || V <= 0 || (V & 15) != 0 || stride_spec < 0) {
        return -1;
    }
    if (tile_sup_scratch == wave_lmax_scratch ||
        (max_vals_out != nullptr && (max_vals_out == tile_sup_scratch || max_vals_out == wave_lmax_scratch))) {
        return -1;
    }

    const uint32_t uB = uint32_t(B);
    const uint32_t uT = uint32_t(T_passo);
    const uint32_t uL = uB * uT;
    const uint32_t uV = uint32_t(V);
    const uint32_t n_tiles = uV >> 4;
    const uint32_t n_blks_poda = (n_tiles > 304u) ? 304u : n_tiles;
    const uint32_t n_blks_cap = (uV + 511u) >> 9;
    const uint32_t n_blks_lev = (n_blks_cap > 304u) ? 304u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    const uint32_t v_words = (uV + 31u) >> 5;
    const uint32_t stride_spec_ef = (stride_spec > 0) ? uint32_t(stride_spec) : uT;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    if (uL == 1u) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_poda2_l1_fase1_i8,
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else if (uL <= 8u) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_poda2_l8_fase1_i8,
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else if (uL <= 16u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_poda2_mfma_fase1_i8<1u>),
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_poda2_mfma_fase1_i8<2u>),
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    const uint64_t total_u16 = uint64_t(uL) * uint64_t(uV);
    const uint32_t total_mv = (max_vals_out != nullptr) ? (uL * n_blks_lev) : 0u;
    const uint64_t n_u4_init = (total_u16 + 7ULL) >> 3;
    uint32_t grid_init = uint32_t((n_u4_init + 1023ULL) >> 10);
    if (grid_init == 0u) grid_init = 1u;
    if (grid_init > 608u) grid_init = 608u;

    hipLaunchKernelGGL(
        kernel_fn_inicializar_logits_esparsos_neg_inf,
        dim3(grid_init), dim3(256u), 0, stream,
        logits_out_bf16, max_vals_out, total_u16, total_mv
    );
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    hipLaunchKernelGGL(
        kernel_fn_lm_head_poda2_topk_fase2_filtrar,
        dim3(uL), dim3(1024u), 0, stream,
        tile_sup_scratch, wave_lmax_scratch, cand_tiles_scratch, cand_cnt_scratch,
        slot_ids_i32, params_u32, flags_vaga_u32, top_k_por_req_i32, greedy_mask_i32, pp_lote_f32,
        uB, uT, int32_t(n_slots), uL, uV, n_tiles, n_blks_poda
    );
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    const uint32_t n_split_alvo = (uL <= 4u) ? 64u : ((uL <= 16u) ? 32u : 16u);
    uint32_t n_split = (n_blks_lev < n_split_alvo) ? n_blks_lev : n_split_alvo;
    if (n_split == 0u) n_split = 1u;

    hipLaunchKernelGGL(
        kernel_fn_lm_head_poda2_topk_fase3_refinar_pp_bf16,
        dim3(n_split, uL), dim3(256u), 0, stream,
        mixed, w_lm, cand_tiles_scratch, cand_cnt_scratch,
        logits_out_bf16, max_vals_out,
        presenca_bits_u32, ids_spec_i32,
        stride_spec_ef, uint32_t(usar_ancora_zero != 0 ? 1u : 0u),
        slot_ids_i32, pp_lote_f32,
        uB, uT, int32_t(n_slots), uL, uV, v_words, n_tiles, n_split, n_blks_lev
    );
    return int(hipGetLastError());
}

/**
 * Executa commit de `conv_state` (36 GDN + PLE) e rollback condicional de `replayssm.ckpt` (36 GDN) em 2 launches.
 *
 * @param ple_conv_ptrs Vetor GPU `uint64 [B]` de ponteiros para `ple_conv_state[slot_r]`.
 * @param ent_ple_conv Janela PLE BF16 `[B, 10240, 9 + T]`.
 * @param gdn_conv_ptrs Matriz GPU `uint64 [36, B_stride_ptrs]` de ponteiros para `conv_state[layer][slot_r]`.
 * @param qkvzba_gdn_all Tensor GPU BF16 `[36, L_cap, stride_qkv]` salvo no passo target.
 * @param gdn_s_ptrs Matriz GPU `uint64 [36, B_stride_ptrs]` de ponteiros para `replayssm.ckpt[layer][slot_r]`.
 * @param s_snaps_all Snapshots GDN FP32 `[36, B_cap, T_cap, 48, 128, 128]`.
 * @param aceitos_por_req Vetor GPU `int32 [B]` com `aceitos` (`1..T`) por requisição.
 * @param ple_conv_stride Stride de colunas em `ple_conv_state` (`16`).
 * @param gdn_conv_stride Stride de colunas em `conv_state` (`10`).
 * @param B_stride_ptrs Stride de colunas em `gdn_conv_ptrs`/`gdn_s_ptrs`.
 * @param B_cap,L_cap,T_cap Capacidades dos buffers de snapshots e `qkvzba_gdn_all`.
 * @param stride_qkv Stride de linha em `qkvzba_gdn_all` (`16480`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Mantém os slots em forma canônica (`0..2` GDN, `0..8` PLE, `write_pos=0`), 100% compatível com `persistente.hsaco`.
 */
extern "C" int mk_fn_commit_rollback_batched(
    const uint64_t* ple_conv_ptrs,
    const uint16_t* ent_ple_conv,
    const uint64_t* gdn_conv_ptrs,
    const uint16_t* qkvzba_gdn_all,
    const uint64_t* gdn_s_ptrs,
    const float* s_snaps_all,
    const int32_t* aceitos_por_req,
    int ple_conv_stride,
    int gdn_conv_stride,
    int B_stride_ptrs,
    int B_cap,
    int L_cap,
    int T_cap,
    int stride_qkv,
    int B,
    int T,
    void* stream_ptr
) {
    if (!gdn_conv_ptrs || !qkvzba_gdn_all || !gdn_s_ptrs || !aceitos_por_req ||
        ple_conv_stride < 9 || gdn_conv_stride < 3 ||
        B_stride_ptrs < B || B_cap < B || L_cap < B * T || T_cap < 0 || stride_qkv < int(kGdnConvC) ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if (T > 1 && (!s_snaps_all || T_cap < T - 1)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_fn_commit_conv_ple_gdn_batched,
        dim3(40u, kGdnCamadas + 1u, uint32_t(B)), dim3(256), 0, stream,
        ple_conv_ptrs, ent_ple_conv, gdn_conv_ptrs, qkvzba_gdn_all, aceitos_por_req,
        uint32_t(ple_conv_stride), uint32_t(gdn_conv_stride),
        uint32_t(B_stride_ptrs), uint32_t(L_cap), uint32_t(stride_qkv), uint32_t(B), uint32_t(T)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    if (T > 1) {
        hipLaunchKernelGGL(
            kernel_fn_rollback_gdn_s_batched,
            dim3(64u, kGdnCamadas, uint32_t(B)), dim3(256), 0, stream,
            gdn_s_ptrs, s_snaps_all, aceitos_por_req,
            uint32_t(B_stride_ptrs), uint32_t(B_cap), uint32_t(T_cap), uint32_t(B), uint32_t(T)
        );
        return int(hipGetLastError());
    }
    return 0;
}

/**
 * Seleciona `x_d_raiz[r]` (`[B, 10240]`) e `mixed_d1[r]` (`[B, 2560]`) em `r * T + (aceitos[r] - 1)` na GPU.
 *
 * @param x_d_sync Saída oculta do draft sync BF16 `[B * T, 10240]`.
 * @param mixed_sync Saída misturada opcional do draft sync BF16 `[B * T, 2560]`.
 * @param aceitos_por_req Vetor GPU `int32 [B]` com `aceitos` (`1..T`).
 * @param x_d_raiz_out Saída BF16 `[B, 10240]`.
 * @param mixed_d1_out Saída opcional BF16 `[B, 2560]`.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição no draft sync (`4`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc CUDAGraph-safe, `Occ=4`, 0 spill.
 */
extern "C" int mk_fn_selecionar_raiz_draft_batched(
    const uint16_t* x_d_sync,
    const uint16_t* mixed_sync,
    const int32_t* aceitos_por_req,
    uint16_t* x_d_raiz_out,
    uint16_t* mixed_d1_out,
    int B,
    int T,
    void* stream_ptr
) {
    if (!x_d_sync || !aceitos_por_req || !x_d_raiz_out ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if ((mixed_sync != nullptr) != (mixed_d1_out != nullptr)) return -1;
    hipLaunchKernelGGL(
        kernel_fn_selecionar_raiz_draft_batched,
        dim3(40u, uint32_t(B)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x_d_sync, mixed_sync, aceitos_por_req, x_d_raiz_out, mixed_d1_out,
        uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa verificação greedy `T=4` e prepara `aceitos`, `ids_draft_sync` e `pos_draft_1/2` na GPU (`B=1`).
 *
 * @param alvos_i32 Argmax do target `int32 [4]`.
 * @param ids_target_i32 IDs de entrada do target `int32 [4]` (`[tok_atual, d1, d2, d3]`).
 * @param pos_atual_i32 Posição atual do slot `int32 [1]`.
 * @param aceitos_out_i32 Saída `int32 [1]` recebendo `aceitos` (`1..4`).
 * @param ids_draft_sync_i32 Saída `int32 [4]` recebendo IDs para `draft_sync` (`k < aceitos ? a[k] : a[aceitos-1]`).
 * @param pos_draft_1_i32,pos_draft_2_i32 Saídas `int32 [1]` recebendo `min(contexto_max-1, pos + aceitos + 0/1)`.
 * @param contexto_max Limite máximo de contexto do motor (`>= 4`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Salto v10 (ABI v3): ponte 100% GPU entre Target e Commit/Rollback + Draft MTP3 dentro do Mega-Grafo `B=1`.
 *         Confia na garantia do argmax/poda anterior (`id in [0, kVocabQwen38)`); `aceitos` e os tokens emitidos são
 *         validados fail-loud no host após o D2H de 32 B em `runtime/motor_standalone_mi300.py`. As posições de draft
 *         usam clamp `min(contexto_max - 1, pos + aceitos + k)` (`k in {0, 1}`), igual ao caminho host.
 */
extern "C" int mk_fn_verificar_greedy_preparar_draft_b1(
    const int32_t* alvos_i32,
    const int32_t* ids_target_i32,
    const int32_t* pos_atual_i32,
    int32_t* aceitos_out_i32,
    int32_t* ids_draft_sync_i32,
    int32_t* pos_draft_1_i32,
    int32_t* pos_draft_2_i32,
    int contexto_max,
    void* stream_ptr
) {
    if (!alvos_i32 || !ids_target_i32 || !pos_atual_i32 || !aceitos_out_i32 ||
        !ids_draft_sync_i32 || !pos_draft_1_i32 || !pos_draft_2_i32 || contexto_max < 4) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_fn_verificar_greedy_preparar_draft_b1,
        dim3(1u), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, ids_target_i32, pos_atual_i32,
        aceitos_out_i32, ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32,
        int32_t(contexto_max)
    );
    return int(hipGetLastError());
}

/**
 * Empacota `[alvos[0..3], aceitos[0], drafts[0,0], drafts[1,0], drafts[2,0]]` em `[8] int32` (`32 B`) na GPU.
 *
 * @param alvos_i32 Argmax do target `int32 [4]`.
 * @param aceitos_i32 Quantidade aceita `int32 [1]` (`1..4`).
 * @param drafts_i32 Saída `out_drafts_3` `int32 [3, stride_drafts]`.
 * @param saida8_i32 Buffer contíguo de saída `int32 [8]` (`32 B` para 1 único D2H sync).
 * @param stride_drafts Stride entre linhas de `drafts_i32` (`>= 1`, tipicamente `8`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing, ou código `hipError_t`.
 * @llmdoc Salto v10 (ABI v3): fecha o Mega-Grafo único `B=1` com 1 único D2H de `32 B` por passo.
 */
extern "C" int mk_fn_empacotar_saida_megagrafo_b1(
    const int32_t* alvos_i32,
    const int32_t* aceitos_i32,
    const int32_t* drafts_i32,
    int32_t* saida8_i32,
    int stride_drafts,
    void* stream_ptr
) {
    if (!alvos_i32 || !aceitos_i32 || !drafts_i32 || !saida8_i32 || stride_drafts <= 0) {
        return -1;
    }
    const uint64_t o0 = uint64_t(reinterpret_cast<uintptr_t>(saida8_i32));
    const uint64_t o1 = o0 + 8ull * sizeof(int32_t);
    if (o1 < o0) return -1;
    auto sobrepoe = [&](const void* ptr, uint64_t bytes) -> bool {
        const uint64_t p0 = uint64_t(reinterpret_cast<uintptr_t>(ptr));
        const uint64_t p1 = p0 + bytes;
        return (p1 < p0) || (o0 < p1 && p0 < o1);
    };
    if (sobrepoe(alvos_i32, 4ull * sizeof(int32_t)) ||
        sobrepoe(aceitos_i32, sizeof(int32_t)) ||
        sobrepoe(drafts_i32, uint64_t(3 * stride_drafts) * sizeof(int32_t))) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_fn_empacotar_saida_megagrafo_b1,
        dim3(1u), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, aceitos_i32, drafts_i32, saida8_i32, int32_t(stride_drafts)
    );
    return int(hipGetLastError());
}

/**
 * Executa verificação greedy `T=4` e prepara `aceitos`, `ids_draft_sync` e `pos_draft_1/2` na GPU para `B in 1..8`.
 *
 * @param alvos_i32 Argmax do target `int32 [B * 4]`.
 * @param ids_target_i32 IDs de entrada do target `int32 [B * 4]` (`[tok_atual, d1, d2, d3]` por requisição).
 * @param pos_atual_i32 Posição atual de cada slot `int32 [B]`.
 * @param aceitos_out_i32 Saída `int32 [B]` recebendo `aceitos` (`1..4`) por requisição.
 * @param ids_draft_sync_i32 Saída `int32 [B * 4]` recebendo IDs para `draft_sync` (`k < aceitos ? a[k] : a[aceitos-1]`).
 * @param pos_draft_1_i32,pos_draft_2_i32 Saídas `int32 [B]` recebendo `min(contexto_max-1, pos + aceitos + 0/1)`.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param contexto_max Limite máximo de contexto do motor (`>= 4`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing, ou código `hipError_t`.
 * @llmdoc Salto v11 (ABI v4): ponte 100% GPU entre Target e Commit/Rollback + Draft MTP3 dentro do Mega-Grafo
 *         Greedy Batched `1 <= B <= 8`, eliminando o sync intermediário e o gap host de ~1,0 ms/passo em `B=8`.
 */
extern "C" int mk_fn_verificar_greedy_preparar_draft_batched(
    const int32_t* alvos_i32,
    const int32_t* ids_target_i32,
    const int32_t* pos_atual_i32,
    int32_t* aceitos_out_i32,
    int32_t* ids_draft_sync_i32,
    int32_t* pos_draft_1_i32,
    int32_t* pos_draft_2_i32,
    int B,
    int contexto_max,
    void* stream_ptr
) {
    if (!alvos_i32 || !ids_target_i32 || !pos_atual_i32 || !aceitos_out_i32 ||
        !ids_draft_sync_i32 || !pos_draft_1_i32 || !pos_draft_2_i32 ||
        B <= 0 || B > int(kMaxBLote) || contexto_max < 4) {
        return -1;
    }
    const uint64_t bytes_b = uint64_t(B) * sizeof(int32_t);
    const uint64_t bytes_4b = uint64_t(B) * 4ull * sizeof(int32_t);
    auto sobrepoe_ab = [](const void* a, uint64_t ba, const void* b, uint64_t bb) -> bool {
        const uint64_t a0 = uint64_t(reinterpret_cast<uintptr_t>(a));
        const uint64_t a1 = a0 + ba;
        const uint64_t b0 = uint64_t(reinterpret_cast<uintptr_t>(b));
        const uint64_t b1 = b0 + bb;
        return (a1 < a0) || (b1 < b0) || (a0 < b1 && b0 < a1);
    };
    const void* escritos_ptr[4] = {aceitos_out_i32, ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32};
    const uint64_t escritos_tam[4] = {bytes_b, bytes_4b, bytes_b, bytes_b};
    const void* lidos_ptr[3] = {alvos_i32, ids_target_i32, pos_atual_i32};
    const uint64_t lidos_tam[3] = {bytes_4b, bytes_4b, bytes_b};
    for (int iw = 0; iw < 4; ++iw) {
        for (int ir = 0; ir < 3; ++ir) {
            if (sobrepoe_ab(escritos_ptr[iw], escritos_tam[iw], lidos_ptr[ir], lidos_tam[ir])) {
                return -1;
            }
        }
        for (int jw = iw + 1; jw < 4; ++jw) {
            if (sobrepoe_ab(escritos_ptr[iw], escritos_tam[iw], escritos_ptr[jw], escritos_tam[jw])) {
                return -1;
            }
        }
    }
    hipLaunchKernelGGL(
        kernel_fn_verificar_greedy_preparar_draft_batched,
        dim3(1u), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, ids_target_i32, pos_atual_i32,
        aceitos_out_i32, ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32,
        uint32_t(B), int32_t(contexto_max)
    );
    return int(hipGetLastError());
}

/**
 * Empacota `[B, 8]` `int32` (`[alvos[r*4..r*4+3], aceitos[r], drafts[0,r], drafts[1,r], drafts[2,r]]`) na GPU.
 *
 * @param alvos_i32 Argmax do target `int32 [B * 4]`.
 * @param aceitos_i32 Quantidade aceita `int32 [B]` (`1..4`).
 * @param drafts_i32 Saída `out_drafts_3` `int32 [3, stride_drafts]`.
 * @param saida_b8_i32 Buffer contíguo de saída `int32 [B, 8]` (`32..256 B` para 1 único D2H sync).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param stride_drafts Stride entre linhas de `drafts_i32` (`>= B`, tipicamente `8`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing, ou código `hipError_t`.
 * @llmdoc Salto v11 (ABI v4): fecha o Mega-Grafo Greedy Batched `1 <= B <= 8` com 1 único D2H de `<= 256 B`.
 */
extern "C" int mk_fn_empacotar_saida_megagrafo_batched(
    const int32_t* alvos_i32,
    const int32_t* aceitos_i32,
    const int32_t* drafts_i32,
    int32_t* saida_b8_i32,
    int B,
    int stride_drafts,
    void* stream_ptr
) {
    if (!alvos_i32 || !aceitos_i32 || !drafts_i32 || !saida_b8_i32 ||
        B <= 0 || B > int(kMaxBLote) || stride_drafts < B) {
        return -1;
    }
    const uint64_t o0 = uint64_t(reinterpret_cast<uintptr_t>(saida_b8_i32));
    const uint64_t o1 = o0 + uint64_t(B) * 8ull * sizeof(int32_t);
    if (o1 < o0) return -1;
    auto sobrepoe = [&](const void* ptr, uint64_t bytes) -> bool {
        const uint64_t p0 = uint64_t(reinterpret_cast<uintptr_t>(ptr));
        const uint64_t p1 = p0 + bytes;
        return (p1 < p0) || (o0 < p1 && p0 < o1);
    };
    if (sobrepoe(alvos_i32, uint64_t(B) * 4ull * sizeof(int32_t)) ||
        sobrepoe(aceitos_i32, uint64_t(B) * sizeof(int32_t)) ||
        sobrepoe(drafts_i32, (2ull * uint64_t(stride_drafts) + uint64_t(B)) * sizeof(int32_t))) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_fn_empacotar_saida_megagrafo_batched,
        dim3(1u), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, aceitos_i32, drafts_i32, saida_b8_i32, uint32_t(B), int32_t(stride_drafts)
    );
    return int(hipGetLastError());
}

/**
 * Calcula os logits BF16 `[L, V]` de `lm_head` via MFMA `16×16×16` NT streaming + máximos por bloco `[L, n_blks]`.
 *
 * @param mixed Entrada misturada final BF16 `[L, 2560]`.
 * @param w_lm Peso `lm_head.weight` BF16 `[V, 2560]`.
 * @param logits_out_bf16 Saída BF16 `[L, V]` residente em L2/MALL (`<= 15,89 MiB` para `L=32, V=248320`).
 * @param max_vals_out Saída FP32 `[L, n_blks]` (`n_blks = min((V + 511) / 512, 304)`).
 * @param L Quantidade de tokens (`1 <= L <= 32`; `L = 4 * B` no Mega-Grafo `B = 1..8` `temp > 0`).
 * @param V Tamanho do vocabulário (`248320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Salto v18/v19 (ABI v6): substitui `poda2 + F.linear` duplicados no caminho `temp > 0` (`B = 1..8`, `L <= 32`)
 *         por 1 única leitura NT de `w_lm` BF16 (`M_TILES=1` em `L<=16`, `M_TILES=2` em `17<=L<=32`), mantendo
 *         `0 spill`, `<= 128 VGPRs` e `0 ds_bpermute`.
 */
extern "C" int mk_fn_lm_head_logits_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    uint16_t* logits_out_bf16,
    float* max_vals_out,
    int L,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_lm || !logits_out_bf16 || !max_vals_out || L <= 0 || L > int(kMaxLDec) || V <= 0) {
        return -1;
    }
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L <= 4) {
        hipLaunchKernelGGL(
            kernel_fn_lm_head_logits_mfma_l4_bf16,
            dim3(n_blks), dim3(1024u), 0, stream,
            mixed, w_lm, logits_out_bf16, max_vals_out, uint32_t(L), uint32_t(V), n_blks
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_logits_mfma_bf16<1u>),
            dim3(n_blks), dim3(1024u), 0, stream,
            mixed, w_lm, logits_out_bf16, max_vals_out, uint32_t(L), uint32_t(V), n_blks
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_lm_head_logits_mfma_bf16<2u>),
            dim3(n_blks), dim3(1024u), 0, stream,
            mixed, w_lm, logits_out_bf16, max_vals_out, uint32_t(L), uint32_t(V), n_blks
        );
    }
    return int(hipGetLastError());
}

/**
 * Amostra e verifica rascunhos MTP3 (`T=4, B=1`) com exatidão Leviathan `δ = 0` e prepara os controles do draft na GPU.
 *
 * @param logits_bf16 Logits BF16 `[4, V]` gerados por `mk_fn_lm_head_logits_bf16`.
 * @param max_vals_blks Máximos FP32 `[4, n_blks]` gerados por `mk_fn_lm_head_logits_bf16`.
 * @param hist_bf16_scratch Scratch GPU `uint32 [4, 65536]` (`1 MiB` residente em L2).
 * @param ids_target_i32 Entradas do target `int32 [4]` (`[tok_atual, d0, d1, d2]`).
 * @param pos_atual_i32 Posição lógica `int32 [1]`.
 * @param params_u32 Parâmetros mutáveis `uint32 [6]`: `[inv_temp_f32_bits, top_p_f32_bits, min_p_f32_bits, top_k_u32, seed_lo, seed_hi]`.
 * @param scratch_linhas_i32 Scratch GPU `int32 [8]` (`[tok_escolhido[0..3], aceito_flag[0..3]]`).
 * @param alvos_out_i32 Saída `int32 [4]` com os tokens amostrados/aceitos.
 * @param aceitos_out_i32 Saída `int32 [1]` com `aceitos in [1, 4]`.
 * @param ids_draft_sync_i32 Saída `int32 [4]` preenchida para a camada draft (`toks[0..aceitos-1]` + repetição do último).
 * @param pos_draft_1_i32 Saída `int32 [1]` (`min(contexto_max - 1, pos + aceitos)`).
 * @param pos_draft_2_i32 Saída `int32 [1]` (`min(contexto_max - 1, pos + aceitos + 1)`).
 * @param V Tamanho do vocabulário (`248320`).
 * @param contexto_max Limite máximo de contexto (`>= 1`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing, ou código `hipError_t`.
 * @llmdoc Salto v18 (ABI v6): ponte 100% GPU CUDAGraph-safe entre Target e Commit/Rollback + Draft MTP3 no Mega-Grafo
 *         `B=1` `temp > 0`. Preserva distribuição marginal matematicamente exata (`δ = 0`) sob `temperatura > 0`,
 *         `top_k`, `min_p` e `top_p`, sem sync D2H intermediário, sem `torch.sort`/`topk` e com `0 ds_bpermute`.
 */
extern "C" int mk_fn_amostrar_leviathan_preparar_draft_b1(
    const uint16_t* logits_bf16,
    const float* max_vals_blks,
    uint32_t* hist_bf16_scratch,
    const int32_t* ids_target_i32,
    const int32_t* pos_atual_i32,
    const uint32_t* params_u32,
    int32_t* scratch_linhas_i32,
    int32_t* alvos_out_i32,
    int32_t* aceitos_out_i32,
    int32_t* ids_draft_sync_i32,
    int32_t* pos_draft_1_i32,
    int32_t* pos_draft_2_i32,
    int V,
    int contexto_max,
    void* stream_ptr
) {
    if (!logits_bf16 || !max_vals_blks || !hist_bf16_scratch || !ids_target_i32 || !pos_atual_i32 ||
        !params_u32 || !scratch_linhas_i32 || !alvos_out_i32 || !aceitos_out_i32 ||
        !ids_draft_sync_i32 || !pos_draft_1_i32 || !pos_draft_2_i32 ||
        V <= 0 || contexto_max < 1) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(hist_bf16_scratch) & 15u) != 0u) {
        return -1;
    }
    auto sobrepoe_ab = [](const void* a, uint64_t ta, const void* b, uint64_t tb) -> bool {
        const uint64_t a0 = uint64_t(reinterpret_cast<uintptr_t>(a));
        const uint64_t a1 = a0 + ta;
        const uint64_t b0 = uint64_t(reinterpret_cast<uintptr_t>(b));
        const uint64_t b1 = b0 + tb;
        return (a1 < a0) || (b1 < b0) || (a0 < b1 && b0 < a1);
    };
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    const void* escritos_ptr[7] = {
        hist_bf16_scratch, scratch_linhas_i32, alvos_out_i32, aceitos_out_i32,
        ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32
    };
    const uint64_t escritos_tam[7] = {
        4ull * 65536ull * sizeof(uint32_t),
        8ull * sizeof(int32_t),
        4ull * sizeof(int32_t),
        sizeof(int32_t),
        4ull * sizeof(int32_t),
        sizeof(int32_t),
        sizeof(int32_t),
    };
    const void* lidos_ptr[5] = {
        logits_bf16, max_vals_blks, ids_target_i32, pos_atual_i32, params_u32
    };
    const uint64_t lidos_tam[5] = {
        4ull * uint64_t(V) * sizeof(uint16_t),
        4ull * uint64_t(n_blks) * sizeof(float),
        4ull * sizeof(int32_t),
        sizeof(int32_t),
        6ull * sizeof(uint32_t),
    };
    for (int iw = 0; iw < 7; ++iw) {
        for (int ir = 0; ir < 5; ++ir) {
            if (sobrepoe_ab(escritos_ptr[iw], escritos_tam[iw], lidos_ptr[ir], lidos_tam[ir])) {
                return -1;
            }
        }
        for (int jw = iw + 1; jw < 7; ++jw) {
            if (sobrepoe_ab(escritos_ptr[iw], escritos_tam[iw], escritos_ptr[jw], escritos_tam[jw])) {
                return -1;
            }
        }
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_fn_amostrar_leviathan_b1_linhas,
        dim3(4u), dim3(1024u), 0, stream,
        logits_bf16, max_vals_blks, hist_bf16_scratch, ids_target_i32, params_u32,
        scratch_linhas_i32, uint32_t(V), n_blks
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_fn_consolidar_leviathan_preparar_draft_b1,
        dim3(1u), dim3(64u), 0, stream,
        scratch_linhas_i32, pos_atual_i32, alvos_out_i32, aceitos_out_i32,
        ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32, int32_t(contexto_max)
    );
    return int(hipGetLastError());
}

/**
 * Amostra e verifica rascunhos MTP3 (`T=4, B=1..8`) em lote homogêneo ou misto (greedy + `temp > 0` + vagas dummy)
 * com exatidão Leviathan `δ = 0`, fail-loud D-R32-1 (`NaN`/`+Inf` -> `-1` e `aceitos=0`) e preparação do draft na GPU.
 *
 * @param logits_bf16 Logits BF16 `[4 * B, V]` gerados por `mk_fn_lm_head_logits_bf16`.
 * @param max_vals_blks Máximos FP32 `[4 * B, n_blks]` gerados por `mk_fn_lm_head_logits_bf16`.
 * @param hist_bf16_scratch Scratch GPU `uint32 [4 * B, 65536]` (`<= 8 MiB` em `B=8`).
 * @param ids_target_i32 Entradas do target `int32 [4 * B]` (`[tok_atual, d0, d1, d2]` por vaga).
 * @param pos_atual_i32 Posição lógica por vaga `int32 [B]`.
 * @param params_lote_u32 Parâmetros mutáveis `uint32 [B, 6]`: `[inv_temp_f32_bits, top_p_f32_bits, min_p_f32_bits, top_k_u32, seed_lo, seed_hi]`.
 * @param flags_vaga_u32 Modo por vaga `uint32 [B]`: `0` = dummy (ignorada sem erro), `1` = `temp > 0` (Leviathan `δ = 0`), `2` = greedy.
 * @param scratch_lote_i32 Scratch GPU `int32 [B, 8]` (`[tok_escolhido[0..3], flag[0..3]]` por vaga).
 * @param alvos_out_i32 Saída `int32 [4 * B]` com tokens amostrados/aceitos (ou `-1` fail-loud D-R32-1).
 * @param aceitos_out_i32 Saída `int32 [B]` com `aceitos in [1, 4]` (ou `0` fail-loud D-R32-1 em vaga ativa).
 * @param ids_draft_sync_i32 Saída `int32 [4 * B]` preenchida para a camada draft (`toks[0..aceitos-1]` + repetição do último).
 * @param pos_draft_1_i32 Saída `int32 [B]` (`min(contexto_max - 1, pos + aceitos)`).
 * @param pos_draft_2_i32 Saída `int32 [B]` (`min(contexto_max - 1, pos + aceitos + 1)`).
 * @param B Tamanho do bucket (`1 <= B <= 8`).
 * @param V Tamanho do vocabulário (`248320`).
 * @param contexto_max Limite máximo de contexto (`>= 4`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing, ou código `hipError_t`.
 * @llmdoc Frente F1-Flash (ABI v6): estende o Mega-Grafo `temp > 0` para lote `B = 1..8` e lotes mistos
 *         (greedy + `temp > 0` + vagas dummy) com `Grid = (4, B)` `Block = 1024`, partição contígua livre de corrida
 *         de ULP em `top_p`/residual, sanitização de `top_k`, fail-loud D-R32-1 em `NaN`/`+Inf`, `0` spill,
 *         `<= 128` VGPRs e `0 ds_bpermute`.
 */
extern "C" int mk_fn_amostrar_leviathan_preparar_draft_lote(
    const uint16_t* logits_bf16,
    const float* max_vals_blks,
    uint32_t* hist_bf16_scratch,
    const int32_t* ids_target_i32,
    const int32_t* pos_atual_i32,
    const uint32_t* params_lote_u32,
    const uint32_t* flags_vaga_u32,
    int32_t* scratch_lote_i32,
    int32_t* alvos_out_i32,
    int32_t* aceitos_out_i32,
    int32_t* ids_draft_sync_i32,
    int32_t* pos_draft_1_i32,
    int32_t* pos_draft_2_i32,
    int B,
    int V,
    int contexto_max,
    void* stream_ptr
) {
    if (!logits_bf16 || !max_vals_blks || !hist_bf16_scratch || !ids_target_i32 || !pos_atual_i32 ||
        !params_lote_u32 || !flags_vaga_u32 || !scratch_lote_i32 || !alvos_out_i32 || !aceitos_out_i32 ||
        !ids_draft_sync_i32 || !pos_draft_1_i32 || !pos_draft_2_i32 ||
        B <= 0 || B > int(kMaxBLote) || V <= 0 || contexto_max < 4) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(hist_bf16_scratch) & 15u) != 0u) {
        return -1;
    }
    auto sobrepoe_ab = [](const void* a, uint64_t ta, const void* b, uint64_t tb) -> bool {
        const uint64_t a0 = uint64_t(reinterpret_cast<uintptr_t>(a));
        const uint64_t a1 = a0 + ta;
        const uint64_t b0 = uint64_t(reinterpret_cast<uintptr_t>(b));
        const uint64_t b1 = b0 + tb;
        return (a1 < a0) || (b1 < b0) || (a0 < b1 && b0 < a1);
    };
    const uint64_t ub = uint64_t(B);
    const uint64_t ul = ub * 4ull;
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    const void* escritos_ptr[7] = {
        hist_bf16_scratch, scratch_lote_i32, alvos_out_i32, aceitos_out_i32,
        ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32
    };
    const uint64_t escritos_tam[7] = {
        ul * 65536ull * sizeof(uint32_t),
        ub * 8ull * sizeof(int32_t),
        ul * sizeof(int32_t),
        ub * sizeof(int32_t),
        ul * sizeof(int32_t),
        ub * sizeof(int32_t),
        ub * sizeof(int32_t),
    };
    const void* lidos_ptr[6] = {
        logits_bf16, max_vals_blks, ids_target_i32, pos_atual_i32, params_lote_u32, flags_vaga_u32
    };
    const uint64_t lidos_tam[6] = {
        ul * uint64_t(V) * sizeof(uint16_t),
        ul * uint64_t(n_blks) * sizeof(float),
        ul * sizeof(int32_t),
        ub * sizeof(int32_t),
        ub * 6ull * sizeof(uint32_t),
        ub * sizeof(uint32_t),
    };
    for (int iw = 0; iw < 7; ++iw) {
        for (int ir = 0; ir < 6; ++ir) {
            if (sobrepoe_ab(escritos_ptr[iw], escritos_tam[iw], lidos_ptr[ir], lidos_tam[ir])) {
                return -1;
            }
        }
        for (int jw = iw + 1; jw < 7; ++jw) {
            if (sobrepoe_ab(escritos_ptr[iw], escritos_tam[iw], escritos_ptr[jw], escritos_tam[jw])) {
                return -1;
            }
        }
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (B >= 2 && V >= 4096 && (uint32_t(V) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(logits_bf16) & 15u) == 0u) {
        hipLaunchKernelGGL(
            kernel_fn_leviathan_k3_prefiltro_sharded,
            dim3(kFnLevShards, 4u * uint32_t(B)), dim3(512u), 0, stream,
            logits_bf16, max_vals_blks, hist_bf16_scratch, params_lote_u32, flags_vaga_u32,
            uint32_t(B), uint32_t(V), n_blks
        );
        const hipError_t err0 = hipGetLastError();
        if (err0 != hipSuccess) return int(err0);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_amostrar_leviathan_lote_linhas<true>),
            dim3(4u, uint32_t(B)), dim3(1024u), 0, stream,
            logits_bf16, max_vals_blks, hist_bf16_scratch, ids_target_i32, params_lote_u32, flags_vaga_u32,
            scratch_lote_i32, uint32_t(B), uint32_t(V), n_blks
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_fn_amostrar_leviathan_lote_linhas<false>),
            dim3(4u, uint32_t(B)), dim3(1024u), 0, stream,
            logits_bf16, max_vals_blks, hist_bf16_scratch, ids_target_i32, params_lote_u32, flags_vaga_u32,
            scratch_lote_i32, uint32_t(B), uint32_t(V), n_blks
        );
    }
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_fn_consolidar_leviathan_preparar_draft_lote,
        dim3(1u), dim3(64u), 0, stream,
        scratch_lote_i32, pos_atual_i32, flags_vaga_u32, alvos_out_i32, aceitos_out_i32,
        ids_draft_sync_i32, pos_draft_1_i32, pos_draft_2_i32, uint32_t(B), int32_t(contexto_max)
    );
    return int(hipGetLastError());
}

/**
 * Executa o passo GDN fundido com Deferred Register-Replay (Zero-Snapshot, 0-ULP Bit-Exato) para `B` slots (`1..8`).
 *
 * @param qkvzba Projeção projetada BF16 `[B * T, 16480]`.
 * @param conv_ptrs Vetor GPU `uint64 [B]` com ponteiros para `conv_state[layer][slot_r]`.
 * @param s_ptrs Vetor GPU `uint64 [B]` com ponteiros para `replayssm.ckpt[layer][slot_r]`.
 * @param slot_ids Vetor GPU `int32 [B]` com o índice físico de cada vaga (`0..n_vagas-1` ou `< 0` para dummy).
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` com quantidade de tokens pendentes de replay (`0..T_cap`).
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` com índice ping-pong (`0` ou `1`) do buffer pendente.
 * @param gdn_replay_buf_camada Buffer ping-pong FP32 `[2, n_vagas, T_cap, 48, 260]` alinhado a 16 B.
 * @param w_conv,a_log,dt_bias,w_norm Pesos da camada GDN.
 * @param gated_out Saída BF16 `[B * T, 6144]` pronta para `mk_fn_out_proj_hc_injetar_bf16`.
 * @param gdn_conv_stride Stride em colunas de `conv_state` (`>= 3`, tipicamente `10`).
 * @param n_vagas Capacidade total de vagas em `dev_gdn_replay_n`/`dev_gdn_buf_idx`/`gdn_replay_buf_camada`.
 * @param T_cap Capacidade máxima de passos por vaga no buffer de replay (`>= T`, tipicamente `8`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Ciclo 5A (ABI v7): reduz o tráfego HBM3 do estado `S` de `7×` para `2×` em `T=4` (e de `11×` para `2×`
 *         em `T=8`), preservando equivalência 0-ULP bit-exata frente ao caminho `s_snaps + rollback`, com
 *         `SPLIT_DV=6/3/2` em `B=1..3` e single-launch em `B>=4`, `0 ds_bpermute`, `<= 128 VGPRs` e `0` spill.
 */
extern "C" int mk_fn_gdn_passo_fundido_replay_bf16(
    const uint16_t* qkvzba,
    const uint64_t* conv_ptrs,
    const uint64_t* s_ptrs,
    const int32_t* slot_ids,
    const int32_t* dev_gdn_replay_n,
    const int32_t* dev_gdn_buf_idx,
    float* gdn_replay_buf_camada,
    const uint16_t* w_conv,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* w_norm,
    uint16_t* gated_out,
    int gdn_conv_stride,
    int n_vagas,
    int T_cap,
    int B,
    int T,
    void* stream_ptr
) {
    if (!qkvzba || !conv_ptrs || !s_ptrs || !slot_ids || !dev_gdn_replay_n || !dev_gdn_buf_idx ||
        !gdn_replay_buf_camada || !w_conv || !a_log || !dt_bias || !w_norm || !gated_out ||
        gdn_conv_stride < 3 || n_vagas <= 0 || T_cap < T ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(gdn_replay_buf_camada) & 15u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (B <= 3) {
        if (B == 1) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gdn_passo_fundido_replay_splitdv_bf16<6u>),
                dim3(kGdnHv, 1u, 6u), dim3(256), 0, stream,
                qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
                slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
                gated_out, uint32_t(gdn_conv_stride), uint32_t(n_vagas), uint32_t(T_cap), 1u, uint32_t(T)
            );
        } else if (B == 2) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gdn_passo_fundido_replay_splitdv_bf16<3u>),
                dim3(kGdnHv, 2u, 3u), dim3(512), 0, stream,
                qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
                slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
                gated_out, uint32_t(gdn_conv_stride), uint32_t(n_vagas), uint32_t(T_cap), 2u, uint32_t(T)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_fn_gdn_passo_fundido_replay_splitdv_bf16<2u>),
                dim3(kGdnHv, uint32_t(B), 2u), dim3(512), 0, stream,
                qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
                slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
                gated_out, uint32_t(gdn_conv_stride), uint32_t(n_vagas), uint32_t(T_cap), uint32_t(B), uint32_t(T)
            );
        }
        const hipError_t err1 = hipGetLastError();
        if (err1 != hipSuccess) return int(err1);
        const uint32_t L = uint32_t(B) * uint32_t(T);
        hipLaunchKernelGGL(
            kernel_fn_gdn_rmsnorm_gate_inplace_bf16,
            dim3(kGdnHv, L), dim3(64), 0, stream,
            qkvzba, w_norm, gated_out, L
        );
        return int(hipGetLastError());
    }
    hipLaunchKernelGGL(
        kernel_fn_gdn_passo_fundido_replay_batched_bf16,
        dim3(kGdnHv, uint32_t(B)), dim3(512), 0, stream,
        qkvzba, conv_ptrs, w_conv, a_log, dt_bias, w_norm, s_ptrs,
        slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
        gated_out, uint32_t(gdn_conv_stride), uint32_t(n_vagas), uint32_t(T_cap), uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Materializa em HBM3 os passos de replay GDN pendentes para uma lista de slots (`slot_ids[0..n_slots-1]`) e zera
 * `dev_gdn_replay_n[slot] = 0` (0-ULP bit-exato).
 *
 * @param gdn_s_base_ptrs Matriz GPU `uint64 [n_camadas_gdn, n_vagas]` com ponteiros para `replayssm.ckpt[layer][slot]`.
 * @param slot_ids Vetor GPU `int32 [n_slots]` com os índices dos slots a comitar.
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` (lido no replay e zerado ao final para os slots informados).
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` com o índice ping-pong do buffer pendente.
 * @param gdn_replay_buf_all Buffer FP32 `[n_camadas_gdn, 2, n_vagas, T_cap, 48, 260]` alinhado a 16 B.
 * @param n_camadas_gdn Quantidade de camadas GDN (`1 <= n_camadas_gdn <= 36`, tipicamente `36`).
 * @param n_vagas Capacidade total de vagas.
 * @param T_cap Capacidade máxima de passos por vaga no buffer de replay (`>= 1`).
 * @param n_slots Quantidade de slots na lista `slot_ids` (`0 <= n_slots <= n_vagas`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Ciclo 5A (ABI v7): usado sob demanda antes de qualquer leitura externa de `replayssm.ckpt` (Tier-2 RAM,
 *         finalização/evicção, prefill incremental, fallback para `persistente.hsaco` ou debug).
 */
extern "C" int mk_fn_gdn_commit_replay_slots(
    const uint64_t* gdn_s_base_ptrs,
    const int32_t* slot_ids,
    int32_t* dev_gdn_replay_n,
    const int32_t* dev_gdn_buf_idx,
    const float* gdn_replay_buf_all,
    int n_camadas_gdn,
    int n_vagas,
    int T_cap,
    int n_slots,
    void* stream_ptr
) {
    if (n_slots == 0) return 0;
    if (!gdn_s_base_ptrs || !slot_ids || !dev_gdn_replay_n || !dev_gdn_buf_idx || !gdn_replay_buf_all ||
        n_camadas_gdn <= 0 || n_camadas_gdn > int(kGdnCamadas) || n_vagas <= 0 || T_cap <= 0 ||
        n_slots < 0 || n_slots > n_vagas) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(gdn_replay_buf_all) & 15u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_fn_gdn_commit_replay_aplicar,
        dim3(kGdnHv, uint32_t(n_camadas_gdn), uint32_t(n_slots)), dim3(512), 0, stream,
        gdn_s_base_ptrs, slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_all,
        uint32_t(n_camadas_gdn), uint32_t(n_vagas), uint32_t(T_cap), uint32_t(n_slots)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_fn_gdn_zerar_replay_slots,
        dim3(1u), dim3(64u), 0, stream,
        slot_ids, dev_gdn_replay_n, uint32_t(n_vagas), uint32_t(n_slots)
    );
    return int(hipGetLastError());
}

/**
 * Executa commit leve de `ple_conv_state` + 36 `conv_state` GDN e marca o Deferred Register-Replay
 * (`dev_gdn_replay_n[slot] = aceitos`, `dev_gdn_buf_idx[slot] ^= 1`) sem chamar `rollback_gdn_s_batched` (`0×` HBM3 em `S`).
 *
 * @param ple_conv_ptrs Vetor GPU `uint64 [B]` com ponteiros para `ple_conv_state[slot_r]` (opcional).
 * @param ent_ple_conv Janela estendida PLE `[B, 10240, 9 + T]` BF16 (opcional).
 * @param gdn_conv_ptrs Matriz GPU `uint64 [36, B_stride_ptrs]` com ponteiros para `conv_state`.
 * @param qkvzba_gdn_all Projeções GDN `[36, L_cap, stride_qkv]` BF16 do passo atual.
 * @param aceitos_por_req Vetor GPU `int32 [B]` com `aceitos` (`1..T`).
 * @param slot_ids Vetor GPU `int32 [B]` com o índice físico de cada vaga (`0..n_vagas-1` ou `< 0` para dummy).
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` atualizado com `aceitos`.
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` alternado (`^= 1`).
 * @param ple_conv_stride,gdn_conv_stride,B_stride_ptrs,L_cap,stride_qkv Dimensões dos pools de convolução.
 * @param n_vagas Capacidade total de vagas em `dev_gdn_replay_n`/`dev_gdn_buf_idx`.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Ciclo 5A (ABI v7): 100% CUDAGraph-safe (0 host sync), elimina 100% do tráfego HBM3 de `rollback_gdn_s_batched`.
 */
extern "C" int mk_fn_commit_conv_e_marcar_replay_batched(
    const uint64_t* ple_conv_ptrs,
    const uint16_t* ent_ple_conv,
    const uint64_t* gdn_conv_ptrs,
    const uint16_t* qkvzba_gdn_all,
    const int32_t* aceitos_por_req,
    const int32_t* slot_ids,
    int32_t* dev_gdn_replay_n,
    int32_t* dev_gdn_buf_idx,
    int ple_conv_stride,
    int gdn_conv_stride,
    int B_stride_ptrs,
    int L_cap,
    int stride_qkv,
    int n_vagas,
    int B,
    int T,
    void* stream_ptr
) {
    if (!gdn_conv_ptrs || !qkvzba_gdn_all || !aceitos_por_req || !slot_ids ||
        !dev_gdn_replay_n || !dev_gdn_buf_idx ||
        ple_conv_stride < 9 || gdn_conv_stride < 3 ||
        B_stride_ptrs < B || L_cap < B * T || stride_qkv < int(kGdnConvC) || n_vagas <= 0 ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_fn_commit_conv_ple_gdn_batched,
        dim3(40u, kGdnCamadas + 1u, uint32_t(B)), dim3(256), 0, stream,
        ple_conv_ptrs, ent_ple_conv, gdn_conv_ptrs, qkvzba_gdn_all, aceitos_por_req,
        uint32_t(ple_conv_stride), uint32_t(gdn_conv_stride),
        uint32_t(B_stride_ptrs), uint32_t(L_cap), uint32_t(stride_qkv), uint32_t(B), uint32_t(T)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_fn_marcar_gdn_replay_batched,
        dim3(1u), dim3(64u), 0, stream,
        aceitos_por_req, slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx,
        uint32_t(n_vagas), uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa o prólogo fundido MTP3 (`embed_gather + gemma_rmsnorm(2560) || gemma_rmsnorm(10240)`) em 1 lançamento.
 *
 * @param ids_in Vetor GPU `int32 [L]` com IDs de tokens do draft MTP3.
 * @param w_embed Tabela `model.embed_tokens.weight` BF16 `[248320, 2560]`.
 * @param w_norm_e Peso `draft::mtp.pre_fc_norm_embedding.weight` BF16 `[2560]`.
 * @param x_in Entrada oculta HC BF16 `[L, 10240]`.
 * @param w_norm_h Peso `draft::mtp.pre_fc_norm_hidden.weight` BF16 `[10240]`.
 * @param e_n_out Saída embedding normalizado BF16 `[L, 2560]`.
 * @param h_n_out Saída oculto normalizado BF16 `[L, 10240]`.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Onda 2 B=1 (ABI v8, `T6-Flash`, `FLASH_MTP_PROLOGO_FUNDIDO=1`): funde 3 lançamentos em 1 (`0-ULP` bit-idêntico),
 *         elimina escrita/leitura intermediária de `draft_emb`, CUDAGraph-safe, `Occ=4`, 0 spill.
 */
extern "C" int mk_fn_draft_prologo_embed_norms_bf16(
    const int32_t* ids_in,
    const uint16_t* w_embed,
    const uint16_t* w_norm_e,
    const uint16_t* x_in,
    const uint16_t* w_norm_h,
    uint16_t* e_n_out,
    uint16_t* h_n_out,
    int L,
    void* stream_ptr
) {
    if (!ids_in || !w_embed || !w_norm_e || !x_in || !w_norm_h || !e_n_out || !h_n_out ||
        L <= 0 || L > int(kMaxLDec)) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_fn_draft_prologo_embed_norms_bf16,
        dim3(2u * uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_in, w_embed, w_norm_e, x_in, w_norm_h, e_n_out, h_n_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

// =================================================================================================
// PRESENCE PENALTY NATIVO EM GPU (HIP-Graph-safe, Bitmask 31 KB/vaga em L2, Occ=4, 0 spill)
// =================================================================================================

// @llmdoc Aplica `presence_penalty` exata (`z -= pp`, 1x por token único em `S_0 U {d_0..d_{l-1}}`) in-place em
//         `logits_bf16 [B * L, V]` e atualiza `max_vals_blks [B * L, n_blks]` (propagando NaN D-R32-1) quando
//         `max_vals_blks != nullptr` e ao menos um logit da linha foi alterado. Saída imediata quando `pp == 0.0f`
//         ou vaga dummy (`slot < 0`). `Grid = (L, B)`, `Block = 256`, `Occ = 4`, `0` spill, `0 ds_bpermute`.
__global__ __launch_bounds__(256, 4) void kernel_fn_aplicar_presence_penalty_lote_bf16(
    uint16_t* __restrict__ logits_bf16,
    float* __restrict__ max_vals_blks,
    const uint32_t* __restrict__ presenca_bits_u32,
    const int32_t* __restrict__ ids_spec_i32,
    const int32_t* __restrict__ slot_ids_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t L,
    int32_t n_slots,
    uint32_t V,
    uint32_t v_words,
    uint32_t n_blks
) {
    const uint32_t l = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (l >= L || b >= B) return;

    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) return;

    const float pp = pp_lote_f32[b];
    if (pp == 0.0f) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t g = b * L + l;
    uint16_t* __restrict__ row_logits = logits_bf16 + uint64_t(g) * uint64_t(V);

    if (!isfinite(pp)) {
        if (tid == 0u) {
            row_logits[0] = 0x7FC0u;
            if (max_vals_blks != nullptr && n_blks > 0u) {
                max_vals_blks[uint64_t(g) * uint64_t(n_blks)] = NAN;
            }
        }
        return;
    }

    __shared__ uint32_t s_mudou;
    __shared__ float s_max_w[4];
    if (tid == 0u) s_mudou = 0u;
    __syncthreads();

    const uint32_t* __restrict__ bits_slot = presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words);
    uint32_t mudou_loc = 0u;

    for (uint32_t w = tid; w < v_words; w += 256u) {
        uint32_t mask = bits_slot[w];
        if (mask == 0u) continue;
        mudou_loc = 1u;
        while (mask != 0u) {
            const uint32_t bit = uint32_t(__ffs(int(mask)) - 1);
            mask &= (mask - 1u);
            const uint32_t v = (w << 5) + bit;
            if (v < V) {
                const float z = bf16_para_f32(row_logits[v]);
                if (isfinite(z)) {
                    row_logits[v] = f32_para_bf16_rne(z - pp);
                }
            }
        }
    }

    if (tid == 0u && ids_spec_i32 != nullptr && l > 0u) {
        int32_t vistos_spec[16];
        uint32_t n_vistos_spec = 0u;
        const uint32_t l_lim = (l <= 16u) ? l : 16u;
        for (uint32_t j = 0u; j < l_lim; ++j) {
            const int32_t dj = ids_spec_i32[uint64_t(b) * uint64_t(L) + uint64_t(j + 1u)];
            if (dj < 0 || uint32_t(dj) >= V) continue;
            const uint32_t uv = uint32_t(dj);
            if ((bits_slot[uv >> 5] & (1u << (uv & 31u))) != 0u) continue;
            bool dup = false;
            for (uint32_t p = 0u; p < n_vistos_spec; ++p) {
                if (vistos_spec[p] == dj) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            vistos_spec[n_vistos_spec++] = dj;
            mudou_loc = 1u;
            const float z = bf16_para_f32(row_logits[uv]);
            if (isfinite(z)) {
                row_logits[uv] = f32_para_bf16_rne(z - pp);
            }
        }
    }

    if (mudou_loc != 0u) {
        atomicOr(&s_mudou, 1u);
    }
    __syncthreads();

    if (s_mudou == 0u || max_vals_blks == nullptr || n_blks == 0u) {
        return;
    }

    // Recalcula `max_z` exato (propagando NaN D-R32-1) sobre `row_logits` recém-atualizado (quente em L2).
    float mv_loc = -INFINITY;
    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        for (uint32_t idx = tid; idx < n_u4; idx += 256u) {
            const uint4 p = row_u4[idx];
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.x & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.x >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.y & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.y >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.z & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.z >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.w & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.w >> 16)));
        }
        const uint32_t tail_v = (n_u4 << 3) + tid;
        if (tail_v < V) {
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(row_logits[tail_v]));
        }
    } else {
        for (uint32_t v = tid; v < V; v += 256u) {
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(row_logits[v]));
        }
    }

    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    mv_loc = reduzir_max_wave64(mv_loc);
    if (lane == 0u) s_max_w[wave] = mv_loc;
    __syncthreads();

    const float mz = fmax_propagar_nan_f32(
        fmax_propagar_nan_f32(s_max_w[0], s_max_w[1]),
        fmax_propagar_nan_f32(s_max_w[2], s_max_w[3])
    );
    float* __restrict__ row_m = max_vals_blks + uint64_t(g) * uint64_t(n_blks);
    for (uint32_t k = tid; k < n_blks; k += 256u) {
        row_m[k] = mz;
    }
}

// @llmdoc Onda 3C-1 (Presence Penalty Sharded 8× Flash-Next): `Grid = (8, L, B)` (`256` CTAs em `B=8 L=4` = 84%
//         da MI300X), `Block = 256`, `Occ = 4`, 0 spill, `0 ds_bpermute`. Cada shard opera em faixa disjunta
//         `[w_ini, w_fim)` (0 corridas, 0 atômicas) e atualiza sua fatia disjunta de `max_vals_blks` (`0-ULP` bit-exato).
__global__ __launch_bounds__(256, 4) void kernel_fn_aplicar_presence_penalty_sharded_lote_bf16(
    uint16_t* __restrict__ logits_bf16,
    float* __restrict__ max_vals_blks,
    const uint32_t* __restrict__ presenca_bits_u32,
    const int32_t* __restrict__ ids_spec_i32,
    const int32_t* __restrict__ slot_ids_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t L,
    int32_t n_slots,
    uint32_t V,
    uint32_t v_words,
    uint32_t n_blks
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t l = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (s_id >= 8u || l >= L || b >= B) return;

    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) return;

    const float pp = pp_lote_f32[b];
    if (pp == 0.0f) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t g = b * L + l;
    uint16_t* __restrict__ row_logits = logits_bf16 + uint64_t(g) * uint64_t(V);

    if (!isfinite(pp)) {
        if (s_id == 0u && tid == 0u) {
            row_logits[0] = 0x7FC0u;
            if (max_vals_blks != nullptr && n_blks > 0u) {
                max_vals_blks[uint64_t(g) * uint64_t(n_blks)] = NAN;
            }
        }
        return;
    }

    const uint32_t words_per_s = (v_words + 7u) >> 3;
    const uint32_t w_ini = s_id * words_per_s;
    const uint32_t w_fim = (w_ini < v_words) ? ((w_ini + words_per_s < v_words) ? (w_ini + words_per_s) : v_words) : w_ini;
    const uint32_t v_ini = (w_ini << 5 < V) ? (w_ini << 5) : V;
    const uint32_t v_fim = (w_fim << 5 < V) ? (w_fim << 5) : V;

    const uint32_t* __restrict__ bits_slot = presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words);
    for (uint32_t w = w_ini + tid; w < w_fim; w += 256u) {
        uint32_t mask = bits_slot[w];
        if (mask == 0u) continue;
        while (mask != 0u) {
            const uint32_t bit = uint32_t(__ffs(int(mask)) - 1);
            mask &= (mask - 1u);
            const uint32_t v = (w << 5) + bit;
            if (v < V) {
                const float z = bf16_para_f32(row_logits[v]);
                if (isfinite(z)) {
                    row_logits[v] = f32_para_bf16_rne(z - pp);
                }
            }
        }
    }

    if (tid == 0u && ids_spec_i32 != nullptr && l > 0u) {
        int32_t vistos_spec[16];
        uint32_t n_vistos_spec = 0u;
        const uint32_t l_lim = (l <= 16u) ? l : 16u;
        for (uint32_t j = 0u; j < l_lim; ++j) {
            const int32_t dj = ids_spec_i32[uint64_t(b) * uint64_t(L) + uint64_t(j + 1u)];
            if (dj < 0 || uint32_t(dj) >= V) continue;
            const uint32_t uv = uint32_t(dj);
            if (uv < v_ini || uv >= v_fim) continue;
            if ((bits_slot[uv >> 5] & (1u << (uv & 31u))) != 0u) continue;
            bool dup = false;
            for (uint32_t p = 0u; p < n_vistos_spec; ++p) {
                if (vistos_spec[p] == dj) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            vistos_spec[n_vistos_spec++] = dj;
            const float z = bf16_para_f32(row_logits[uv]);
            if (isfinite(z)) {
                row_logits[uv] = f32_para_bf16_rne(z - pp);
            }
        }
    }

    if (max_vals_blks == nullptr || n_blks < 8u) return;
    __syncthreads();

    float mv_loc = -INFINITY;
    const uint32_t v_len = v_fim - v_ini;
    const uint16_t* slice_logits = row_logits + v_ini;
    if ((reinterpret_cast<uintptr_t>(slice_logits) & 15u) == 0u) {
        const uint32_t n_u4 = v_len >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(slice_logits);
        for (uint32_t idx = tid; idx < n_u4; idx += 256u) {
            const uint4 p = row_u4[idx];
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.x & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.x >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.y & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.y >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.z & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.z >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.w & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.w >> 16)));
        }
        const uint32_t tail_v = (n_u4 << 3) + tid;
        if (tail_v < v_len) {
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(slice_logits[tail_v]));
        }
    } else {
        for (uint32_t v = tid; v < v_len; v += 256u) {
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(slice_logits[v]));
        }
    }

    __shared__ float s_max_w[4];
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    mv_loc = reduzir_max_wave64(mv_loc);
    if (lane == 0u) s_max_w[wave] = mv_loc;
    __syncthreads();

    const float mz = fmax_propagar_nan_f32(
        fmax_propagar_nan_f32(s_max_w[0], s_max_w[1]),
        fmax_propagar_nan_f32(s_max_w[2], s_max_w[3])
    );
    const uint32_t blk_ini = (s_id * n_blks) >> 3;
    const uint32_t blk_fim = ((s_id + 1u) * n_blks) >> 3;
    float* __restrict__ row_m = max_vals_blks + uint64_t(g) * uint64_t(n_blks);
    for (uint32_t k = blk_ini + tid; k < blk_fim; k += 256u) {
        row_m[k] = mz;
    }
}

// @llmdoc Marca no bitmask GPU `presenca_bits_u32 [n_slots, v_words]` os `aceitos_out_i32[b]` tokens aceitos em
//         `alvos_out_i32 [B, stride_alvos]` dentro do próprio Mega-Grafo (suportando Overlap Host-GPU com 0 H2D).
//         `Grid = 1`, `Block = 64`, `Occ = 4`, `0` LDS, `0` spill, `0 ds_bpermute`.
__global__ __launch_bounds__(64, 4) void kernel_fn_marcar_presenca_aceitos_lote(
    const int32_t* __restrict__ alvos_out_i32,
    const int32_t* __restrict__ aceitos_out_i32,
    const int32_t* __restrict__ slot_ids_i32,
    uint32_t* __restrict__ presenca_bits_u32,
    uint32_t B,
    uint32_t stride_alvos,
    uint32_t max_aceitos,
    int32_t n_slots,
    uint32_t V,
    uint32_t v_words
) {
    const uint32_t b = threadIdx.x;
    if (b >= B) return;
    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) return;
    int32_t n_acc = aceitos_out_i32[b];
    if (n_acc <= 0) return;
    if (uint32_t(n_acc) > max_aceitos) n_acc = int32_t(max_aceitos);
    if (uint32_t(n_acc) > stride_alvos) n_acc = int32_t(stride_alvos);
    uint32_t* __restrict__ bits_slot = presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words);
    const int32_t* __restrict__ alvos_b = alvos_out_i32 + uint64_t(b) * uint64_t(stride_alvos);
    for (int32_t k = 0; k < n_acc; ++k) {
        const int32_t tok = alvos_b[k];
        if (tok >= 0 && uint32_t(tok) < V) {
            const uint32_t uv = uint32_t(tok);
            atomicOr(&bits_slot[uv >> 5], 1u << (uv & 31u));
        }
    }
}

/**
 * Aplica `presence_penalty` nativo em GPU (in-place em `logits_bf16` + recomputação exata de `max_vals_blks`)
 * para Mega-Grafo MTP3 (`L=4`) e DFlash2 (`L=T`), mantendo 100% compatibilidade com HIP Graph e `0` overhead
 * quando `pp_lote_f32[b] == 0.0f`.
 *
 * @param logits_bf16 Logits BF16 `[B * L, V]` modificados in-place antes do kernel de amostragem.
 * @param max_vals_blks Máximos FP32 `[B * L, n_blks]` atualizados quando alterado (`nullptr` no DFlash2).
 * @param presenca_bits_u32 Bitmask persistente `uint32 [n_slots, (V+31)/32]` de tokens gerados por vaga.
 * @param ids_spec_i32 Rascunhos especulativos `int32 [B * L]` (`ids_target` em MTP3 ou `ids_bloco_out` em DFlash2; opcional).
 * @param slot_ids_i32 Índices físicos das vagas `int32 [B]` (`< 0` = dummy ignorada).
 * @param pp_lote_f32 Penalidades `presence_penalty` `float32 [B]` em `[-2.0, 2.0]` (`0.0` = no-op).
 * @param B Tamanho do bucket (`1 <= B <= 8`).
 * @param L Largura especulativa por vaga (`1 <= L <= 16`).
 * @param n_slots Capacidade total de vagas em `presenca_bits_u32`.
 * @param V Tamanho do vocabulário (`248320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Reabilita Mega-Grafo `B=1..8` e DFlash2 com `presence_penalty != 0.0` preservando `Occ=4`, `0` spill,
 *         `0 ds_bpermute`, paridade RNE bit-exata para `±0.5/±1.0/±1.5/±2.0` e fail-loud D-R32-1.
 */
extern "C" int mk_fn_aplicar_presence_penalty_lote_bf16(
    uint16_t* logits_bf16,
    float* max_vals_blks,
    const uint32_t* presenca_bits_u32,
    const int32_t* ids_spec_i32,
    const int32_t* slot_ids_i32,
    const float* pp_lote_f32,
    int B,
    int L,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!logits_bf16 || !presenca_bits_u32 || !slot_ids_i32 || !pp_lote_f32 ||
        B <= 0 || B > int(kMaxBLote) || L <= 0 || L > 16 || n_slots <= 0 || V <= 0) {
        return -1;
    }
    const uint32_t uV = uint32_t(V);
    const uint32_t v_words = (uV + 31u) >> 5;
    const uint32_t n_blks_cap = (uV + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    if (uV >= 4096u && (!max_vals_blks || n_blks >= 8u)) {
        hipLaunchKernelGGL(
            kernel_fn_aplicar_presence_penalty_sharded_lote_bf16,
            dim3(8u, uint32_t(L), uint32_t(B)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            logits_bf16, max_vals_blks, presenca_bits_u32, ids_spec_i32, slot_ids_i32, pp_lote_f32,
            uint32_t(B), uint32_t(L), int32_t(n_slots), uV, v_words, n_blks
        );
    } else {
        hipLaunchKernelGGL(
            kernel_fn_aplicar_presence_penalty_lote_bf16,
            dim3(uint32_t(L), uint32_t(B)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            logits_bf16, max_vals_blks, presenca_bits_u32, ids_spec_i32, slot_ids_i32, pp_lote_f32,
            uint32_t(B), uint32_t(L), int32_t(n_slots), uV, v_words, n_blks
        );
    }
    return int(hipGetLastError());
}

/**
 * Atualiza o bitmask GPU `presenca_bits_u32` com os tokens aceitos no passo atual dentro do próprio Mega-Grafo.
 *
 * @param alvos_out_i32 Tokens aceitos/amostrados `int32 [B, stride_alvos]`.
 * @param aceitos_out_i32 Contagem de tokens aceitos por vaga `int32 [B]` (`0` em falha D-R32-1).
 * @param slot_ids_i32 Índices físicos das vagas `int32 [B]` (`< 0` = dummy ignorada).
 * @param presenca_bits_u32 Bitmask persistente `uint32 [n_slots, (V+31)/32]`.
 * @param B Tamanho do bucket (`1 <= B <= 8`).
 * @param stride_alvos Stride de `alvos_out_i32` por vaga (`4` em MTP3, `T` em DFlash2).
 * @param max_aceitos Limite superior de tokens aceitos por passo (`4` ou `T`).
 * @param n_slots Capacidade total de vagas em `presenca_bits_u32`.
 * @param V Tamanho do vocabulário (`248320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Garante atualização atômica 100% GPU compatível com Overlap Host-GPU (`0` H2D por passo).
 */
extern "C" int mk_fn_marcar_presenca_aceitos_lote(
    const int32_t* alvos_out_i32,
    const int32_t* aceitos_out_i32,
    const int32_t* slot_ids_i32,
    uint32_t* presenca_bits_u32,
    int B,
    int stride_alvos,
    int max_aceitos,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!alvos_out_i32 || !aceitos_out_i32 || !slot_ids_i32 || !presenca_bits_u32 ||
        B <= 0 || B > int(kMaxBLote) || stride_alvos <= 0 || max_aceitos <= 0 || n_slots <= 0 || V <= 0) {
        return -1;
    }
    const uint32_t uV = uint32_t(V);
    const uint32_t v_words = (uV + 31u) >> 5;
    hipLaunchKernelGGL(
        kernel_fn_marcar_presenca_aceitos_lote,
        dim3(1u), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_out_i32, aceitos_out_i32, slot_ids_i32, presenca_bits_u32,
        uint32_t(B), uint32_t(stride_alvos), uint32_t(max_aceitos), int32_t(n_slots), uV, v_words
    );
    return int(hipGetLastError());
}
