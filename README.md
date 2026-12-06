# sn56quantize

Submission untuk task kuantisasi model teks (turnamen Gradients-on-Demand): menerima satu model beserta data train dan kalibrasi, lalu menghasilkan checkpoint terkuantisasi dalam batas waktu `--hours-to-complete`. Ada dua track, `fixed` (task `QuantFixedTask`, spesifikasi kuantisasi diberikan) dan `freeform` (task `QuantFreeformTask`, artefak dengan codec sendiri yang di-decode oleh `decoder/decode.py`).

## Ringkasan Alur

1. `src/main.py` (entrypoint `python -m src.main`) adalah supervisor tanpa torch. Ia mem-parse task (`src/core/contract.py`), menjalankan `src/worker.py` sebagai proses anak, me-relaunch worker bila mati (selama waktu cukup, batas `constants.MAX_RELAUNCHES`), dan menghentikannya saat waktu habis. Bila output tidak valid, ia menjalankan fallback (`--fallback`) yang mempublikasikan floor dari file model saja. Exit code `0` hanya bila folder output lolos `verify_output` (`src/core/publish.py`).
2. `src/worker.py` memilih track dari `task_type`, lalu: (a) `route.run_floor` mempublikasikan floor lebih dulu, (b) `src/core/prepare.py` memuat model dan data, menghitung loss kalibrasi dan menjalankan probe, (c) `route.run_stages` menjalankan tahap training/pencarian. Kegagalan di (b) atau (c) dicatat di log dan floor tetap menjadi output.
3. Track `fixed` (`src/fixed/`):
   - floor: kuantiser min-max numpy dengan pencarian clip per grup, ditulis sebagai checkpoint pack-quantized (`floor.py`, `export.py`);
   - mengganti linear dengan `QuantLinear` (`checkpoint.py`, `quantizer.py`), mengukur loss pada baris kalibrasi;
   - block-AP: melatih satu blok per waktu agar output jalur terkuantisasi cocok dengan blok full-precision (`blockap.py`);
   - end-to-end: distilasi dari teacher dan pergeseran kode (`e2e.py`, `codemoves.py`);
   - setiap hasil dipublikasikan hanya bila lebih baik dari yang sudah terpublikasi (`publish_if_better`).
4. Track `freeform` (`src/freeform/`):
   - floor: artefak lossless (byte tinggi dan rendah BF16 dikompres zstd terpisah, segmen di-encode paralel dengan thread pool) yang diverifikasi bit-exact dengan decoder (`floor.py`, `codec/container.py`);
   - statistik: Hessian input dan Fisher (`stats.py`), alokasi step (`alloc.py`), kuantisasi berurutan bentuk GPTQ (`sic.py`);
   - pencarian atas skala step `c` untuk tiap alokasi (`search.py`), kandidat diukur dan dipublikasikan bila lebih baik (`measure.py`);
   - lanjutan: ronde block-AP (`blockap.py`, `rounds.py`) dan distilasi skala (`kd.py`, `kdrounds.py`); untuk task ber-template ada template fit (`tplfit.py`);
   - artefak ditulis sebagai container `QTF1` v2 dengan coding rANS dan zstd (`src/freeform/codec/`).
5. `decoder/decode.py` adalah decoder mandiri (hanya stdlib, numpy, zstandard) yang membaca container freeform dan menulis kembali tensor ke `OUTPUT_DIR`.

## Kebutuhan dan Instalasi

- Python 3.11 (`.python-version`; `pyproject.toml`: `requires-python = ">=3.11"`).
- Manajer paket: [uv](https://docs.astral.sh/uv/). `pyproject.toml` memakai `package = false` (bukan paket yang di-install), dependensi runtime: `numpy`, `zstandard`, `transformers`, `jinja2`, `pydantic`; grup `dev`: `pytest`, `torch`. `uv.lock` mengunci versi.

```bash
git clone https://github.com/Ngisarat-App/sn56quantize.git
cd sn56quantize
uv sync --frozen
```

- `requirements/trainer.in` berisi dependensi tingkat atas untuk image trainer, `requirements/trainer.lock` adalah lock ber-hash yang di-install di image (`pip install --require-hashes --no-deps`). torch datang dari base image `pytorch/pytorch` (tag `2.8.0-cuda12.8-cudnn9-runtime`, dipin dengan digest) di `ops/docker/standalone-text-trainer.dockerfile`.

## Cara Menjalankan

Entrypoint: `python -m src.main` dari root repo. Dalam produksi dijalankan oleh trainer validator di dalam container.

Argumen CLI (`src/core/contract.py`):

| Argumen | Keterangan |
| --- | --- |
| `--task-id` | wajib, id task |
| `--model` | wajib, nama model (`/` diganti `--` untuk mencari `<cache-root>/models/<model>`) |
| `--dataset-type` | wajib, JSON objek tipe dataset |
| `--task-type` | wajib, `QuantFixedTask` atau `QuantFreeformTask` |
| `--expected-repo-name` | wajib, nama folder output |
| `--hours-to-complete` | wajib, batas waktu (jam, float) |
| `--quant-spec` | JSON spesifikasi kuantisasi; wajib untuk track `fixed` (atau lewat env `QUANT_SPEC`) |
| `--dataset`, `--file-format` | diterima parser tetapi tidak dipakai |
| `--cache-root` | default `/cache` (`src/main.py`, `src/worker.py`) |
| `--checkpoints-root` | default `/app/checkpoints` |

Variabel lingkungan (`src/core/contract.py`):

| Env | Keterangan |
| --- | --- |
| `QUANT_TARGET` | wajib, JSON target (`reference_model`, `reference_loss`, `reference_sku`, opsional `knee`, `cap`, `penalty_curvature`, `knee_loss`, `cap_loss`); track `freeform` butuh `cap` |
| `QUANT_CALIBRATION_PATH` | wajib, path file kalibrasi |
| `QUANT_SPEC` | alternatif `--quant-spec` untuk track `fixed` |
| `BASELINE_STATS_PATH` | opsional, path JSON statistik baseline |
| `QT_ABLATE` | opsional, daftar nama mekanisme yang dimatikan, dipisah koma; hanya untuk pengukuran lab, validator tidak pernah mengisinya. Nama yang dikenal (`src/core/ablate.py`): `lr_finder`, `average`, `cycles`, `blockap`, `foreign_cap`, `format_check`, `aim_recovery`, `teacher_once`, `adamw_fused`, `liger`. Kosong atau tidak diisi: tidak ada yang dimatikan; nama tak dikenal diabaikan dan dicatat di log worker |
| `PYTORCH_CUDA_ALLOC_CONF` | opsional; bila tidak ada, supervisor mengisinya `expandable_segments:True` untuk worker (`src/main.py`) |

Tata letak path yang diturunkan dari argumen: model di `<cache-root>/models/<model>`, data train di `<cache-root>/datasets/<task-id>_train_data.json`, output di `<checkpoints-root>/<task-id>/<expected-repo-name>`, scratch di `<checkpoints-root>/_scratch/<task-id>`.

Argumen internal supervisor ke worker: `--fallback` (hanya sebagai argumen pertama `src.main`), `--started-at` dan `--attempt` (`src/worker.py`).

### Docker

Build dari root repo (context `.`):

```bash
docker build -f ops/docker/standalone-text-trainer.dockerfile -t sn56quantize-trainer .
```

Image memakai `ENTRYPOINT ["python", "-m", "src.main"]` dengan `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` dan `PYTHONUNBUFFERED=1` (`WORKDIR /app`), jadi argumen task dilewatkan setelah nama image. Pola yang dipakai CI (`ops/ci/run_task.py`): tanpa network, cache read-only, checkpoints writable.

```bash
docker run --rm --network none --cpus 2 --memory 6g \
  -v <dir>/cache:/cache:ro -v <dir>/ckpt:/app/checkpoints \
  -e QUANT_TARGET=... -e QUANT_CALIBRATION_PATH=... \
  sn56quantize-trainer --task-id ... --model ... --dataset-type ... \
  --task-type ... --expected-repo-name ... --hours-to-complete ...
```

### Decoder

```bash
python decoder/decode.py ARTIFACT_DIR OUTPUT_DIR [--workers N] [--segments I/N]
```

Output berupa `model-00000.safetensors`, `model-00001.safetensors`, dan seterusnya (satu file per segmen container, tensor bf16). `--workers` default mengikuti CPU yang tersedia (affinity, kuota cgroup, `OMP_NUM_THREADS`, maksimum 16); `--segments I/N` hanya men-decode bagian ke-I dari N.

## Testing

Konfigurasi pytest ada di `pyproject.toml` (`testpaths = ["tests"]`, `pythonpath = ["."]`). Test memakai torch dan transformers (grup `dev`).

```bash
uv sync --frozen
uv run pytest -q
```

## Struktur Folder

```
sn56quantize/
├── .github/                                    # konfigurasi CI GitHub
│   └── workflows/                              # workflow GitHub Actions
│       └── ci.yml                              # job CI: tests, image, lint, contract, ct-reader
├── decoder/                                    # decoder mandiri untuk artefak freeform
│   └── decode.py                               # decode container QTF1 v2 (rANS + zstd) kembali ke safetensors
├── ops/                                        # skrip operasional dan CI
│   ├── ci/                                     # helper CI (task kecil, verifikasi, lint)
│   │   ├── ct_probe.py                         # cetak fitur reader pack-quantized di compressed-tensors
│   │   ├── ct_reader_check.py                  # cek checkpoint fixed dibaca benar oleh compressed-tensors
│   │   ├── judge_decoded.py                    # nilai hasil decode dengan check_decoded_output validator
│   │   ├── lint.py                             # lint registrasi repo (lint_repo validator)
│   │   ├── make_tasks.py                       # buat dua task kecil (freeform dan fixed) untuk CI
│   │   ├── run_task.py                         # jalankan satu task di image trainer (docker run)
│   │   └── verify_outputs.py                   # cek folder output dengan verify_output
│   └── docker/                                 # definisi image container
│       └── standalone-text-trainer.dockerfile  # image trainer (entrypoint python -m src.main)
├── requirements/                               # dependensi image trainer
│   ├── trainer.in                              # daftar dependensi tingkat atas image trainer
│   └── trainer.lock                            # lock ber-hash untuk pip install di image
├── src/                                        # kode utama submission
│   ├── core/                                   # modul bersama untuk kedua track
│   │   ├── assets/                             # aset statis
│   │   │   └── chatml.jinja                    # template chat ChatML
│   │   ├── __init__.py                         # penanda package
│   │   ├── ablate.py                           # saklar ablasi QT_ABLATE (hanya untuk pengukuran lab)
│   │   ├── activations.py                      # anggaran memori aktivasi untuk training per blok
│   │   ├── blocks.py                           # rekam dan putar ulang pemanggilan blok dari forward model
│   │   ├── blocktrain.py                       # helper training per blok yang dipakai kedua track
│   │   ├── chat_labels.py                      # aturan token chat mana yang dinilai evaluator
│   │   ├── chunked.py                          # logit hanya di posisi berloss, per potongan, dengan gradien per potongan
│   │   ├── clock.py                            # jam deadline
│   │   ├── constants.py                        # konstanta bersumber (tiap nilai menyebut asalnya)
│   │   ├── contract.py                         # parser argumen CLI dan env task (TaskSpec)
│   │   ├── cpu.py                              # hitung jumlah CPU yang bisa dipakai
│   │   ├── data.py                             # baris train dan kalibrasi jadi contoh ter-tokenisasi
│   │   ├── devices.py                          # pindah tensor dan modul antar device (antar CUDA lewat memori host)
│   │   ├── governor.py                         # governor memori tahap end-to-end
│   │   ├── loss.py                             # loss evaluator, rasio loss, harga risiko, skor
│   │   ├── model.py                            # muat model dan cari blok serta linear
│   │   ├── modelspec.py                        # introspeksi model dari config.json dan header safetensors
│   │   ├── prepare.py                          # tahap persiapan: muat model/data, skor kalibrasi, probe
│   │   ├── probes.py                           # probe pengklasifikasi task (regime, vocab, template)
│   │   ├── publish.py                          # publikasi atomik output dan verify_output
│   │   ├── release_default.py                  # helper baca env dengan nilai default
│   │   ├── resources.py                        # batas memori container (cgroup) dan memori GPU
│   │   ├── state.py                            # file state JSON di scratch (worker dan publisher)
│   │   ├── stio.py                             # reader/writer safetensors tanpa torch
│   │   ├── teacher.py                          # cache top-k log-prob teacher dan loss distilasi
│   │   └── tokenizer.py                        # aturan tokenizer evaluator (dari file lokal)
│   ├── fixed/                                  # track fixed (spesifikasi kuantisasi ditentukan)
│   │   ├── __init__.py                         # penanda package
│   │   ├── blockap.py                          # block-AP: latih satu blok per waktu lalu bekukan kode
│   │   ├── checkpoint.py                       # ganti linear dengan QuantLinear, ekspor, baca balik
│   │   ├── codemoves.py                        # pergeseran kode (akumulator tanda gradien) tahap e2e
│   │   ├── e2e.py                              # tahap end-to-end: batch, distilasi, loss label
│   │   ├── export.py                           # checkpoint fixed: packing bit, tulis, self check
│   │   ├── floor.py                            # floor fixed: kuantiser min-max numpy
│   │   ├── governor.py                         # alias ke src.core.governor
│   │   ├── quantizer.py                        # modul QuantLinear (mode latent dan frozen)
│   │   ├── route.py                            # alur track fixed: floor, block-AP, e2e, publish
│   │   └── trainable.py                        # parameter terlatih float32 master
│   ├── freeform/                               # track freeform (alokasi bit bebas, artefak codec sendiri)
│   │   ├── codec/                              # codec dan container artefak freeform
│   │   │   ├── __init__.py                     # penanda package
│   │   │   ├── container.py                    # penulis container v2 dan cek bit-exact ke decoder
│   │   │   ├── lossless.py                     # coding lossless bf16 (byte plane + zstd)
│   │   │   ├── rans.py                         # encoder rANS interleaved
│   │   │   ├── sideinfo.py                     # side info: kelas baris/kolom, skala, patch
│   │   │   └── tables.py                       # model konteks dan tabel frekuensi codec
│   │   ├── __init__.py                         # penanda package
│   │   ├── alloc.py                            # alokasi step dari Fisher dan Hessian input
│   │   ├── batches.py                          # batch baris per jumlah token
│   │   ├── blockap.py                          # ronde block-AP (GPTQ lalu latih laten pada grid tetap)
│   │   ├── embed.py                            # kebijakan baris untuk matriks embedding
│   │   ├── floor.py                            # floor freeform: artefak lossless terverifikasi
│   │   ├── gridlinear.py                       # linear dengan bobot laten pada grid baris x kolom
│   │   ├── kd.py                               # distilasi skala dengan level integer beku
│   │   ├── kdrounds.py                         # ronde distilasi skala setelah tahap GPTQ
│   │   ├── measure.py                          # estimasi byte, ukur kandidat, publikasi terverifikasi
│   │   ├── rounds.py                           # penjadwalan ronde block-AP
│   │   ├── route.py                            # alur track freeform: floor, statistik, GPTQ, search, KD
│   │   ├── search.py                           # aturan pencarian atas skala step c
│   │   ├── sic.py                              # kuantisasi berurutan per kolom (bentuk GPTQ)
│   │   ├── stats.py                            # Hessian input dan informasi Fisher
│   │   └── tplfit.py                           # template fit: update low-rank pada matriks output
│   ├── __init__.py                             # penanda package
│   ├── main.py                                 # entrypoint: supervisor, relaunch worker, fallback, exit code
│   └── worker.py                               # proses worker: floor, prepare, lalu stage per track
├── tests/                                      # test suite pytest
│   ├── __init__.py                             # penanda package
│   ├── fake_worker.py                          # worker palsu untuk test supervisor
│   ├── synth.py                                # direktori model sintetis (numpy saja)
│   ├── synth_hf.py                             # tokenizer dan model kecil (butuh torch, transformers)
│   ├── test_ablate.py
│   ├── test_block_amp.py
│   ├── test_blockap.py
│   ├── test_blockap_oom_retry.py
│   ├── test_blockap_stage.py
│   ├── test_blocks.py
│   ├── test_checkpoint.py
│   ├── test_clock.py
│   ├── test_codemoves.py
│   ├── test_constants.py
│   ├── test_container_v2.py
│   ├── test_contract.py
│   ├── test_cpu_quota.py
│   ├── test_data.py
│   ├── test_decoder_sandbox.py
│   ├── test_device_lint.py
│   ├── test_device_moves.py
│   ├── test_dockerfile.py
│   ├── test_e2e_cache_release.py
│   ├── test_e2e_eval_oom.py
│   ├── test_e2e_grad_norm.py
│   ├── test_e2e_label_giveup.py
│   ├── test_e2e_loop.py
│   ├── test_e2e_memory_lines.py
│   ├── test_e2e_one_snapshot.py
│   ├── test_e2e_oom_size.py
│   ├── test_e2e_parts.py
│   ├── test_end_to_end.py
│   ├── test_ff_alloc.py
│   ├── test_ff_blockap.py
│   ├── test_ff_collect.py
│   ├── test_ff_embed.py
│   ├── test_ff_embed_honest.py
│   ├── test_ff_embed_unseen_cap.py
│   ├── test_ff_fastpass.py
│   ├── test_ff_foreign_cap.py
│   ├── test_ff_gridlinear.py
│   ├── test_ff_kd.py
│   ├── test_ff_kd_memory.py
│   ├── test_ff_kd_prior.py
│   ├── test_ff_kd_round_lr.py
│   ├── test_ff_kd_use_cache.py
│   ├── test_ff_kdrounds.py
│   ├── test_ff_kdrounds_reserve.py
│   ├── test_ff_measure.py
│   ├── test_ff_memory.py
│   ├── test_ff_prequant.py
│   ├── test_ff_publish_timing.py
│   ├── test_ff_round_overhead.py
│   ├── test_ff_rounds.py
│   ├── test_ff_rounds_reserve_measure.py
│   ├── test_ff_rounds_stage.py
│   ├── test_ff_route.py
│   ├── test_ff_search.py
│   ├── test_ff_search_stop.py
│   ├── test_ff_sic.py
│   ├── test_ff_stats.py
│   ├── test_ff_tplfit.py
│   ├── test_fixed_export.py
│   ├── test_fixed_publish_time.py
│   ├── test_fixed_route.py
│   ├── test_fixed_stage_memory.py
│   ├── test_floor_pool_probe.py
│   ├── test_floor_time.py
│   ├── test_format_check.py
│   ├── test_freeform_floor.py
│   ├── test_governor.py
│   ├── test_governor_shrink.py
│   ├── test_held_mse_chunks.py
│   ├── test_logits_at_labels.py
│   ├── test_loss.py
│   ├── test_loss_chunks.py
│   ├── test_model.py
│   ├── test_modelspec.py
│   ├── test_no_direct_gpu_copy.py
│   ├── test_prepare.py
│   ├── test_prepare_vocabulary_all_rows.py
│   ├── test_price_memorised.py
│   ├── test_probes.py
│   ├── test_publish.py
│   ├── test_quantizer.py
│   ├── test_quantizer_frozen.py
│   ├── test_rans.py
│   ├── test_resources.py
│   ├── test_resources_cgroup.py
│   ├── test_resources_gpu.py
│   ├── test_round_time.py
│   ├── test_stio.py
│   ├── test_supervisor.py
│   ├── test_supervisor_allocator.py
│   ├── test_supervisor_group.py
│   ├── test_tables.py
│   ├── test_teacher.py
│   ├── test_tokenizer.py
│   ├── test_trainable.py
│   ├── test_verify.py
│   └── test_worker_resources_line.py
├── .dockerignore                               # berkas yang dikecualikan dari build context Docker
├── .gitignore                                  # berkas yang diabaikan git
├── .python-version                             # versi Python untuk uv (3.11)
├── LICENSE.md                                  # teks lisensi Apache 2.0
├── NOTICE                                      # atribusi Gradients.io / Grads LLC
├── pyproject.toml                              # metadata project, dependensi, konfigurasi pytest
├── README.md                                   # dokumen ini
└── uv.lock                                     # lock dependensi uv
```

## Lisensi

Apache License 2.0, lihat `LICENSE.md`. `NOTICE` mewajibkan atribusi ke Gradients.io (Grads LLC) pada dokumentasi atau materi yang menyertai penggunaan, distribusi, atau modifikasi software ini.
