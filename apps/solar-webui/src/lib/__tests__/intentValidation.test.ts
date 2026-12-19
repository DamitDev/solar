import { describe, expect, it } from 'vitest';
import {
  FORBIDDEN_BACKEND_FIELDS,
  normalizeGpuType,
  unchangedBackendFields,
  validateIntentRequest,
  sanitizeIntentBackend,
} from '@/lib/intentValidation';

const validRequest = {
  alias: 'my-model',
  model_source: 'repo://my-model:v1',
  replicas: 1,
  priority: 'production',
  strategy: 'rolling',
  backend: { backend_type: 'huggingface_classification' },
};

function errorsFor(overrides: Record<string, unknown>) {
  return validateIntentRequest({ ...validRequest, ...overrides } as any);
}

function fieldNames(overrides: Record<string, unknown>) {
  return errorsFor(overrides).map((e) => e.field);
}

describe('validateIntentRequest', () => {
  it('accepts a fully valid request', () => {
    expect(errorsFor({})).toEqual([]);
  });

  it('requires an alias', () => {
    expect(fieldNames({ alias: '' })).toContain('alias');
    expect(fieldNames({ alias: '   ' })).toContain('alias');
    expect(fieldNames({ alias: undefined })).toContain('alias');
  });

  describe('model_source', () => {
    it('requires a source', () => {
      expect(fieldNames({ model_source: '' })).toContain('model_source');
      expect(fieldNames({ model_source: undefined })).toContain('model_source');
    });

    it('rejects http(s) sources explicitly', () => {
      expect(fieldNames({ model_source: 'https://example.com/model' })).toContain('model_source');
    });

    it('rejects non-URI sources', () => {
      expect(fieldNames({ model_source: 'repo:my-model' })).toContain('model_source');
      expect(fieldNames({ model_source: 'my-model' })).toContain('model_source');
    });

    it('accepts repo://, huggingface:// and local://', () => {
      for (const source of ['repo://m:v1', 'huggingface://org/model', 'local:///tmp/model']) {
        expect(fieldNames({ model_source: source })).not.toContain('model_source');
      }
    });
  });

  it('validates replicas as a non-negative integer', () => {
    expect(fieldNames({ replicas: -1 })).toContain('replicas');
    expect(fieldNames({ replicas: 1.5 })).toContain('replicas');
    expect(fieldNames({ replicas: 2 })).not.toContain('replicas');
    expect(fieldNames({ replicas: 0 })).not.toContain('replicas');
  });

  it('validates priority against the enum', () => {
    expect(fieldNames({ priority: 'banana' })).toContain('priority');
    expect(fieldNames({ priority: 'staging' })).not.toContain('priority');
  });

  it('validates strategy against the enum', () => {
    expect(fieldNames({ strategy: 'banana' })).toContain('strategy');
    expect(fieldNames({ strategy: 'immediate' })).not.toContain('strategy');
  });

  describe('backend', () => {
    it('requires a backend object', () => {
      expect(fieldNames({ backend: undefined })).toContain('backend');
      expect(fieldNames({ backend: 'llamacpp' })).toContain('backend');
    });

    it('rejects unsupported backend types', () => {
      expect(fieldNames({ backend: { backend_type: 'quantum' } })).toContain('backend');
    });

    it('accepts the HuggingFace decision backend with its decision fields', () => {
      expect(
        errorsFor({
          model_source: 'huggingface://org/decision-model',
          backend: {
            backend_type: 'huggingface_decision',
            device: 'cuda',
            dtype: 'float16',
            trust_remote_code: true,
            decision_config: 'decision.json',
            file_filters: ['*.safetensors'],
          },
        }),
      ).toEqual([]);
    });

    it('rejects model_file on the HuggingFace decision backend', () => {
      expect(
        fieldNames({
          model_source: 'huggingface://org/decision-model',
          backend: { backend_type: 'huggingface_decision', model_file: 'x.bin' },
        }),
      ).toEqual(['backend.model_file']);
    });

    it('accepts mmproj on a llama.cpp decision intent and rejects decision_config there', () => {
      expect(
        errorsFor({
          model_source: 'repo://org/decision:v1',
          backend: { backend_type: 'llamacpp', model_type: 'decision', mmproj: 'mmproj.gguf' },
        }),
      ).toEqual([]);
      expect(
        fieldNames({
          model_source: 'repo://org/decision:v1',
          backend: { backend_type: 'llamacpp', model_type: 'decision', decision_config: 'decision.json' },
        }),
      ).toContain('backend.decision_config');
    });

    it('rejects decision_config on other HuggingFace backends', () => {
      expect(
        fieldNames({
          model_source: 'huggingface://org/model',
          backend: { backend_type: 'huggingface_causal', decision_config: 'decision.json' },
        }),
      ).toContain('backend.decision_config');
    });

    it('rejects max_length on the HuggingFace decision backend', () => {
      expect(
        fieldNames({
          model_source: 'huggingface://org/decision-model',
          backend: { backend_type: 'huggingface_decision', max_length: 512 },
        }),
      ).toContain('backend.max_length');
    });

    it('grandfathers an unchanged decision field on edit', () => {
      expect(
        validateIntentRequest(
          {
            ...validRequest,
            model_source: 'huggingface://org/model',
            backend: { backend_type: 'huggingface_causal', decision_config: 'decision.json' },
          } as any,
          ['decision_config'],
        ),
      ).toEqual([]);
    });

    it('rejects server-derived fields inside backend', () => {
      const withForbidden = {
        backend: {
          backend_type: 'llamacpp',
          alias: 'x',
          model_source: 'repo://m:v1',
          host: 'h',
          port: 1,
          api_key: 'k',
          model_path: '/srv/models/x',
        },
      };
      const messages = errorsFor(withForbidden).map((e) => e.message);
      for (const forbidden of FORBIDDEN_BACKEND_FIELDS) {
        expect(messages.some((m) => m.includes(forbidden))).toBe(true);
      }
    });

    it('allows a model file pattern for the GGML backends', () => {
      for (const backend_type of ['llamacpp', 'whispercpp', 'nemospeech']) {
        expect(fieldNames({ backend: { backend_type, model_file: 'ggml-tiny.bin' } })).not.toContain(
          'backend.model_file',
        );
      }
      expect(fieldNames({ backend: { backend_type: 'huggingface_causal', model_file: '*Q4*.gguf' } })).toContain(
        'backend.model_file',
      );
      expect(fieldNames({ backend: { backend_type: 'huggingface_audio', model_file: 'x.bin' } })).toContain(
        'backend.model_file',
      );
    });

    it('requires a model file for a whisper.cpp or NeMo-Speech pull source', () => {
      // A pull source returns the snapshot directory; the control plane rejects a
      // whisper.cpp/NeMo-Speech intent without a file picked from it.
      for (const backend_type of ['whispercpp', 'nemospeech']) {
        const errors = errorsFor({ backend: { backend_type } });
        const err = errors.find((e) => e.field === 'backend.model_file');
        expect(err?.message).toBe('model_file is required when the source is a pull; the pull returns a directory');
        expect(fieldNames({ backend: { backend_type, model_file: 'ggml-tiny.bin' } })).not.toContain(
          'backend.model_file',
        );
      }
    });

    it('does not require a model file for a local source or llama.cpp', () => {
      // local:// points at a directory the host owns, and llama.cpp picks a file
      // itself; only the whisper.cpp/NeMo-Speech pull path needs a selection.
      expect(fieldNames({ backend: { backend_type: 'whispercpp' }, model_source: 'local:///tmp/model' })).not.toContain(
        'backend.model_file',
      );
      expect(fieldNames({ backend: { backend_type: 'llamacpp' } })).not.toContain('backend.model_file');
    });

    it('grandfathers an unchanged model file on update', () => {
      const payload: any = { ...validRequest, backend: { backend_type: 'whispercpp' } };
      expect(validateIntentRequest(payload, ['model_file'])).toEqual([]);
    });

    it('requires a diarizer model when NeMo-Speech diarization is on', () => {
      // The host's NemoSpeechConfig.check_diarizer rejects diarize without a
      // diarizer model, so the form says it instead of a 422 round trip.
      const errors = errorsFor({ backend: { backend_type: 'nemospeech', diarize: true } });
      const err = errors.find((e) => e.field === 'backend.diar_model');
      expect(err?.message).toBe('a diarizer model is required for diarization');
      expect(fieldNames({ backend: { backend_type: 'nemospeech', diarize: true, diar_model: '   ' } })).toContain(
        'backend.diar_model',
      );

      expect(
        fieldNames({ backend: { backend_type: 'nemospeech', diarize: true, diar_model: 'sortformer.gguf' } }),
      ).not.toContain('backend.diar_model');
      // Diarization off needs no diarizer; the default NeMo-Speech config has none.
      expect(fieldNames({ backend: { backend_type: 'nemospeech', diarize: false } })).not.toContain(
        'backend.diar_model',
      );
    });

    it('grandfathers an unchanged diarizer on update', () => {
      // A stored intent predates the host rule: diarize is on with no diarizer
      // key at all, so only the flag can carry the exemption.
      const current = { backend_type: 'nemospeech', diarize: true };
      const payload: any = { ...validRequest, model_source: 'local:///tmp/model', backend: { ...current } };
      const unchanged = unchangedBackendFields(payload.backend, current);
      expect(unchanged).toContain('diarize');
      expect(validateIntentRequest(payload, unchanged)).toEqual([]);
    });

    it('allows download filters only for huggingface:// sources', () => {
      const backend = { backend_type: 'llamacpp', file_filters: ['*UD-Q4_K_XL*'] };
      expect(fieldNames({ backend, model_source: 'huggingface://unsloth/Model-GGUF' })).not.toContain(
        'backend.file_filters',
      );
      expect(fieldNames({ backend, model_source: 'repo://my-model:v1' })).toContain('backend.file_filters');
      expect(
        fieldNames({ backend: { backend_type: 'llamacpp', file_filters: [] }, model_source: 'repo://my-model:v1' }),
      ).not.toContain('backend.file_filters');
    });

    it('requires a draft model for dspark speculative decoding', () => {
      expect(fieldNames({ backend: { backend_type: 'llamacpp', spec_type: 'draft-dspark' } })).toContain(
        'backend.spec_draft_model',
      );
      expect(
        fieldNames({
          backend: { backend_type: 'llamacpp', spec_type: 'draft-dspark', spec_draft_model: '*DSpark*.gguf' },
        }),
      ).not.toContain('backend.spec_draft_model');
    });

    it('does not ask draft-mtp for a draft model', () => {
      expect(
        fieldNames({ backend: { backend_type: 'llamacpp', spec_type: 'draft-mtp', spec_draft_n_max: 2 } }),
      ).not.toContain('backend.spec_draft_model');
    });

    it('allows speculative decoding only for llama.cpp', () => {
      expect(fieldNames({ backend: { backend_type: 'huggingface_causal', spec_type: 'draft-mtp' } })).toContain(
        'backend.spec_type',
      );
    });

    it('rejects download filters that are not patterns', () => {
      const source = 'huggingface://unsloth/Model-GGUF';
      expect(
        fieldNames({ backend: { backend_type: 'llamacpp', file_filters: '*Q4*' }, model_source: source }),
      ).toContain('backend.file_filters');
      expect(
        fieldNames({ backend: { backend_type: 'llamacpp', file_filters: ['  '] }, model_source: source }),
      ).toContain('backend.file_filters');
    });

    // Mirrors _validate_device in app/validation.py — every case here is a
    // hard 422 server-side, so the round trip buys the user nothing.
    describe('device', () => {
      const hf = (device: unknown) => ({ backend_type: 'huggingface_causal', device });

      it('rejects a value outside the device vocabulary', () => {
        const errors = errorsFor({ backend: hf('rocm') });
        const err = errors.find((e) => e.field === 'backend.device');
        expect(err).toBeDefined();
        expect(err!.message).toContain('auto, cpu, cuda, mps');
      });

      it('accepts every device the server accepts', () => {
        for (const device of ['auto', 'cuda', 'mps', 'cpu']) {
          expect(fieldNames({ backend: hf(device) })).not.toContain('backend.device');
        }
      });

      it('rejects a device that contradicts the requested accelerator', () => {
        const errors = errorsFor({ backend: hf('cuda'), placement: { gpu_type: 'apple_mps' } });
        const err = errors.find((e) => e.field === 'backend.device');
        expect(err).toBeDefined();
        expect(err!.message).toContain('nvidia_cuda');
      });

      it('sees through an alias spelling, as the canonicalizing server does', () => {
        // gpu_type 'mps' is stored as apple_mps, so comparing the raw token
        // would let the reported mps-plus-NVIDIA case through to the server.
        expect(fieldNames({ backend: hf('cuda'), placement: { gpu_type: 'mps' } })).toContain('backend.device');
        expect(fieldNames({ backend: hf('mps'), placement: { gpu_type: 'NVIDIA' } })).toContain('backend.device');
      });

      it('lets auto and cpu run on any accelerator', () => {
        expect(fieldNames({ backend: hf('auto'), placement: { gpu_type: 'apple_mps' } })).not.toContain(
          'backend.device',
        );
        expect(fieldNames({ backend: hf('cpu'), placement: { gpu_type: 'nvidia_cuda' } })).not.toContain(
          'backend.device',
        );
      });

      it('reports one message per bad device, not one per broken rule', () => {
        const errors = errorsFor({ backend: hf('rocm'), placement: { gpu_type: 'apple_mps' } });
        expect(errors.filter((e) => e.field === 'backend.device')).toHaveLength(1);
      });

      it('is a llama.cpp non-field, and says what to use instead', () => {
        const errors = errorsFor({ backend: { backend_type: 'llamacpp', device: 'cuda' } });
        const err = errors.find((e) => e.field === 'backend.device');
        expect(err).toBeDefined();
        expect(err!.message).toContain('n_gpu_layers');
      });

      it('leaves a stored llama.cpp device alone, as the server does', () => {
        // Editing replays the full spec: rejecting a value the user never
        // touched would make the intent permanently unsaveable here while the
        // server accepted it.
        const request = { ...validRequest, backend: { backend_type: 'llamacpp', device: 'cuda' } };
        expect(validateIntentRequest(request as any, ['device'])).toEqual([]);
      });

      it('ignores an absent device on any backend', () => {
        expect(fieldNames({ backend: { backend_type: 'llamacpp' } })).not.toContain('backend.device');
        expect(fieldNames({ backend: hf(null) })).not.toContain('backend.device');
      });

      it('mirrors the audio runtimes per-backend device vocabularies', () => {
        for (const device of ['auto', 'cpu']) {
          expect(fieldNames({ backend: { backend_type: 'whispercpp', device } })).not.toContain('backend.device');
        }
        for (const device of ['cuda', 'mps']) {
          expect(fieldNames({ backend: { backend_type: 'whispercpp', device } })).toContain('backend.device');
        }
        for (const device of ['auto', 'cpu']) {
          expect(fieldNames({ backend: { backend_type: 'nemospeech', device } })).not.toContain('backend.device');
        }
        expect(fieldNames({ backend: { backend_type: 'nemospeech', device: 'cuda' } })).toContain('backend.device');
        expect(fieldNames({ backend: { backend_type: 'nemospeech', device: 'mps' } })).toContain('backend.device');
      });

      it('applies the cuda placement contradiction to NeMo-Speech', () => {
        // cuda is in the NeMo vocabulary but still needs an NVIDIA host, so the
        // form must reject it before the host fails at startup.
        const errors = errorsFor({
          backend: { backend_type: 'nemospeech', device: 'cuda' },
          placement: { gpu_type: 'apple_mps' },
        });
        const err = errors.find((e) => e.field === 'backend.device');
        expect(err).toBeDefined();
        expect(err!.message).toContain("requires gpu_type 'nvidia_cuda'");
        expect(
          fieldNames({
            backend: { backend_type: 'nemospeech', device: 'cuda' },
            placement: { gpu_type: 'cuda' },
          }),
        ).not.toContain('backend.device');
      });

      it('rejects a NeMo-Speech cuda device with no gpu_type', () => {
        // The scheduler filters on gpu_type, so an unset value can land the
        // instance on a CPU-only host and --device cuda fails at startup.
        const errors = errorsFor({
          backend: { backend_type: 'nemospeech', device: 'cuda' },
        });
        const err = errors.find((e) => e.field === 'backend.device');
        expect(err).toBeDefined();
        expect(err!.message).toContain("requires gpu_type 'nvidia_cuda'");
        expect(err!.message).toContain('no gpu_type');
      });
    });

    // Mirrors _validate_sglang in app/validation.py — SGLang only runs on
    // CUDA and owns a set of flags no other backend accepts.
    describe('sglang', () => {
      const sglang = (extra: Record<string, unknown> = {}) => ({ backend_type: 'sglang', ...extra });

      it('accepts an sglang backend with its own flags', () => {
        expect(errorsFor({ backend: sglang({ tp_size: 8, mem_fraction_static: 0.85 }) })).toEqual([]);
      });

      it('rejects an sglang flag on another backend', () => {
        const fields = fieldNames({ backend: { backend_type: 'llamacpp', tp_size: 8, hicache_ratio: 30 } });
        expect(fields).toContain('backend.tp_size');
        expect(fields).toContain('backend.hicache_ratio');
      });

      it('requires an NVIDIA accelerator, and accepts the aliases for it', () => {
        expect(fieldNames({ backend: sglang(), placement: { gpu_type: 'apple_mps' } })).toContain('placement.gpu_type');
        expect(fieldNames({ backend: sglang(), placement: { gpu_type: 'cuda' } })).not.toContain('placement.gpu_type');
        // Unset is fine: the server pins it to nvidia_cuda.
        expect(fieldNames({ backend: sglang() })).not.toContain('placement.gpu_type');
      });

      it('rejects extra args that are not a list of non-empty strings', () => {
        expect(fieldNames({ backend: sglang({ extra_args: '--enable-metrics' }) })).toContain('backend.extra_args');
        expect(fieldNames({ backend: sglang({ extra_args: ['  '] }) })).toContain('backend.extra_args');
      });

      it('rejects an extra arg that would override a host-managed flag', () => {
        for (const arg of ['--port', '--api-key=leaked', '--served-model-name', '--model-path']) {
          const errors = errorsFor({ backend: sglang({ extra_args: [arg, 'x'] }) });
          const err = errors.find((e) => e.field === 'backend.extra_args');
          expect(err, arg).toBeDefined();
          expect(err!.message).toContain('solar-host');
        }
      });

      it('accepts an extra arg SGLang has no typed field for', () => {
        expect(fieldNames({ backend: sglang({ extra_args: ['--dist-init-addr', '10.0.0.1:5000'] }) })).not.toContain(
          'backend.extra_args',
        );
      });

      it('rejects an extra env that is not a flat string map', () => {
        expect(fieldNames({ backend: sglang({ extra_env: ['A=1'] }) })).toContain('backend.extra_env');
        expect(fieldNames({ backend: sglang({ extra_env: { A: 1 } }) })).toContain('backend.extra_env');
        expect(fieldNames({ backend: sglang({ extra_env: { '': 'x' } }) })).toContain('backend.extra_env');
        expect(fieldNames({ backend: sglang({ extra_env: { A: '1' } }) })).not.toContain('backend.extra_env');
      });
    });

    // Mirrors _validate_vllm in app/validation.py — vLLM is CUDA-only too and
    // owns its own set of flags.
    describe('vllm', () => {
      const vllm = (extra: Record<string, unknown> = {}) => ({ backend_type: 'vllm', ...extra });

      it('accepts a vllm backend with its own flags', () => {
        expect(errorsFor({ backend: vllm({ tensor_parallel_size: 4, kv_cache_dtype: 'fp8' }) })).toEqual([]);
      });

      it('rejects a vllm flag on another backend', () => {
        const fields = fieldNames({
          backend: { backend_type: 'llamacpp', tensor_parallel_size: 4, speculative_config: '{}' },
        });
        expect(fields).toContain('backend.tensor_parallel_size');
        expect(fields).toContain('backend.speculative_config');
      });

      it('requires an NVIDIA accelerator', () => {
        expect(fieldNames({ backend: vllm(), placement: { gpu_type: 'apple_mps' } })).toContain('placement.gpu_type');
        expect(fieldNames({ backend: vllm(), placement: { gpu_type: 'cuda' } })).not.toContain('placement.gpu_type');
        // Unset is fine: the server pins it to nvidia_cuda.
        expect(fieldNames({ backend: vllm() })).not.toContain('placement.gpu_type');
      });

      it('rejects an extra arg that would override a host-managed flag', () => {
        for (const arg of [
          '--port',
          '--api-key=leaked',
          '--served-model-name',
          '--model',
          '--enable-prompt-tokens-details',
          '--no-enable-prompt-tokens-details',
          '--disable-log-stats',
        ]) {
          const errors = errorsFor({ backend: vllm({ extra_args: [arg, 'x'] }) });
          const err = errors.find((e) => e.field === 'backend.extra_args');
          expect(err, arg).toBeDefined();
          expect(err!.message).toContain('solar-host');
        }
      });

      it('accepts an extra arg vLLM has no typed field for', () => {
        expect(fieldNames({ backend: vllm({ extra_args: ['--max-num-partial-prefills', '4'] }) })).not.toContain(
          'backend.extra_args',
        );
      });

      it('accepts the fields both CUDA engines own', () => {
        // quantization / kv_cache_dtype / extra_env belong to sglang and vllm
        // alike; neither engine may flag them on the sibling.
        expect(
          fieldNames({
            backend: vllm({ quantization: 'fp8', kv_cache_dtype: 'fp8', extra_env: { A: '1' } }),
          }),
        ).toEqual([]);
        expect(
          fieldNames({
            backend: {
              backend_type: 'sglang',
              quantization: 'fp8',
              kv_cache_dtype: 'fp8_e4m3',
              extra_env: { A: '1' },
            },
          }),
        ).toEqual([]);
      });

      it('treats an invalid parallelism dimension as no signal', () => {
        // No derivable count from 0 → the explicit value stands alone.
        expect(
          errorsFor({
            backend: { backend_type: 'vllm', tensor_parallel_size: 0 },
            resources: { vram_gb: 10, gpu_count: 2 },
          }),
        ).toEqual([]);
      });

      it('rejects an extra env that is not a flat string map', () => {
        expect(fieldNames({ backend: vllm({ extra_env: ['A=1'] }) })).toContain('backend.extra_env');
        expect(fieldNames({ backend: vllm({ extra_env: { A: '1' } }) })).not.toContain('backend.extra_env');
      });
    });

    // Mirrors _validate_backend_field_ownership plus the host's tensor_split
    // validator — llama.cpp reads an unparseable proportion as 0.0 and loads
    // the whole model onto one GPU instead of failing.
    describe('multi-GPU split fields', () => {
      const llamacpp = (extra: Record<string, unknown>) => ({ backend_type: 'llamacpp', ...extra });

      it('accepts the split fields on llama.cpp', () => {
        expect(
          errorsFor({
            backend: llamacpp({ devices: 'CUDA0,CUDA1', split_mode: 'row', tensor_split: '3,1', main_gpu: 0 }),
          }),
        ).toEqual([]);
      });

      it('rejects them on a huggingface backend', () => {
        const fields = fieldNames({
          backend: { backend_type: 'huggingface_causal', devices: 'CUDA0', tensor_split: '3,1' },
        });
        expect(fields).toContain('backend.devices');
        expect(fields).toContain('backend.tensor_split');
      });

      it('rejects a tensor split that is not a list of numbers', () => {
        const errors = errorsFor({ backend: llamacpp({ tensor_split: '3,half' }) });
        const err = errors.find((e) => e.field === 'backend.tensor_split');
        expect(err).toBeDefined();
        expect(err!.message).toContain('half');
      });

      it('rejects a negative proportion', () => {
        const errors = errorsFor({ backend: llamacpp({ tensor_split: '3,-1' }) });
        expect(errors.find((e) => e.field === 'backend.tensor_split')!.message).toContain('negative');
      });

      it('rejects inf and nan, which parse as numbers but are not proportions', () => {
        for (const value of ['3,Infinity', '3,nan']) {
          expect(fieldNames({ backend: llamacpp({ tensor_split: value }) })).toContain('backend.tensor_split');
        }
      });

      it('tolerates the spacing the server canonicalizes away', () => {
        expect(fieldNames({ backend: llamacpp({ tensor_split: '3, 1' }) })).not.toContain('backend.tensor_split');
      });
    });
  });

  it('rejects empty placement roles', () => {
    expect(fieldNames({ placement: { roles: [] } })).toContain('placement.roles');
    expect(fieldNames({ placement: { roles: ['inference'] } })).not.toContain('placement.roles');
  });

  describe('placement.gpu_type', () => {
    it('rejects a token the server would reject too', () => {
      const errors = errorsFor({ placement: { gpu_type: 'quantum' } });
      const gpuError = errors.find((e) => e.field === 'placement.gpu_type');
      expect(gpuError).toBeDefined();
      // Naming the accepted values beats a bare rejection.
      expect(gpuError!.message).toContain('nvidia_cuda');
    });

    it('accepts every canonical token and alias the server accepts', () => {
      for (const token of ['nvidia_cuda', 'apple_mps', 'cpu', 'nvidia', 'cuda', 'mps', 'metal', 'apple', 'none']) {
        expect(fieldNames({ placement: { gpu_type: token } })).not.toContain('placement.gpu_type');
      }
    });

    it('ignores case and the -/_ spelling, as the server does', () => {
      for (const token of ['NVIDIA', 'NVIDIA-CUDA', 'nvidia-cuda', ' Apple-MPS ', 'Metal']) {
        expect(fieldNames({ placement: { gpu_type: token } })).not.toContain('placement.gpu_type');
      }
    });

    it('treats an empty gpu_type as "any" rather than invalid', () => {
      expect(fieldNames({ placement: { gpu_type: '' } })).not.toContain('placement.gpu_type');
      expect(fieldNames({ placement: { gpu_type: null } })).not.toContain('placement.gpu_type');
    });
  });

  describe('placement.host_allow', () => {
    it('rejects a host that is both allowed and denied', () => {
      const errors = errorsFor({ placement: { host_allow: ['h1', 'h2'], host_deny: ['h2'] } });
      const err = errors.find((e) => e.field === 'placement.host_allow');
      expect(err).toBeDefined();
      expect(err!.message).toContain('h2');
    });

    it('accepts disjoint allow and deny lists', () => {
      expect(fieldNames({ placement: { host_allow: ['h1'], host_deny: ['h2'] } })).not.toContain(
        'placement.host_allow',
      );
    });
  });
});

describe('normalizeGpuType', () => {
  it('mirrors the control-side normalization', () => {
    // Same canonical tokens and aliases as app/validation.py; the previous
    // table invented amd_rocm/auto and missed metal/apple/none.
    expect(normalizeGpuType('nvidia_cuda')).toBe('nvidia_cuda');
    expect(normalizeGpuType('nvidia-cuda')).toBe('nvidia_cuda');
    expect(normalizeGpuType('NVIDIA')).toBe('nvidia_cuda');
    expect(normalizeGpuType('cuda')).toBe('nvidia_cuda');
    expect(normalizeGpuType('apple_mps')).toBe('apple_mps');
    expect(normalizeGpuType('apple-mps')).toBe('apple_mps');
    expect(normalizeGpuType('Metal')).toBe('apple_mps');
    expect(normalizeGpuType('mps')).toBe('apple_mps');
    expect(normalizeGpuType('none')).toBe('cpu');
    expect(normalizeGpuType('cpu')).toBe('cpu');
  });

  it('returns null for unknown, empty and non-values', () => {
    expect(normalizeGpuType('rocm')).toBeNull();
    expect(normalizeGpuType('auto')).toBeNull();
    expect(normalizeGpuType('')).toBeNull();
    expect(normalizeGpuType('   ')).toBeNull();
    expect(normalizeGpuType(null)).toBeNull();
    expect(normalizeGpuType(undefined)).toBeNull();
  });
});

describe('unchangedBackendFields', () => {
  it('reports the keys an edit carries over untouched', () => {
    const stored = { backend_type: 'llamacpp', device: 'cuda', threads: 4 };
    const submitted = { backend_type: 'llamacpp', device: 'cuda', threads: 8 };
    expect(unchangedBackendFields(submitted, stored).sort()).toEqual(['backend_type', 'device']);
  });

  it('grandfathers nothing once the backend type changes', () => {
    // A different backend re-homes every field, so no value is "the one that
    // was already stored" any more.
    const stored = { backend_type: 'llamacpp', device: 'cuda' };
    const submitted = { backend_type: 'huggingface_causal', device: 'cuda' };
    expect(unchangedBackendFields(submitted, stored)).toEqual([]);
  });

  it('grandfathers nothing when creating, since there is no stored spec', () => {
    expect(unchangedBackendFields({ backend_type: 'llamacpp', device: 'cuda' }, undefined)).toEqual([]);
  });
});

describe('sanitizeIntentBackend', () => {
  it('strips every server-derived field and keeps the rest', () => {
    const dirty = {
      backend_type: 'llamacpp',
      alias: 'x',
      model_source: 'repo://m:v1',
      host: '0.0.0.0',
      port: 8080,
      api_key: 'secret',
      threads: 4,
    };
    const cleaned = sanitizeIntentBackend(dirty);
    expect(cleaned).toEqual({ backend_type: 'llamacpp', threads: 4 });
  });
});

describe('resources.gpu_count (S-058 mirror of app/validation.py)', () => {
  const sglang = { backend_type: 'sglang', tp_size: 2 };
  const llamacpp = { backend_type: 'llamacpp', devices: '0,1' };
  const vllm = { backend_type: 'vllm', tensor_parallel_size: 4 };

  it('never errors on a missing explicit count; the server derives it', () => {
    const payload: any = {
      ...validRequest,
      backend: sglang,
      resources: { vram_gb: 30 },
    };
    // No explicit gpu_count → nothing to disagree with; the server resolves
    // gpu_count=2 from tp_size at create time (validation.py).
    expect(validateIntentRequest(payload)).toEqual([]);
  });

  it('derives from llamacpp devices', () => {
    const errors = errorsFor({ backend: llamacpp });
    expect(errors).toEqual([]);
  });

  it('rejects an explicit count that disagrees with sglang tp_size', () => {
    const errors = errorsFor({ backend: sglang, resources: { vram_gb: 30, gpu_count: 1 } });
    const err = errors.find((e) => e.field === 'resources.gpu_count');
    expect(err).toBeDefined();
    expect(err!.message).toContain('tp_size');
    expect(err!.message).toContain('2');
  });

  it('rejects an explicit count that disagrees with llamacpp devices', () => {
    const errors = errorsFor({ backend: llamacpp, resources: { vram_gb: 30, gpu_count: 3 } });
    const err = errors.find((e) => e.field === 'resources.gpu_count');
    expect(err).toBeDefined();
    expect(err!.message).toContain('devices');
    expect(err!.message).toContain('2');
  });

  it('derives from a lone vllm parallelism dimension', () => {
    expect(errorsFor({ backend: vllm })).toEqual([]);
    const errors = errorsFor({ backend: vllm, resources: { vram_gb: 30, gpu_count: 2 } });
    const err = errors.find((e) => e.field === 'resources.gpu_count');
    expect(err).toBeDefined();
    expect(err!.message).toContain('tensor_parallel_size');
    expect(err!.message).toContain('4');
  });

  it('multiplies vllm tensor and pipeline parallelism', () => {
    const both = { backend_type: 'vllm', tensor_parallel_size: 4, pipeline_parallel_size: 2 };
    expect(errorsFor({ backend: both, resources: { vram_gb: 30, gpu_count: 8 } })).toEqual([]);
    const errors = errorsFor({ backend: both, resources: { vram_gb: 30, gpu_count: 4 } });
    const err = errors.find((e) => e.field === 'resources.gpu_count');
    expect(err).toBeDefined();
    expect(err!.message).toContain('tensor_parallel_size × backend.pipeline_parallel_size');
    expect(err!.message).toContain('8');
  });

  it('keeps huggingface single-GPU by default and rejects multi-GPU', () => {
    expect(fieldNames({ resources: { gpu_count: 1 } })).not.toContain('resources.gpu_count');
    const errors = errorsFor({ resources: { vram_gb: 20, gpu_count: 2 } });
    expect(errors.some((e) => e.field === 'resources.gpu_count' && e.message.includes('single-GPU'))).toBe(true);
  });

  it('rejects zero or negative counts', () => {
    for (const bad of [0, -1]) {
      expect(fieldNames({ resources: { gpu_count: bad } })).toContain('resources.gpu_count');
    }
  });

  it('keeps whisper.cpp and NeMo-Speech single-GPU too', () => {
    for (const backend_type of ['whispercpp', 'nemospeech']) {
      expect(fieldNames({ backend: { backend_type }, resources: { gpu_count: 1 } })).not.toContain(
        'resources.gpu_count',
      );
      const errors = errorsFor({
        backend: { backend_type },
        resources: { vram_gb: 10, gpu_count: 2 },
      });
      expect(errors.some((e) => e.field === 'resources.gpu_count' && e.message.includes('single-GPU'))).toBe(true);
    }
  });
});

describe('llama.cpp device positions (S-058 mirror of _validate_gpu_device_positions)', () => {
  const base = { backend_type: 'llamacpp', split_mode: 'row' };

  it('rejects a devices entry beyond the resolved count', () => {
    const errors = errorsFor({
      backend: { ...base, devices: 'CUDA1,CUDA2' },
      resources: { vram_gb: 30, gpu_count: 2 },
    });
    const err = errors.find((e) => e.field === 'backend.devices');
    expect(err).toBeDefined();
    expect(err!.message).toContain('out of range');
  });

  it('rejects main_gpu beyond the resolved count', () => {
    const errors = errorsFor({
      backend: { ...base, main_gpu: 2 },
      resources: { vram_gb: 30, gpu_count: 2 },
    });
    const err = errors.find((e) => e.field === 'backend.main_gpu');
    expect(err).toBeDefined();
    expect(err!.message).toContain('out of range');
  });

  it('accepts in-range positions', () => {
    const errors = errorsFor({
      backend: { ...base, devices: 'CUDA0,CUDA1', main_gpu: 1 },
      resources: { vram_gb: 30, gpu_count: 2 },
    });
    expect(errors).toEqual([]);
  });

  it('leaves devices "none" alone', () => {
    // 'none' disables offloading — it is not a position, so never range-checked.
    const errors = errorsFor({
      backend: { ...base, devices: 'none', split_mode: 'none' },
      resources: { vram_gb: 30, gpu_count: 1 },
    });
    expect(errors).toEqual([]);
  });

  it('grandfathers an unchanged offending value on update', () => {
    const current = { backend_type: 'llamacpp', devices: 'CUDA1,CUDA2', split_mode: 'row' };
    const payload: any = {
      ...validRequest,
      backend: { ...current },
      resources: { vram_gb: 30, gpu_count: 2 },
    };
    const unchanged = unchangedBackendFields(payload.backend, current);
    expect(validateIntentRequest(payload, unchanged)).toEqual([]);
  });

  it('rejects a changed offending value on update', () => {
    const current = { backend_type: 'llamacpp', devices: 'CUDA0,CUDA1', split_mode: 'row' };
    const payload: any = {
      ...validRequest,
      backend: { ...current, devices: 'CUDA1,CUDA2' },
      resources: { vram_gb: 30, gpu_count: 2 },
    };
    const unchanged = unchangedBackendFields(payload.backend, current);
    const errors = validateIntentRequest(payload, unchanged);
    expect(errors.some((e) => e.field === 'backend.devices' && e.message.includes('out of range'))).toBe(true);
  });
});
