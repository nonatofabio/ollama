package create

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

func writeStrandsV2Source(t *testing.T, dir string) {
	t.Helper()
	writeConfigJSON(t, dir, `{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","text_config":{"hidden_size":4,"num_hidden_layers":1}}`)
	decision := `{"interface":"strands-decider","format_version":1,"prompt":"strands-chat","inputs":["text"],"temperature":1.5,"final_logit_softcapping":30.0,"attention_mode":"prefix_bidir","pooling":"last","max_length_validated":32768,"codes":[` + strings.TrimSuffix(strings.Repeat(`"A",`, 255), ",") + `],"token_ids":[` + strings.TrimSuffix(strings.Repeat(`32,`, 255), ",") + `]}`
	if err := os.WriteFile(filepath.Join(dir, "decision_config.json"), []byte(decision), 0o600); err != nil {
		t.Fatal(err)
	}
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.language_model.embed_tokens.weight", "BF16", []int32{8, 4}, make([]byte, 64)),
	})
	createTestSafetensors(t, filepath.Join(dir, "readout.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("weight", "BF16", []int32{255, 4}, make([]byte, 2040)),
	})
}

func TestStrandsDeciderV2Import(t *testing.T) {
	dir := t.TempDir()
	writeStrandsV2Source(t, dir)
	files, err := SafetensorsWeightFiles(dir)
	if err != nil || !slices.Contains(files, "readout.safetensors") {
		t.Fatalf("weight files = %v, %v", files, err)
	}
	store := newCaptureStore()
	var renderer string
	var capabilities []string
	err = Create(t.Context(), "strands-v2-test", dir, testPipelineOptions(), store, func(_ context.Context, _ string, info ManifestInfo) error {
		renderer, capabilities = info.ModelConfig.Renderer, info.ModelConfig.Capabilities
		return nil
	}, func(string) {})
	if err != nil {
		t.Fatal(err)
	}
	if renderer != "strands-chat" || !slices.Equal(capabilities, []string{"decision"}) {
		t.Fatalf("renderer = %q, capabilities = %v", renderer, capabilities)
	}
	if got := string(store.blobs["config.json"]); !strings.Contains(got, `"architectures":["StrandsDeciderForDecision"]`) {
		t.Fatalf("config = %s", got)
	}
	if store.blobs["decision_config.json"] == nil {
		t.Fatalf("blobs = %v", store.names())
	}
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if inv, err = prepareStrandsInventory(inv); err != nil {
		t.Fatal(err)
	}
	if got := inv.Tensors["weight"]; got.File != "readout.safetensors" || got.Dtype != "BF16" {
		t.Fatalf("readout = %+v", got)
	}
	policy, err := newTensorImportTransform(inv)
	if err != nil {
		t.Fatal(err)
	}
	if got := policy.quantizationType("weight", []int32{255, 1536}, "int8"); got != "" {
		t.Fatalf("readout quantized to %q", got)
	}
}

func TestStrandsDeciderV2Detection(t *testing.T) {
	dir := t.TempDir()
	writeStrandsV2Source(t, dir)
	cfg, _, err := readSourceModelConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range []string{"Gemma4ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration"} {
		cfg.Architectures = []string{arch}
		if ok, err := isStrandsDeciderV2(dir, cfg); !ok || err != nil {
			t.Fatalf("%s: detected = %v, %v", arch, ok, err)
		}
	}
	cfg.Architectures = []string{"Qwen3_5Model"}
	if ok, err := isStrandsDeciderV2(dir, cfg); ok || err != nil {
		t.Fatalf("detected a Qwen checkpoint: %v, %v", ok, err)
	}
	cfg.Architectures = []string{"Gemma4ForConditionalGeneration"}
	if err := os.WriteFile(filepath.Join(dir, "decision_config.json"), []byte(`{"interface":"other"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if ok, err := isStrandsDeciderV2(dir, cfg); ok || err != nil {
		t.Fatalf("detected another interface: %v, %v", ok, err)
	}
}

func TestStrandsDeciderV2RejectsWrongReadoutBeforeWriting(t *testing.T) {
	dir := t.TempDir()
	writeStrandsV2Source(t, dir)
	createTestSafetensors(t, filepath.Join(dir, "readout.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("weight", "BF16", []int32{254, 4}, make([]byte, 2032)),
	})
	store := newCaptureStore()
	err := Create(t.Context(), "strands-v2-test", dir, testPipelineOptions(), store, func(context.Context, string, ManifestInfo) error { return nil }, func(string) {})
	if err == nil || !strings.Contains(err.Error(), "readout of shape [255,4]") || len(store.blobs) != 0 {
		t.Fatalf("import error = %v; blobs = %v", err, store.names())
	}
}
