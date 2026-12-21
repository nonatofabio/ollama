package create

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ollama/ollama/fs/safetensors"
)

const strandsDeciderArchitecture = "StrandsDeciderForDecision"

// isStrandsDeciderV2 reports whether dir holds a Strands Decider v2
// checkpoint: Gemma 4 weights, a token readout, and a decision_config.json
// that names the strands-decider interface.
func isStrandsDeciderV2(dir string, cfg sourceModelConfig) (bool, error) {
	switch cfg.Architecture() {
	case "Gemma4ForConditionalGeneration", "Gemma4ForCausalLM", "Gemma4UnifiedForConditionalGeneration", "Gemma4UnifiedForCausalLM":
	default:
		return false, nil
	}
	data, err := os.ReadFile(filepath.Join(dir, "decision_config.json"))
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	var decision struct {
		Interface string `json:"interface"`
	}
	if err := json.Unmarshal(data, &decision); err != nil {
		return false, fmt.Errorf("parse decision_config.json: %w", err)
	}
	return decision.Interface == "strands-decider", nil
}

// prepareStrandsInventory adds the v2 token readout and selects the Strands
// Decider runner without changing source files.
func prepareStrandsInventory(inv Inventory) (Inventory, error) {
	var backbone struct {
		TextConfig struct {
			HiddenSize int32 `json:"hidden_size"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(inv.RawConfig, &backbone); err != nil {
		return Inventory{}, fmt.Errorf("parse Strands Decider backbone config: %w", err)
	}
	data, err := os.ReadFile(filepath.Join(inv.Dir, "decision_config.json"))
	if err != nil {
		return Inventory{}, fmt.Errorf("read Strands Decider decision config: %w", err)
	}
	var decision struct {
		FormatVersion         int      `json:"format_version"`
		Prompt                string   `json:"prompt"`
		Codes                 []string `json:"codes"`
		TokenIDs              []int32  `json:"token_ids"`
		Temperature           float32  `json:"temperature"`
		FinalLogitSoftcapping float32  `json:"final_logit_softcapping"`
		AttentionMode         string   `json:"attention_mode"`
		Pooling               string   `json:"pooling"`
	}
	if err := json.Unmarshal(data, &decision); err != nil {
		return Inventory{}, fmt.Errorf("parse Strands Decider decision config: %w", err)
	}
	if backbone.TextConfig.HiddenSize <= 0 || decision.FormatVersion != 1 || decision.Prompt != "strands-chat" || len(decision.Codes) != 255 || len(decision.TokenIDs) != 255 || decision.AttentionMode != "prefix_bidir" || decision.Pooling != "last" || decision.Temperature <= 0 || decision.FinalLogitSoftcapping <= 0 {
		return Inventory{}, fmt.Errorf("unsupported Strands Decider decision config (prompt %q, attention %q)", decision.Prompt, decision.AttentionMode)
	}
	reader, err := safetensors.OpenForExtraction(filepath.Join(inv.Dir, "readout.safetensors"))
	if err != nil {
		return Inventory{}, fmt.Errorf("open Strands Decider readout: %w", err)
	}
	defer reader.Close()
	if names := reader.ListTensors(); !slices.Equal(names, []string{"weight"}) {
		return Inventory{}, fmt.Errorf("Strands Decider readout must contain only weight")
	}
	weight, err := reader.GetTensor("weight")
	if err != nil || (weight.Dtype != "BF16" && weight.Dtype != "F32") || !slices.Equal(weight.Shape, []int32{255, backbone.TextConfig.HiddenSize}) {
		return Inventory{}, fmt.Errorf("Strands Decider requires a BF16 or FP32 readout of shape [255,%d]", backbone.TextConfig.HiddenSize)
	}
	if inv.Has("weight") {
		return Inventory{}, fmt.Errorf("Strands Decider readout weight collides with a backbone tensor")
	}
	inv.Tensors["weight"] = SourceTensor{Name: "weight", Dtype: weight.Dtype, Shape: weight.Shape, File: "readout.safetensors"}

	var output map[string]json.RawMessage
	if err := json.Unmarshal(inv.RawConfig, &output); err != nil {
		return Inventory{}, err
	}
	inv.Config.Architectures = []string{strandsDeciderArchitecture}
	if output["architectures"], err = json.Marshal(inv.Config.Architectures); err != nil {
		return Inventory{}, err
	}
	if inv.RawConfig, err = json.Marshal(output); err != nil {
		return Inventory{}, err
	}
	return inv, nil
}

func newStrandsDeciderImportTransform(rawConfig json.RawMessage) (quantizePolicy, error) {
	var cfg struct {
		ModelType string `json:"model_type"`
	}
	if len(rawConfig) > 0 {
		if err := json.Unmarshal(rawConfig, &cfg); err != nil {
			return nil, fmt.Errorf("strands: parse config.json: %w", err)
		}
	}
	if !strings.HasPrefix(cfg.ModelType, "gemma4") {
		return newQwen35DecisionImportTransform(rawConfig)
	}
	t, err := newGemma4ImportTransform(rawConfig)
	if err != nil {
		return nil, err
	}
	return strandsImportTransform{t.(gemma4ImportTransform)}, nil
}

// strandsImportTransform quantizes the Gemma 4 backbone as Gemma 4 does and
// keeps the token readout at source precision.
type strandsImportTransform struct{ gemma4ImportTransform }

func (t strandsImportTransform) quantizationType(name string, shape []int32, requested string) string {
	if name == "weight" {
		return ""
	}
	return t.gemma4ImportTransform.quantizationType(name, shape, requested)
}
