package strands

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"slices"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/gemma4"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// readoutConfig is decision_config.json of a Strands Decider v2 checkpoint.
type readoutConfig struct {
	Interface             string   `json:"interface"`
	FormatVersion         int      `json:"format_version"`
	Prompt                string   `json:"prompt"`
	Codes                 []string `json:"codes"`
	TokenIDs              []int32  `json:"token_ids"`
	Temperature           float32  `json:"temperature"`
	FinalLogitSoftcapping float32  `json:"final_logit_softcapping"`
	AttentionMode         string   `json:"attention_mode"`
	Pooling               string   `json:"pooling"`
	MaxLengthValidated    int      `json:"max_length_validated"`
}

// ReadoutModel implements Strands Decider v2: a Gemma 4 torso read at the last
// prompt token by one row per answer code. Its prompt, attention and readout
// follow strands_decider/core (Apache-2.0).
type ReadoutModel struct {
	*gemma4.Model
	Readout *nn.Linear
	config  readoutConfig
	prompt  chatPrompt
}

var _ model.Scorer = (*ReadoutModel)(nil)

func newReadoutModel(root *model.Root) (model.Model, error) {
	var cfg readoutConfig
	if err := root.Manifest.ReadConfigJSON("decision_config.json", &cfg); err != nil {
		return nil, fmt.Errorf("read Strands Decider decision config: %w", err)
	}
	finite := func(v float32) bool { return v > 0 && !math.IsInf(float64(v), 0) && !math.IsNaN(float64(v)) }
	if cfg.Interface != "strands-decider" || cfg.FormatVersion != 1 || cfg.Prompt != "strands-chat" ||
		cfg.AttentionMode != "prefix_bidir" || cfg.Pooling != "last" || cfg.MaxLengthValidated <= 0 ||
		len(cfg.Codes) != 255 || len(cfg.TokenIDs) != 255 || !finite(cfg.Temperature) || !finite(cfg.FinalLogitSoftcapping) {
		return nil, fmt.Errorf("unsupported Strands Decider decision config (prompt %q, attention %q)", cfg.Prompt, cfg.AttentionMode)
	}
	backbone, err := gemma4.NewModel(root)
	if err != nil {
		return nil, err
	}
	m := &ReadoutModel{Model: backbone.(*gemma4.Model), config: cfg}
	// prefix_bidir: the state attends to itself and each question to the state
	// and itself, in both directions, with no sliding window.
	m.NoncausalAttention = true

	tok := m.Tokenizer()
	seen := make(map[int32]bool, len(cfg.TokenIDs))
	for i, code := range cfg.Codes {
		id := cfg.TokenIDs[i]
		if seen[id] || !slices.Equal(tok.EncodeLiteral(code), []int32{id}) {
			return nil, fmt.Errorf("invalid Strands Decider answer code %q at row %d", code, i)
		}
		seen[id] = true
	}
	if m.prompt, err = newChatPrompt(tok); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *ReadoutModel) MaxContextLength() int {
	return min(m.config.MaxLengthValidated, m.Model.MaxContextLength())
}

func (m *ReadoutModel) LoadWeights(tensors map[string]*mlx.Array) error {
	if err := m.Model.LoadWeights(tensors); err != nil {
		return err
	}
	w := tensors["weight"]
	if w == nil || !slices.Equal(w.Dims(), []int{255, int(m.HiddenSize)}) || (w.DType() != mlx.DTypeBFloat16 && w.DType() != mlx.DTypeFloat32) {
		return fmt.Errorf("Strands Decider requires a BF16 or FP32 readout weight of shape [255,%d]", m.HiddenSize)
	}
	m.Readout = &nn.Linear{Weight: w}
	return nil
}

// NewCaches registers no caches: the runner schedules whole rows, and each row
// owns the temporary caches its state and questions share.
func (m *ReadoutModel) NewCaches() []cache.Cache { return nil }

// readoutLayout is one row: a state, then questions that each read the state
// at the same positions and see no other question.
type readoutLayout struct {
	done     <-chan struct{}
	stateEnd int
	ends     []int
	options  []int
}

func (m *ReadoutModel) Forward(b *batch.Batch, _ []cache.Layer) (*mlx.Array, *mlx.Array) {
	rows := make([]*mlx.Array, len(b.SeqQueryLens))
	for i, n := range b.SeqQueryLens {
		row := b.Row(i)
		var layout *readoutLayout
		if len(row.Layout) > 0 {
			layout, _ = row.Layout[0].(*readoutLayout)
		}
		var h *mlx.Array
		if layout != nil {
			h = m.forwardRow(row, layout)
		} else {
			h, _ = m.Model.Forward(row, nil)
		}
		if padding := b.InputIDs.Dim(1) - int(n); padding > 0 {
			h = h.Concatenate(1, mlx.Zeros(h.DType(), 1, padding, h.Dim(2)))
		}
		rows[i] = h
	}
	h := mlx.Concatenate(rows, 0)
	return h, h
}

func (m *ReadoutModel) forwardRow(row *batch.Batch, layout *readoutLayout) *mlx.Array {
	caches := m.Model.NewCaches()
	layers := cache.Layers(caches)
	defer func() {
		for _, c := range caches {
			c.Free()
		}
	}()
	run := func(start, end, offset int) *mlx.Array {
		return mlx.ScopedEval(func() []*mlx.Array {
			h, _ := m.Model.Forward(&batch.Batch{
				InputIDs:     row.InputIDs.Slice(mlx.Slice(), mlx.Slice(start, end)),
				SeqOffsets:   []int32{int32(offset)},
				SeqQueryLens: []int32{int32(end - start)},
				Layout:       []any{nil},
			}, layers)
			return []*mlx.Array{h}
		})[0]
	}

	state := run(0, layout.stateEnd, 0)
	parts := []*mlx.Array{state}
	start := layout.stateEnd
	for i, end := range layout.ends {
		select {
		case <-layout.done:
			// The scorer discards a canceled response; keep the row's shape.
			parts = append(parts, mlx.Zeros(state.DType(), 1, layout.ends[len(layout.ends)-1]-start, state.Dim(2)))
			return mlx.Concatenate(parts, 1)
		default:
		}
		if i > 0 {
			for _, c := range caches {
				if !c.Restore(nil, layout.stateEnd) {
					panic("strands: could not rewind the state cache")
				}
			}
		}
		parts = append(parts, run(start, end, layout.stateEnd))
		start = end
	}
	return mlx.Concatenate(parts, 1)
}

// chatPrompt is the publisher's strands-chat prompt as token ids: one Gemma 4
// user turn holding the state and then one question, and the model turn.
type chatPrompt struct {
	tok                      *tokenizer.Tokenizer
	bos, turnOpen, turnClose int32
}

func newChatPrompt(tok *tokenizer.Tokenizer) (chatPrompt, error) {
	p := chatPrompt{tok: tok}
	for name, id := range map[string]*int32{"<bos>": &p.bos, "<|turn>": &p.turnOpen, "<turn|>": &p.turnClose} {
		var ok bool
		if *id, ok = tok.GetSpecialToken(name); !ok {
			return p, fmt.Errorf("Strands Decider tokenizer has no %s token", name)
		}
	}
	return p, nil
}

// literal encodes text without matching control tokens, so request text that
// spells one stays text.
func (p chatPrompt) literal(text string) []int32 {
	return p.tok.EncodeSegments([]tokenizer.Segment{{Text: text, Literal: true}}, false)
}

func (p chatPrompt) state(state string) []int32 {
	text := "user\n<state>\n"
	if state != "" {
		text += state + "\n"
	}
	return append([]int32{p.bos, p.turnOpen}, p.literal(text+"</state>\n")...)
}

func (p chatPrompt) question(question string) []int32 {
	ids := append(p.literal(question), p.turnClose)
	ids = append(ids, p.literal("\n")...)
	ids = append(ids, p.turnOpen)
	return append(ids, p.literal("model\n")...)
}

func (m *ReadoutModel) Score(ctx context.Context, input llm.ScoreRequest, forward model.ScoreForward) (llm.ScoreResponse, error) {
	cached := 0
	result := llm.ScoreResponse{CachedTokens: &cached}
	badRequest := func(err error) (llm.ScoreResponse, error) {
		return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
	}
	if len(input.Rows) < 1 || len(input.Rows) > 64 || len(input.Images) != 0 || input.MaxTokens < 1 || input.MaxTokens > m.MaxContextLength() {
		return badRequest(fmt.Errorf("invalid Strands Decider questions, images, or context limit"))
	}

	state := m.prompt.state(input.State)
	var group *model.PreparedRequest
	var layout *readoutLayout
	flush := func() error {
		_, err := forward(ctx, group, nil, func(hidden *mlx.Array) error {
			for i, end := range layout.ends {
				if err := ctx.Err(); err != nil {
					return err
				}
				result.Logits = append(result.Logits, m.logits(hidden, end-1, layout.options[i]))
			}
			return nil
		})
		if err == nil {
			reused := (len(layout.ends) - 1) * layout.stateEnd
			cached += reused
			result.InputTokens += len(group.Tokens) + reused
		}
		return err
	}
	for i, row := range input.Rows {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		options := len(row.Candidates)
		if options < 2 || options > len(m.config.Codes) || !slices.Equal(row.Candidates, m.config.Codes[:options]) {
			return badRequest(fmt.Errorf("question %d has invalid answer codes", i))
		}
		question := m.prompt.question(row.Prompt)
		if n := len(state) + len(question); n > input.MaxTokens {
			return badRequest(fmt.Errorf("question %d needs %d tokens; limit is %d", i, n, input.MaxTokens))
		}
		// Pack questions after one copy of the state, and flush before the
		// row outgrows the context.
		if group != nil && len(group.Tokens)+len(question) > input.MaxTokens {
			if err := flush(); err != nil {
				return result, err
			}
			group = nil
		}
		if group == nil {
			layout = &readoutLayout{done: ctx.Done(), stateEnd: len(state)}
			group = &model.PreparedRequest{Tokens: slices.Clone(state), Layout: layout}
		}
		group.Tokens = append(group.Tokens, question...)
		layout.ends = append(layout.ends, len(group.Tokens))
		layout.options = append(layout.options, options)
	}
	if err := flush(); err != nil {
		return result, err
	}
	return result, ctx.Err()
}

// logits reads one question as the publisher does: z = bf16(W bf16(h)), then
// tanh(z/c)*c/T in FP32 over the question's own codes.
func (m *ReadoutModel) logits(hidden *mlx.Array, last, options int) []float32 {
	h := hidden.Slice(mlx.Slice(), mlx.Slice(last, last+1), mlx.Slice())
	z := m.Readout.Forward(h.AsType(m.Readout.Weight.DType())).AsType(mlx.DTypeFloat32)
	c := m.config.FinalLogitSoftcapping
	z = mlx.MulScalar(mlx.DivScalar(z, c).Tanh(), c/m.config.Temperature).Reshape(255)
	mlx.Eval(z)
	return z.Floats()[:options]
}
