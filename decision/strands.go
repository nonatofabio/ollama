package decision

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
)

var strandsHeaders = map[string]string{
	"noul":   "Decide whether the statement is true of the state.",
	"choice": "Select exactly one option.",
	"score":  "Rate the state against the ordered levels below (lowest first).",
}

// Strands Decider's pointer head reads each question independently. Its prompt
// and option boundaries follow strands_decider/prompting.py (Apache-2.0).
func encodeStrands(req Request, c *Compiled) error {
	state, err := strandsContent(req.State)
	if err != nil || strings.TrimSpace(state) == "" {
		return fmt.Errorf("state must be a nonempty string, object, or array")
	}
	for name, q := range req.Questions.All() {
		f, err := strandsField(name, q)
		if err != nil {
			return fmt.Errorf("question %q: %w", name, err)
		}
		header, typ := strandsHeaders[q.Type], 0
		if q.Type == "choice" {
			typ = 1
		} else if q.Type == "score" {
			typ = 2
		}
		var prompt strings.Builder
		fmt.Fprintf(&prompt, "<question type=\"%s\">\n%s\n%s\n<options>\n", q.Type, header, f.Description)
		row := llm.ScorePointerRow{Prefix: "<state>\n" + state + "\n</state>\n", Type: typ}
		for i, option := range f.Choices {
			start := prompt.Len()
			fmt.Fprintf(&prompt, "%d. %v", i+1, option.Value)
			description := strings.Join(strings.Fields(option.Description.(string)), " ")
			if description != "" {
				prompt.WriteString(" — " + description)
			}
			row.Options = append(row.Options, [2]int{start, prompt.Len()})
			prompt.WriteByte('\n')
		}
		prompt.WriteString("</options>\n</question>\n<answer>")
		row.Prompt = prompt.String()
		c.Request.PointerRows = append(c.Request.PointerRows, row)
		c.fields = append(c.fields, f)
	}
	return nil
}

// Strands Decider v2 reads one answer code per option after each question. Its
// strands-chat text follows strands_decider/core/prompt.py (Apache-2.0); the
// model adds the Gemma 4 turn tokens around the state and each question. As
// in the publisher's API, the state may be empty.
func encodeStrandsChat(req Request, c *Compiled) error {
	if n := req.Questions.Len(); n < 1 || n > 64 {
		return fmt.Errorf("questions must contain 1–64 fields")
	}
	if len(req.Images) > 0 || len(req.Videos) > 0 {
		return fmt.Errorf("image and video inputs are not supported by this decision model")
	}
	if len(bytes.TrimSpace(req.State)) > 0 {
		state, err := strandsContent(req.State)
		if err != nil {
			return fmt.Errorf("state must be a string, object, or array")
		}
		c.Request.State = state
	}
	for name, q := range req.Questions.All() {
		f, err := strandsField(name, q)
		if err != nil {
			return fmt.Errorf("question %q: %w", name, err)
		}
		var prompt strings.Builder
		fmt.Fprintf(&prompt, "<question type=\"%s\">\n%s\n%s\n<options>\n", q.Type, strandsHeaders[q.Type], f.Description)
		row := llm.ScoreRow{}
		for i, option := range f.Choices {
			code := strandsCode(i)
			fmt.Fprintf(&prompt, "%s. %s", code, strings.Join(strings.Fields(fmt.Sprint(option.Value)), " "))
			if description := strings.Join(strings.Fields(option.Description.(string)), " "); description != "" {
				prompt.WriteString(" — " + description)
			}
			prompt.WriteByte('\n')
			row.Candidates = append(row.Candidates, code)
		}
		prompt.WriteString("</options>\nAnswer with the code of one option.\n</question>")
		row.Prompt = prompt.String()
		c.Request.Rows = append(c.Request.Rows, row)
		c.fields = append(c.fields, f)
	}
	return nil
}

// strandsCode is the spreadsheet column name of answer code i, A to IV
// without GZ, which the Gemma 4 tokenizer splits.
func strandsCode(i int) string {
	if i < 26 {
		return string(rune('A' + i))
	}
	if i -= 26; i >= 6*26+25 {
		i++
	}
	return string([]rune{rune('A' + i/26), rune('A' + i%26)})
}

// strandsConfidence is Strands Decider's own confidence: the normalized top
// probability of a choice, and one minus the normalized standard deviation of
// a score (strands_decider/confidence.py).
func strandsConfidence(p []float64, typ string) float64 {
	n := float64(len(p))
	if len(p) < 2 {
		return 1
	}
	if typ == "choice" {
		return max(0, min(1, (n*slices.Max(p)-1)/(n-1)))
	}
	var mean, variance float64
	for i, v := range p {
		mean += float64(i) * v
	}
	for i, v := range p {
		variance += v * (float64(i) - mean) * (float64(i) - mean)
	}
	return max(0, min(1, 1-math.Sqrt(variance)/((n-1)/2)))
}

func strandsField(name string, q Question) (compiledField, error) {
	f := compiledField{Field: Field{Name: name}, typ: q.Type}
	if strings.TrimSpace(name) == "" {
		return f, fmt.Errorf("field name must not be empty")
	}
	var err error
	f.Description, err = strandsContent(q.Instructions)
	if err != nil || strings.TrimSpace(f.Description) == "" {
		return f, fmt.Errorf("instructions must be a nonempty string, object, or array")
	}
	add := func(value any, description string) {
		f.Choices = append(f.Choices, Choice{Value: value, Description: strings.TrimSpace(description)})
	}
	limit := 255
	switch q.Type {
	case "noul":
		criteria := map[string]string{
			"false": "the statement does not hold for this state",
			"true":  "the statement holds for this state",
		}
		if raw := bytes.TrimSpace(q.Criteria); len(raw) > 0 && string(raw) != "null" {
			var values map[string]*string
			if err := json.Unmarshal(raw, &values); err != nil {
				return f, fmt.Errorf("noul criteria must be an object of true/false descriptions")
			}
			for k, v := range values {
				if (k != "true" && k != "false") || v == nil {
					return f, fmt.Errorf("noul criteria must contain only true/false string descriptions")
				}
				criteria[k] = *v
			}
		}
		add(false, criteria["false"])
		add(true, criteria["true"])
	case "choice":
		criteria := orderedmap.New[string, *string]()
		if err := json.Unmarshal(q.Criteria, criteria); err != nil {
			return f, fmt.Errorf("choice criteria must map option keys to descriptions or null")
		}
		for k, v := range criteria.All() {
			if strings.TrimSpace(k) == "" {
				return f, fmt.Errorf("choice keys must not be empty")
			}
			description := ""
			if v != nil {
				description = *v
			}
			add(k, description)
		}
	case "score":
		limit = 10
		var criteria []*string
		if err := json.Unmarshal(q.Criteria, &criteria); err != nil {
			return f, fmt.Errorf("score criteria must be an array of descriptions")
		}
		for i, v := range criteria {
			if v == nil {
				return f, fmt.Errorf("score descriptions must be strings")
			}
			add(strconv.Itoa(i), *v)
		}
	default:
		return f, fmt.Errorf("type must be choice, noul, or score")
	}
	if len(f.Choices) < 2 || len(f.Choices) > limit {
		return f, fmt.Errorf("criteria must contain 2–%d candidates", limit)
	}
	return f, nil
}

func strandsContent(raw json.RawMessage) (string, error) {
	if raw = bytes.TrimSpace(raw); len(raw) > 0 && (raw[0] == '{' || raw[0] == '[') {
		return renderers.PythonJSON(raw, 2)
	}
	text, err := Content(raw)
	return strings.TrimSpace(text), err
}
