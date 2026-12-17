package genaiengine

import (
	"context"
	"crypto/rand"
	"io"
	"iter"

	"google.golang.org/genai"

	"github.com/lf4096/koine"
)

// syntheticIDPrefix marks tool-call ids the engine minted because the model
// returned a FunctionCall without one; they are stripped on resend. The random
// rest keeps them unique across responses and within the characters every
// provider takes in an id.
const syntheticIDPrefix = "koine_"

// LanguageOptions carries request parameters specific to genai-based providers. Pass
// it via LanguageRequest.ProviderOptions keyed by the provider name.
type LanguageOptions struct {
	SafetySettings []*genai.SafetySetting
	// ThinkingConfig replaces the mapping from the normalized Thinking.
	ThinkingConfig *genai.ThinkingConfig
	// ExtraBody sets request body fields koine does not model, merged by the
	// SDK. A key names a field of the wire body by itself, not a path; a
	// map[string]any value merges into the map at that key, key by key at
	// every depth, and any other value, a map of another type included,
	// replaces what is there, a field koine sets included.
	ExtraBody map[string]any
	// ExtraHeaders sets headers on this request, replacing any of the same
	// name the client sends, except the headers the SDK sets itself after
	// them: Content-Type, x-server-timeout and the client's credentials (the
	// API key header, or Authorization and X-Goog-User-Project under Google
	// credentials). User-Agent and X-Goog-Api-Client keep the SDK's value next
	// to the caller's.
	ExtraHeaders map[string]string
}

// Stream performs one streaming generateContent call.
func (e *Engine) Stream(ctx context.Context, req *koine.LanguageRequest) (*koine.LanguageStream, error) {
	contents, config, err := e.encodeRequest(req)
	if err != nil {
		return nil, e.wrapErr(err)
	}
	pull, stop := iter.Pull2(e.Client.Models.GenerateContentStream(ctx, e.Model, contents, config))

	acc := &accumulator{name: e.Name, requestModel: e.Model}
	var pending []koine.Event
	blockIndex := -1
	blockKind := ""
	stopSent := false

	next := func() (koine.Event, error) {
		for {
			if len(pending) > 0 {
				ev := pending[0]
				pending = pending[1:]
				return ev, nil
			}
			resp, err, ok := pull()
			if err != nil {
				return koine.Event{}, e.wrapErr(err)
			}
			if !ok {
				if !stopSent {
					stopSent = true
					usage := acc.usage
					pending = append(pending,
						koine.Event{Type: koine.EventUsage, Usage: &usage},
						koine.Event{Type: koine.EventStop, StopReason: acc.stopReason()},
					)
					continue
				}
				return koine.Event{}, io.EOF
			}
			acc.addResponse(resp)
			if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
				continue
			}
			for _, part := range resp.Candidates[0].Content.Parts {
				switch {
				case part.FunctionCall != nil:
					blockKind = "tool"
					blockIndex++
					id := part.FunctionCall.ID
					if id == "" {
						id = syntheticIDPrefix + rand.Text()
					}
					input := acc.addFunctionCall(part, id)
					name := part.FunctionCall.Name
					pending = append(pending,
						koine.Event{Type: koine.EventToolCallStart, Index: blockIndex, ToolCall: &koine.ToolCallEvent{ID: id, Name: name}},
						koine.Event{Type: koine.EventToolCallEnd, Index: blockIndex, ToolCall: &koine.ToolCallEvent{ID: id, Name: name, Input: input}},
					)
				case part.Thought && part.Text != "":
					if blockKind != "thinking" {
						blockKind = "thinking"
						blockIndex++
					}
					acc.addThinking(part)
					pending = append(pending, koine.Event{Type: koine.EventThinkingDelta, Index: blockIndex, Text: part.Text})
				case part.Text != "":
					if blockKind != "text" {
						blockKind = "text"
						blockIndex++
					}
					acc.addText(part)
					pending = append(pending, koine.Event{Type: koine.EventTextDelta, Index: blockIndex, Text: part.Text})
				default:
					acc.addOther(part)
				}
			}
		}
	}
	final := func() (*koine.LanguageResponse, error) {
		return acc.response(), nil
	}
	closeFn := func() error {
		stop()
		return nil
	}
	return koine.NewLanguageStream(next, final, closeFn), nil
}
