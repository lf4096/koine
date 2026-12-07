package openai

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/lf4096/koine"
	"github.com/lf4096/koine/internal/testenv"
)

func TestLiveChatStream(t *testing.T) {
	d := New(liveOpts(t)...).ChatCompletionsModel(testenv.Get("KOINE_TEST_OPENAI_CHAT_MODEL", "gpt-4.1-mini"))

	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		MaxTokens: 64,
		Messages:  []koine.Message{koine.UserText("Reply with one word: pong")},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	sawText := false
	for stream.Next() {
		if stream.Event().Type == koine.EventTextDelta {
			sawText = true
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatal(err)
	}
	resp := stream.Response()
	if !sawText || resp.Message.Text() == "" {
		t.Fatalf("no text streamed: %#v", resp)
	}
	if resp.Usage.OutputTokens == 0 {
		t.Errorf("usage not populated: %#v", resp.Usage)
	}
}

func TestLiveChatToolChain(t *testing.T) {
	d := New(liveOpts(t)...).ChatCompletionsModel(testenv.Get("KOINE_TEST_OPENAI_CHAT_MODEL", "gpt-4.1-mini"))
	ctx := context.Background()
	next := map[string]string{"alpha": "next key: beta", "beta": "next key: gamma", "gamma": "DONE, the value is 42"}
	req := &koine.LanguageRequest{
		MaxTokens: 2048,
		Tools: []koine.Tool{{
			Name:        "lookup",
			Description: "Look up a key; the result names the next key or says DONE with the value",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"key": map[string]any{"type": "string"}},
				"required":   []string{"key"},
			},
		}},
		Messages: []koine.Message{koine.UserText("Call lookup with key alpha. Each result names the next key; look it up with one call per step until a result says DONE, then reply with only the value.")},
	}
	steps := 0
	for {
		resp, err := d.Complete(ctx, req)
		if err != nil {
			t.Fatalf("step %d: %v", steps+1, err)
		}
		calls := resp.Message.ToolUses()
		if len(calls) == 0 {
			if steps < 3 || !strings.Contains(resp.Message.Text(), "42") {
				t.Fatalf("answer %q after %d tool steps, want 42 after 3", resp.Message.Text(), steps)
			}
			return
		}
		if steps++; steps > 5 {
			t.Fatalf("still calling tools after %d steps", steps)
		}
		req.Messages = append(req.Messages, resp.Message)
		for _, call := range calls {
			var in struct{ Key string }
			if err := json.Unmarshal(call.Input, &in); err != nil {
				t.Fatal(err)
			}
			req.Messages = append(req.Messages, koine.ToolResultText(call.ID, next[in.Key], false))
		}
	}
}

func TestLiveChatParallelTools(t *testing.T) {
	d := New(liveOpts(t)...).ChatCompletionsModel(testenv.Get("KOINE_TEST_OPENAI_CHAT_MODEL", "gpt-4.1-mini"))
	ctx := context.Background()
	req := &koine.LanguageRequest{
		MaxTokens: 2048,
		Tools: []koine.Tool{{
			Name:        "get_weather",
			Description: "Get current weather for a city",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
				"required":   []string{"city"},
			},
		}},
		Messages: []koine.Message{koine.UserText("Get the weather for Paris, Tokyo and Lima with three tool calls in one response, then summarize in one sentence.")},
	}
	resp, err := d.Complete(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	calls := resp.Message.ToolUses()
	if len(calls) < 2 {
		t.Fatalf("want parallel tool calls, got %d: %#v", len(calls), resp.Message)
	}
	req.Messages = append(req.Messages, resp.Message)
	for _, call := range calls {
		req.Messages = append(req.Messages, koine.ToolResultText(call.ID, "sunny, 22C", false))
	}
	resp2, err := d.Complete(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp2.Message.Text() == "" {
		t.Errorf("empty answer, stop %q: %#v", resp2.StopReason, resp2.Message)
	}
}

func TestLiveToolRoundTrip(t *testing.T) {
	m := New(liveOpts(t)...).LanguageModel(testenv.Key(t, "KOINE_TEST_OPENAI_MODEL"))
	ctx := context.Background()

	req := &koine.LanguageRequest{
		MaxTokens: 2048,
		Thinking:  &koine.Thinking{Effort: koine.ThinkingHigh},
		Tools: []koine.Tool{{
			Name:        "get_weather",
			Description: "Get current weather for a city",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
				"required":   []string{"city"},
			},
		}},
		Messages: []koine.Message{koine.UserText("What's the weather in Paris? Use the tool.")},
	}
	resp, err := m.Complete(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StopReason != koine.StopToolUse || len(resp.Message.ToolUses()) == 0 {
		t.Fatalf("expected tool use, got %q: %#v", resp.StopReason, resp.Message)
	}
	if resp.Usage.InputTokens == 0 || resp.Usage.OutputTokens == 0 {
		t.Errorf("usage not populated: %#v", resp.Usage)
	}
	// Only OpenAI returns encrypted reasoning, and it accepts a replay without
	// it, so nothing but this check notices when it goes missing.
	openAI := testenv.Get("KOINE_TEST_OPENAI_BASE_URL", "") == ""
	reasoned := false
	for _, b := range resp.Message.Blocks {
		if th, ok := b.(*koine.ThinkingBlock); ok {
			reasoned = true
			if enc, _ := rawField(t, th.Raw, "encrypted_content").(string); openAI && enc == "" {
				t.Fatalf("reasoning item without encrypted_content: %s", th.Raw.JSON)
			}
		}
	}

	call := resp.Message.ToolUses()[0]
	req.Messages = append(req.Messages, resp.Message, koine.ToolResultJSON(call.ID, json.RawMessage(`{"temperature":"22C","condition":"sunny"}`), false))
	resp2, err := m.Complete(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp2.StopReason != koine.StopEndTurn || resp2.Message.Text() == "" {
		t.Errorf("empty final answer, stop %q: %#v", resp2.StopReason, resp2.Message)
	}
	if !reasoned {
		t.Skip("turn 1 returned no reasoning item; reasoning replay not exercised")
	}
}
