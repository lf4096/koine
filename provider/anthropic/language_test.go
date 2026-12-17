package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"

	"github.com/lf4096/koine"
)

func sseServer(t *testing.T, capture *json.RawMessage, events ...string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body json.RawMessage
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		*capture = body
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			fmt.Fprint(w, e)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func event(name, data string) string {
	return "event: " + name + "\ndata: " + data + "\n\n"
}

var streamFixture = []string{
	event("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":25,"output_tokens":1,"cache_creation_input_tokens":2,"cache_read_input_tokens":3}}}`),
	event("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`),
	event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think"}}`),
	event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIG123"}}`),
	event("content_block_stop", `{"type":"content_block_stop","index":0}`),
	event("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`),
	event("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}`),
	event("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":" world"}}`),
	event("content_block_stop", `{"type":"content_block_stop","index":1}`),
	event("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}`),
	event("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`),
	event("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"SF\"}"}}`),
	event("content_block_stop", `{"type":"content_block_stop","index":2}`),
	event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":25,"output_tokens":42,"cache_creation_input_tokens":2,"cache_read_input_tokens":3,"output_tokens_details":{"thinking_tokens":7}}}`),
	event("message_stop", `{"type":"message_stop"}`),
}

func TestStreamEventsAndResponse(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Messages: []koine.Message{koine.UserText("hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	var events []koine.Event
	for stream.Next() {
		events = append(events, stream.Event())
	}
	if err := stream.Err(); err != nil {
		t.Fatal(err)
	}

	wantTypes := []koine.EventType{
		koine.EventThinkingDelta,
		koine.EventTextDelta, koine.EventTextDelta,
		koine.EventToolCallStart, koine.EventToolCallDelta, koine.EventToolCallDelta, koine.EventToolCallEnd,
		koine.EventUsage, koine.EventStop,
	}
	var gotTypes []koine.EventType
	for _, e := range events {
		gotTypes = append(gotTypes, e.Type)
	}
	if !reflect.DeepEqual(gotTypes, wantTypes) {
		t.Fatalf("event types = %v, want %v", gotTypes, wantTypes)
	}
	end := events[6]
	if end.ToolCall.ID != "toolu_1" || end.ToolCall.Name != "get_weather" || string(end.ToolCall.Input) != `{"city":"SF"}` {
		t.Errorf("tool_call_end = %#v", end.ToolCall)
	}
	if stop := events[8]; stop.StopReason != koine.StopToolUse {
		t.Errorf("stop reason = %q", stop.StopReason)
	}

	resp := stream.Response()
	if resp == nil {
		t.Fatal("nil response")
	}
	if resp.Model != "claude-test" || resp.Provider != Name || resp.StopReason != koine.StopToolUse {
		t.Errorf("response meta = %#v", resp)
	}
	wantUsage := koine.Usage{InputTokens: 25, OutputTokens: 42, CacheReadTokens: 3, CacheWriteTokens: 2, ReasoningTokens: 7}
	if resp.Usage != wantUsage {
		t.Errorf("usage = %#v, want %#v", resp.Usage, wantUsage)
	}
	blocks := resp.Message.Blocks
	if len(blocks) != 3 {
		t.Fatalf("blocks = %#v", blocks)
	}
	thinking := blocks[0].(*koine.ThinkingBlock)
	if thinking.Text != "Let me think" || thinking.Signature != "SIG123" {
		t.Errorf("thinking = %#v", thinking)
	}
	if thinking.Raw == nil || thinking.Raw.Provider != Name {
		t.Errorf("thinking raw = %#v", thinking.Raw)
	}
	if text := blocks[1].(*koine.TextBlock); text.Text != "Hello world" {
		t.Errorf("text = %#v", text)
	}
	tool := blocks[2].(*koine.ToolUseBlock)
	if tool.ID != "toolu_1" || string(tool.Input) != `{"city":"SF"}` || tool.Raw == nil {
		t.Errorf("tool = %#v", tool)
	}
}

func TestEncodeRequestWire(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	topK := 5
	temp := 0.5
	req := &koine.LanguageRequest{
		System:      "be brief",
		MaxTokens:   1000,
		Temperature: &temp,
		Thinking:    &koine.Thinking{Effort: koine.ThinkingHigh},
		Tools: []koine.Tool{{
			Name:        "get_weather",
			Description: "weather lookup",
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"city": map[string]any{"type": "string"}},
				"required":             []string{"city"},
				"additionalProperties": false,
			},
		}},
		ToolChoice: &koine.ToolChoice{Mode: koine.ToolChoiceRequired},
		Messages: []koine.Message{
			koine.UserText("hi"),
			{Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.ThinkingBlock{Text: "T", Signature: "S", Raw: &koine.ProviderRaw{Provider: Name, JSON: json.RawMessage(`{"type":"thinking","thinking":"T","signature":"S"}`)}},
				&koine.ToolUseBlock{ID: "toolu_1", Name: "get_weather", Input: json.RawMessage(`{"city":"SF"}`)},
			}},
			koine.ToolResultText("toolu_1", "sunny", false),
			{Role: koine.RoleSystem, Blocks: koine.Blocks{&koine.TextBlock{Text: "terse"}, &koine.TextBlock{Text: "metric"}}},
		},
		ProviderOptions: map[string]any{Name: LanguageOptions{TopK: &topK}},
	}
	stream, err := d.Stream(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	stream.Close()

	var wire struct {
		Model     string  `json:"model"`
		MaxTokens int     `json:"max_tokens"`
		TopK      int     `json:"top_k"`
		Temp      float64 `json:"temperature"`
		System    []struct {
			Text string `json:"text"`
		} `json:"system"`
		Thinking struct {
			Type    string `json:"type"`
			Display string `json:"display"`
		} `json:"thinking"`
		OutputConfig struct {
			Effort string `json:"effort"`
		} `json:"output_config"`
		ToolChoice struct {
			Type string `json:"type"`
		} `json:"tool_choice"`
		Tools []struct {
			Name        string         `json:"name"`
			Description string         `json:"description"`
			InputSchema map[string]any `json:"input_schema"`
		} `json:"tools"`
		Messages []struct {
			Role    string            `json:"role"`
			Content []json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode wire: %v\n%s", err, body)
	}
	if wire.Model != "claude-test" || wire.TopK != 5 || wire.Temp != 0.5 || wire.System[0].Text != "be brief" {
		t.Errorf("basics: %+v", wire)
	}
	if wire.Thinking.Type != "adaptive" || wire.Thinking.Display != "summarized" || wire.OutputConfig.Effort != "high" || wire.MaxTokens != 1000+16384 {
		t.Errorf("thinking: %+v output_config=%+v max_tokens=%d", wire.Thinking, wire.OutputConfig, wire.MaxTokens)
	}
	if wire.ToolChoice.Type != "any" {
		t.Errorf("tool_choice: %+v", wire.ToolChoice)
	}
	tool := wire.Tools[0]
	if tool.Name != "get_weather" || tool.Description != "weather lookup" {
		t.Errorf("tool: %+v", tool)
	}
	if tool.InputSchema["type"] != "object" || tool.InputSchema["additionalProperties"] != false {
		t.Errorf("tool schema: %+v", tool.InputSchema)
	}
	if len(wire.Messages) != 4 {
		t.Fatalf("messages: %d\n%s", len(wire.Messages), body)
	}
	// Same-provider thinking blocks must round-trip verbatim.
	var thinkingWire map[string]any
	if err := json.Unmarshal(wire.Messages[1].Content[0], &thinkingWire); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"type": "thinking", "thinking": "T", "signature": "S"}
	if !reflect.DeepEqual(thinkingWire, want) {
		t.Errorf("thinking resend = %v, want %v", thinkingWire, want)
	}
	// The tool role becomes a user message carrying tool_result blocks.
	if wire.Messages[2].Role != "user" {
		t.Errorf("tool message role = %q", wire.Messages[2].Role)
	}
	var toolResult struct {
		Type      string `json:"type"`
		ToolUseID string `json:"tool_use_id"`
	}
	if err := json.Unmarshal(wire.Messages[2].Content[0], &toolResult); err != nil {
		t.Fatal(err)
	}
	if toolResult.Type != "tool_result" || toolResult.ToolUseID != "toolu_1" {
		t.Errorf("tool_result = %+v", toolResult)
	}
	system := wire.Messages[3]
	var systemText []map[string]any
	for _, c := range system.Content {
		var block map[string]any
		if err := json.Unmarshal(c, &block); err != nil {
			t.Fatal(err)
		}
		systemText = append(systemText, block)
	}
	wantSystem := []map[string]any{{"type": "text", "text": "terse"}, {"type": "text", "text": "metric"}}
	if system.Role != "system" || !reflect.DeepEqual(systemText, wantSystem) {
		t.Errorf("system message = %s %v, want %v", system.Role, systemText, wantSystem)
	}
}

func TestSystemMessageTextOnly(t *testing.T) {
	_, _, err := encodeRequest("claude-test", &koine.LanguageRequest{Messages: []koine.Message{
		koine.UserText("hi"),
		{Role: koine.RoleSystem, Blocks: koine.Blocks{&koine.ImageBlock{MIMEType: "image/png", Data: []byte{1}}}},
	}})
	if err == nil || !strings.Contains(err.Error(), "text only") {
		t.Errorf("want text-only error, got %v", err)
	}
}

func TestOpeningSystemMessagesJoinTheSystemPrompt(t *testing.T) {
	params, _, err := encodeRequest("claude-test", &koine.LanguageRequest{
		System: "sys",
		Messages: []koine.Message{
			koine.SystemText("s1"),
			{Role: koine.RoleSystem, Blocks: koine.Blocks{&koine.TextBlock{Text: "s2a"}, &koine.TextBlock{Text: "s2b"}}},
			koine.UserText("q"),
			koine.SystemText("later"),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var system []string
	for _, b := range params.System {
		system = append(system, b.Text)
	}
	if want := []string{"sys", "s1", "s2a", "s2b"}; !reflect.DeepEqual(system, want) {
		t.Errorf("system = %v, want %v", system, want)
	}
	if len(params.Messages) != 2 || params.Messages[0].Role != anthropic.MessageParamRoleUser || params.Messages[1].Role != anthropic.MessageParamRoleSystem {
		t.Errorf("messages = %+v, want the user message, then the later system message", params.Messages)
	}

	_, _, err = encodeRequest("claude-test", &koine.LanguageRequest{Messages: []koine.Message{
		{Role: koine.RoleSystem, Blocks: koine.Blocks{&koine.ImageBlock{MIMEType: "image/png", Data: []byte{1}}}},
		koine.UserText("hi"),
	}})
	if err == nil || !strings.Contains(err.Error(), "text only") {
		t.Errorf("want text-only error, got %v", err)
	}
}

func TestCacheMarkersWire(t *testing.T) {
	tools := []koine.Tool{{Name: "get_weather"}, {Name: "get_time"}}
	answer := func(text string) koine.Message {
		return koine.Message{Role: koine.RoleAssistant, Blocks: koine.Blocks{&koine.TextBlock{Text: text}}}
	}
	call := func(id string) koine.Message {
		return koine.Message{Role: koine.RoleAssistant, Blocks: koine.Blocks{
			&koine.ThinkingBlock{Text: "T", Signature: "S"},
			&koine.ToolUseBlock{ID: id, Name: "get_weather", Input: json.RawMessage(`{"city":"SF"}`)},
		}}
	}
	cases := []struct {
		name      string
		retention koine.CacheRetention
		system    string
		tools     []koine.Tool
		messages  []koine.Message
		want      []string
	}{
		{
			"tool loop with tools and system", koine.CacheShort, "sys", tools,
			[]koine.Message{koine.UserText("q"), call("t1"), koine.ToolResultText("t1", "sunny", false), call("t2"), koine.ToolResultText("t2", "rainy", false)},
			[]string{"tools[1]", "system[0]", "messages[2][0]", "messages[4][0]"},
		},
		{
			"parallel tool calls", koine.CacheShort, "", nil,
			[]koine.Message{koine.UserText("q"), {Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.ToolUseBlock{ID: "t1", Name: "get_weather", Input: json.RawMessage(`{"city":"SF"}`)},
				&koine.ToolUseBlock{ID: "t2", Name: "get_weather", Input: json.RawMessage(`{"city":"LA"}`)},
			}}, koine.ToolResultText("t1", "sunny", false), koine.ToolResultText("t2", "rainy", false)},
			[]string{"messages[0][0]", "messages[3][0]"},
		},
		{
			"no tools", koine.CacheShort, "sys", nil,
			[]koine.Message{koine.UserText("q1"), answer("a1"), koine.UserText("q2")},
			[]string{"system[0]", "messages[0][0]", "messages[2][0]"},
		},
		{
			"single message", koine.CacheShort, "", tools[:1],
			[]koine.Message{koine.UserText("q")},
			[]string{"tools[0]", "messages[0][0]"},
		},
		{
			"last block thinking", koine.CacheShort, "", nil,
			[]koine.Message{koine.UserText("q"), {Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.TextBlock{Text: "answer"},
				&koine.ThinkingBlock{Text: "T", Signature: "S"},
			}}},
			[]string{"messages[0][0]", "messages[1][0]"},
		},
		{
			"long retention", koine.CacheLong, "sys", tools[:1],
			[]koine.Message{koine.UserText("q")},
			[]string{"tools[0] 1h", "system[0] 1h", "messages[0][0] 1h"},
		},
		{
			"system message last", koine.CacheShort, "sys", nil,
			[]koine.Message{koine.UserText("q1"), answer("a1"), koine.UserText("q2"), koine.SystemText("s2")},
			[]string{"system[0]", "messages[0][0]", "messages[3][0]"},
		},
		{
			"system message after tool result", koine.CacheShort, "", nil,
			[]koine.Message{koine.UserText("q"), call("t1"), koine.ToolResultText("t1", "sunny", false), koine.SystemText("s")},
			[]string{"messages[0][0]", "messages[3][0]"},
		},
		{
			"previous request ended in a system message", koine.CacheShort, "", nil,
			[]koine.Message{koine.UserText("q1"), koine.SystemText("s1"), answer("a1"), koine.UserText("q2")},
			[]string{"messages[1][0]", "messages[3][0]"},
		},
		{
			"opening system messages", koine.CacheShort, "sys", nil,
			[]koine.Message{koine.SystemText("s1"), koine.SystemText("s2"), koine.UserText("q")},
			[]string{"system[0]", "messages[0][0]"},
		},
		{
			"opening system message without System", koine.CacheShort, "", nil,
			[]koine.Message{koine.SystemText("s1"), koine.UserText("q")},
			[]string{"system[0]", "messages[0][0]"},
		},
		{
			"default retention", koine.CacheDefault, "sys", tools,
			[]koine.Message{koine.UserText("q1"), answer("a1"), koine.UserText("q2")},
			nil,
		},
	}
	for _, c := range cases {
		var body json.RawMessage
		server := sseServer(t, &body, streamFixture...)
		d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")
		stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
			System:         c.system,
			Tools:          c.tools,
			Messages:       c.messages,
			CacheRetention: c.retention,
		})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		for stream.Next() {
		}
		stream.Close()

		var wire struct {
			CacheControl json.RawMessage  `json:"cache_control"`
			Tools        []map[string]any `json:"tools"`
			System       []map[string]any `json:"system"`
			Messages     []struct {
				Content []map[string]any `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(body, &wire); err != nil {
			t.Fatalf("%s: decode wire: %v", c.name, err)
		}
		if len(wire.CacheControl) > 0 {
			t.Errorf("%s: top-level cache_control = %s", c.name, wire.CacheControl)
		}
		var got []string
		collect := func(path string, block map[string]any) {
			cc, ok := block["cache_control"].(map[string]any)
			if !ok {
				return
			}
			if ttl, _ := cc["ttl"].(string); ttl != "" {
				path += " " + ttl
			}
			got = append(got, path)
		}
		for i, b := range wire.Tools {
			collect(fmt.Sprintf("tools[%d]", i), b)
		}
		for i, b := range wire.System {
			collect(fmt.Sprintf("system[%d]", i), b)
		}
		for i, m := range wire.Messages {
			for j, b := range m.Content {
				collect(fmt.Sprintf("messages[%d][%d]", i, j), b)
			}
		}
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: markers = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestForeignThinkingDropped(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	req := &koine.LanguageRequest{
		Messages: []koine.Message{
			koine.UserText("hi"),
			{Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.ThinkingBlock{Text: "foreign reasoning"},
				&koine.TextBlock{Text: "answer"},
			}},
			koine.UserText("next"),
		},
	}
	stream, err := d.Stream(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	stream.Close()

	var wire struct {
		Messages []struct {
			Content []struct {
				Type string `json:"type"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatal(err)
	}
	assistant := wire.Messages[1]
	if len(assistant.Content) != 1 || assistant.Content[0].Type != "text" {
		t.Errorf("assistant content = %+v, want text only", assistant.Content)
	}
}

func TestStopReasons(t *testing.T) {
	cases := map[string]koine.StopReason{
		"end_turn":                      koine.StopEndTurn,
		"max_tokens":                    koine.StopMaxTokens,
		"model_context_window_exceeded": koine.StopMaxTokens,
		"refusal":                       koine.StopContentFilter,
		"something_new":                 koine.StopOther,
	}
	for in, want := range cases {
		if got := mapStopReason(anthropic.StopReason(in)); got != want {
			t.Errorf("mapStopReason(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestErrorMapping(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`)
	}))
	defer server.Close()
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Messages: []koine.Message{koine.UserText("hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	kerr, ok := errors.AsType[*koine.Error](stream.Err())
	if !ok {
		t.Fatalf("Err() = %v, want *koine.Error", stream.Err())
	}
	if kerr.Status != http.StatusTooManyRequests || kerr.Provider != Name || !kerr.Retryable() {
		t.Errorf("error = %#v", kerr)
	}
	if kerr.Message != "slow down" {
		t.Errorf("message = %q, want clean provider message", kerr.Message)
	}
}

func TestStructuredOutputWire(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Messages: []koine.Message{koine.UserText("hi")},
		ResponseFormat: &koine.ResponseFormat{
			Schema: map[string]any{"type": "object", "properties": map[string]any{"answer": map[string]any{"type": "string"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	stream.Close()

	var wire struct {
		OutputConfig struct {
			Format struct {
				Type   string         `json:"type"`
				Schema map[string]any `json:"schema"`
			} `json:"format"`
		} `json:"output_config"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatal(err)
	}
	if wire.OutputConfig.Format.Type != "json_schema" || wire.OutputConfig.Format.Schema["type"] != "object" {
		t.Errorf("output_config = %+v", wire.OutputConfig)
	}
}

func TestStructuredOutputRequiresSchema(t *testing.T) {
	d := New(WithAPIKey("test")).LanguageModel("claude-test")
	_, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Messages:       []koine.Message{koine.UserText("hi")},
		ResponseFormat: &koine.ResponseFormat{},
	})
	if err == nil || !strings.Contains(err.Error(), "requires a schema") {
		t.Errorf("err = %v", err)
	}
}

func TestToolResultJSONWire(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Messages: []koine.Message{
			koine.UserText("hi"),
			{Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.ToolUseBlock{ID: "toolu_1", Name: "get_weather", Input: json.RawMessage(`{}`)},
			}},
			koine.ToolResultJSON("toolu_1", json.RawMessage(`{"temp":22}`), false),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	stream.Close()

	var wire struct {
		Messages []struct {
			Content []struct {
				Type    string `json:"type"`
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatal(err)
	}
	tr := wire.Messages[2].Content[0]
	if tr.Type != "tool_result" || len(tr.Content) != 1 || tr.Content[0].Text != `{"temp":22}` {
		t.Errorf("tool_result = %+v", tr)
	}
}

func TestThinkingWire(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")

	if _, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Thinking: &koine.Thinking{Effort: koine.ThinkingNone, BudgetTokens: 100},
		Messages: []koine.Message{koine.UserText("hi")},
	}); err == nil {
		t.Fatal("ThinkingNone with BudgetTokens: want error")
	}

	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		MaxTokens: 100,
		Thinking:  &koine.Thinking{Effort: koine.ThinkingNone},
		Messages:  []koine.Message{koine.UserText("hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	stream.Close()

	var wire struct {
		Thinking struct {
			Type string `json:"type"`
		} `json:"thinking"`
		MaxTokens int `json:"max_tokens"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode wire: %v\n%s", err, body)
	}
	if wire.Thinking.Type != "disabled" || wire.MaxTokens != 100 {
		t.Errorf("wire: %+v", wire)
	}
}

func TestThinkingMappingWire(t *testing.T) {
	high := koine.Thinking{Effort: koine.ThinkingHigh}
	adaptive := anthropic.ThinkingConfigParamUnion{OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{Display: anthropic.ThinkingConfigAdaptiveDisplayOmitted}}
	betweenTools := anthropic.ThinkingConfigParamUnion{OfBetweenTools: &anthropic.ThinkingConfigBetweenToolsParam{}}
	enabled := anthropic.ThinkingConfigParamOfEnabled(8000)
	cases := []struct {
		name          string
		maxTokens     int
		thinking      koine.Thinking
		opts          LanguageOptions
		format        *koine.ResponseFormat
		wantThinking  string
		wantOutput    string
		wantMaxTokens int
	}{
		{"effort maps to adaptive thinking", 0, high, LanguageOptions{}, nil, `{"type":"adaptive","display":"summarized"}`, `{"effort":"high"}`, defaultMaxTokens + 16384},
		{"minimal rounds up to low", 50000, koine.Thinking{Effort: koine.ThinkingMinimal}, LanguageOptions{}, nil, `{"type":"adaptive","display":"summarized"}`, `{"effort":"low"}`, 50000},
		{"max stays max", 50000, koine.Thinking{Effort: koine.ThinkingMax}, LanguageOptions{}, nil, `{"type":"adaptive","display":"summarized"}`, `{"effort":"max"}`, 50000},
		{"native effort wins", 50000, high, LanguageOptions{Effort: anthropic.OutputConfigEffortLow}, nil, `{"type":"adaptive","display":"summarized"}`, `{"effort":"low"}`, 50000},
		{"budget maps to manual thinking", 0, koine.Thinking{BudgetTokens: 8000}, LanguageOptions{}, nil, `{"type":"enabled","budget_tokens":8000,"display":"summarized"}`, ``, defaultMaxTokens + 8000},
		{"budget wins over effort", 0, koine.Thinking{Effort: koine.ThinkingLow, BudgetTokens: 8000}, LanguageOptions{}, nil, `{"type":"enabled","budget_tokens":8000,"display":"summarized"}`, ``, defaultMaxTokens + 8000},
		{"override replaces normalized thinking", 100, high, LanguageOptions{Thinking: &adaptive, Effort: anthropic.OutputConfigEffortXhigh}, nil, `{"type":"adaptive","display":"omitted"}`, `{"effort":"xhigh"}`, 100},
		{"effort merges with format", 100, high, LanguageOptions{Thinking: &adaptive, Effort: anthropic.OutputConfigEffortLow}, &koine.ResponseFormat{Schema: map[string]any{"type": "object"}}, `{"type":"adaptive","display":"omitted"}`, `{"effort":"low","format":{"schema":{"type":"object"},"type":"json_schema"}}`, 100},
		{"between tools", 100, high, LanguageOptions{Thinking: &betweenTools}, nil, `{"type":"between_tools"}`, ``, 100},
		{"override budget still raises max tokens", 0, high, LanguageOptions{Thinking: &enabled}, nil, `{"budget_tokens":8000,"type":"enabled"}`, ``, defaultMaxTokens + 8000},
	}
	for _, c := range cases {
		var body json.RawMessage
		server := sseServer(t, &body, streamFixture...)
		d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")
		stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
			MaxTokens:       c.maxTokens,
			Thinking:        &c.thinking,
			ResponseFormat:  c.format,
			Messages:        []koine.Message{koine.UserText("hi")},
			ProviderOptions: map[string]any{Name: c.opts},
		})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		for stream.Next() {
		}
		stream.Close()

		var wire struct {
			Thinking     json.RawMessage `json:"thinking"`
			OutputConfig json.RawMessage `json:"output_config"`
			MaxTokens    int             `json:"max_tokens"`
		}
		if err := json.Unmarshal(body, &wire); err != nil {
			t.Fatalf("%s: decode wire: %v", c.name, err)
		}
		if !jsonEqual(wire.Thinking, c.wantThinking) || !jsonEqual(wire.OutputConfig, c.wantOutput) || wire.MaxTokens != c.wantMaxTokens {
			t.Errorf("%s: thinking = %s, output_config = %s, max_tokens = %d", c.name, wire.Thinking, wire.OutputConfig, wire.MaxTokens)
		}
	}
}

func sseCaptureServer(t *testing.T, body *json.RawMessage, header *http.Header) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(body); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		*header = r.Header.Clone()
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range streamFixture {
			fmt.Fprint(w, e)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func TestPrefixMismatchBehaviorWire(t *testing.T) {
	drop := anthropic.BetaThinkingPrefixMismatchBehaviorDropBlock
	high := &koine.Thinking{Effort: koine.ThinkingHigh}
	omitted := anthropic.ThinkingConfigParamUnion{OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{Display: anthropic.ThinkingConfigAdaptiveDisplayOmitted}}
	cases := []struct {
		name     string
		thinking *koine.Thinking
		opts     LanguageOptions
		want     bool
	}{
		{"adaptive thinking from an effort", high, LanguageOptions{PrefixMismatchBehavior: drop}, true},
		{"enabled thinking from a budget", &koine.Thinking{BudgetTokens: 8000}, LanguageOptions{PrefixMismatchBehavior: drop}, true},
		{"native adaptive thinking", high, LanguageOptions{Thinking: &omitted, PrefixMismatchBehavior: drop}, true},
		{"disabled thinking", &koine.Thinking{Effort: koine.ThinkingNone}, LanguageOptions{PrefixMismatchBehavior: drop}, false},
		{"no thinking configuration", nil, LanguageOptions{PrefixMismatchBehavior: drop}, false},
		{"unset", high, LanguageOptions{}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var body json.RawMessage
			var header http.Header
			server := sseCaptureServer(t, &body, &header)
			d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")
			stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
				Thinking:        c.thinking,
				Messages:        []koine.Message{koine.UserText("hi")},
				ProviderOptions: map[string]any{Name: c.opts},
			})
			if err != nil {
				t.Fatal(err)
			}
			for stream.Next() {
			}
			if err := stream.Err(); err != nil {
				t.Fatalf("stream: %v", err)
			}
			stream.Close()

			var wire struct {
				Thinking struct {
					BlockBinding json.RawMessage `json:"block_binding"`
				} `json:"thinking"`
			}
			if err := json.Unmarshal(body, &wire); err != nil {
				t.Fatalf("decode wire: %v", err)
			}
			beta := slices.Contains(header.Values("Anthropic-Beta"), string(anthropic.AnthropicBetaThinkingBindingControls2026_08_01))
			if c.want {
				if !jsonEqual(wire.Thinking.BlockBinding, `{"prefix_mismatch_behavior":"drop_block"}`) || !beta {
					t.Errorf("block_binding = %s, beta header = %v; want drop_block with the beta header", wire.Thinking.BlockBinding, header.Values("Anthropic-Beta"))
				}
			} else if len(wire.Thinking.BlockBinding) > 0 || beta {
				t.Errorf("block_binding = %s, beta header = %v; want neither", wire.Thinking.BlockBinding, header.Values("Anthropic-Beta"))
			}
		})
	}
}

func TestExtraBodyAndHeadersWire(t *testing.T) {
	var body json.RawMessage
	var header http.Header
	server := sseCaptureServer(t, &body, &header)
	d := New(WithAPIKey("test"), WithBaseURL(server.URL)).LanguageModel("claude-test")
	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		MaxTokens: 100,
		Thinking:  &koine.Thinking{BudgetTokens: 2000},
		Messages:  []koine.Message{koine.UserText("hi")},
		ProviderOptions: map[string]any{Name: LanguageOptions{
			PrefixMismatchBehavior: anthropic.BetaThinkingPrefixMismatchBehaviorDropBlock,
			ExtraBody: map[string]any{
				"max_tokens":       7,
				"metadata.user_id": "u1",
				"thinking.block_binding.prefix_mismatch_behavior": "error",
			},
			ExtraHeaders: map[string]string{"X-Extra": "1", "anthropic-beta": "other-2026-01-01"},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream: %v", err)
	}
	stream.Close()

	var wire struct {
		MaxTokens int `json:"max_tokens"`
		Metadata  struct {
			UserID string `json:"user_id"`
		} `json:"metadata"`
		Thinking struct {
			BudgetTokens int             `json:"budget_tokens"`
			BlockBinding json.RawMessage `json:"block_binding"`
		} `json:"thinking"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode wire: %v", err)
	}
	if wire.MaxTokens != 7 {
		t.Errorf("max_tokens = %d, want the ExtraBody value over koine's", wire.MaxTokens)
	}
	if wire.Metadata.UserID != "u1" {
		t.Errorf("metadata = %+v, want the dotted key nested", wire.Metadata)
	}
	if wire.Thinking.BudgetTokens != 2000 || !jsonEqual(wire.Thinking.BlockBinding, `{"prefix_mismatch_behavior":"drop_block"}`) {
		t.Errorf("thinking = %+v, want PrefixMismatchBehavior over the ExtraBody entry", wire.Thinking)
	}
	if header.Get("X-Extra") != "1" {
		t.Errorf("X-Extra = %q", header.Get("X-Extra"))
	}
	if betas := header.Values("Anthropic-Beta"); !slices.Contains(betas, "other-2026-01-01") || !slices.Contains(betas, string(anthropic.AnthropicBetaThinkingBindingControls2026_08_01)) {
		t.Errorf("anthropic-beta = %v, want both betas", betas)
	}
}

func jsonEqual(got json.RawMessage, want string) bool {
	if len(got) == 0 || want == "" {
		return len(got) == 0 && want == ""
	}
	var g, w any
	return json.Unmarshal(got, &g) == nil && json.Unmarshal([]byte(want), &w) == nil && reflect.DeepEqual(g, w)
}
