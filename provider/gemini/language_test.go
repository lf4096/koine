package gemini

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	"google.golang.org/genai"

	"github.com/lf4096/koine"
)

func sseServer(t *testing.T, capture *json.RawMessage, chunks ...string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body json.RawMessage
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		*capture = body
		w.Header().Set("Content-Type", "text/event-stream")
		for _, c := range chunks {
			fmt.Fprintf(w, "data: %s\r\n\r\n", c)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func newTestModel(t *testing.T, serverURL string) *LanguageModel {
	t.Helper()
	p, err := New(context.Background(), WithAPIKey("test"), WithBaseURL(serverURL))
	if err != nil {
		t.Fatal(err)
	}
	return p.LanguageModel("gemini-test")
}

// "c2ln" is base64("sig"): ThoughtSignature is []byte and travels base64 in JSON.
var streamFixture = []string{
	`{"candidates":[{"content":{"role":"model","parts":[{"text":"pondering","thought":true}]},"index":0}],"modelVersion":"gemini-test"}`,
	`{"candidates":[{"content":{"role":"model","parts":[{"text":" deeply","thought":true,"thoughtSignature":"c2ln"}]},"index":0}]}`,
	`{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]},"index":0}]}`,
	`{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"SF"}}}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":4,"thoughtsTokenCount":6,"cachedContentTokenCount":1}}`,
}

func TestStreamEventsAndResponse(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := newTestModel(t, server.URL)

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
		koine.EventThinkingDelta, koine.EventThinkingDelta,
		koine.EventTextDelta,
		koine.EventToolCallStart, koine.EventToolCallEnd,
		koine.EventUsage, koine.EventStop,
	}
	var gotTypes []koine.EventType
	for _, e := range events {
		gotTypes = append(gotTypes, e.Type)
	}
	if !reflect.DeepEqual(gotTypes, wantTypes) {
		t.Fatalf("event types = %v, want %v", gotTypes, wantTypes)
	}
	end := events[4]
	if !strings.HasPrefix(end.ToolCall.ID, "koine_") || end.ToolCall.Name != "get_weather" || string(end.ToolCall.Input) != `{"city":"SF"}` {
		t.Errorf("tool_call_end = %#v", end.ToolCall)
	}
	if events[6].StopReason != koine.StopToolUse {
		t.Errorf("stop = %q", events[6].StopReason)
	}

	resp := stream.Response()
	if resp == nil {
		t.Fatal("nil response")
	}
	wantUsage := koine.Usage{InputTokens: 6, OutputTokens: 10, CacheReadTokens: 1, ReasoningTokens: 6}
	if resp.Usage != wantUsage {
		t.Errorf("usage = %#v", resp.Usage)
	}
	if resp.Model != "gemini-test" || resp.Provider != Name {
		t.Errorf("meta = %#v", resp)
	}
	blocks := resp.Message.Blocks
	if len(blocks) != 3 {
		t.Fatalf("blocks = %#v", blocks)
	}
	thinking := blocks[0].(*koine.ThinkingBlock)
	if thinking.Text != "pondering deeply" || thinking.Signature != "c2ln" {
		t.Errorf("thinking = %#v", thinking)
	}
	if thinking.Raw == nil || !strings.Contains(string(thinking.Raw.JSON), `"thoughtSignature":"c2ln"`) {
		t.Errorf("thinking raw = %#v", thinking.Raw)
	}
	if tx := blocks[1].(*koine.TextBlock); tx.Text != "Hello" {
		t.Errorf("text = %#v", tx)
	}
	tool := blocks[2].(*koine.ToolUseBlock)
	if tool.ID != end.ToolCall.ID || tool.Raw == nil {
		t.Errorf("tool = %#v", tool)
	}
}

func TestSyntheticToolCallIDsAreUniqueAcrossResponses(t *testing.T) {
	var ids []string
	for range 2 {
		server := sseServer(t, new(json.RawMessage), streamFixture...)
		resp, err := newTestModel(t, server.URL).Complete(context.Background(), &koine.LanguageRequest{Messages: []koine.Message{koine.UserText("hi")}})
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, resp.Message.ToolUses()[0].ID)
	}
	valid := regexp.MustCompile(`^koine_[A-Za-z0-9_-]+$`)
	if ids[0] == ids[1] || !valid.MatchString(ids[0]) || !valid.MatchString(ids[1]) {
		t.Errorf("synthetic ids = %q, want two different ids of letters, digits, _ and -", ids)
	}
}

func TestEncodeRequestWire(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := newTestModel(t, server.URL)

	req := &koine.LanguageRequest{
		System:    "be brief",
		MaxTokens: 800,
		Thinking:  &koine.Thinking{BudgetTokens: 2048},
		Tools: []koine.Tool{{
			Name:        "get_weather",
			Description: "weather lookup",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
			},
		}},
		ToolChoice: &koine.ToolChoice{Mode: koine.ToolChoiceTool, Name: "get_weather"},
		Messages: []koine.Message{
			koine.UserText("hi"),
			{Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.ToolUseBlock{ID: "koine_A1", Name: "get_weather", Input: json.RawMessage(`{"city":"SF"}`)},
			}},
			koine.ToolResultText("koine_A1", "sunny", false),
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
		SystemInstruction struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"systemInstruction"`
		GenerationConfig struct {
			MaxOutputTokens int `json:"maxOutputTokens"`
			ThinkingConfig  struct {
				IncludeThoughts bool `json:"includeThoughts"`
				ThinkingBudget  int  `json:"thinkingBudget"`
			} `json:"thinkingConfig"`
		} `json:"generationConfig"`
		Tools []struct {
			FunctionDeclarations []struct {
				Name                 string         `json:"name"`
				ParametersJsonSchema map[string]any `json:"parametersJsonSchema"`
			} `json:"functionDeclarations"`
		} `json:"tools"`
		ToolConfig struct {
			FunctionCallingConfig struct {
				Mode                 string   `json:"mode"`
				AllowedFunctionNames []string `json:"allowedFunctionNames"`
			} `json:"functionCallingConfig"`
		} `json:"toolConfig"`
		Contents []struct {
			Role  string `json:"role"`
			Parts []struct {
				Text         string `json:"text"`
				FunctionCall *struct {
					ID   string         `json:"id"`
					Name string         `json:"name"`
					Args map[string]any `json:"args"`
				} `json:"functionCall"`
				FunctionResponse *struct {
					ID       string         `json:"id"`
					Name     string         `json:"name"`
					Response map[string]any `json:"response"`
				} `json:"functionResponse"`
			} `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode wire: %v\n%s", err, body)
	}
	if wire.SystemInstruction.Parts[0].Text != "be brief" {
		t.Errorf("system: %+v", wire.SystemInstruction)
	}
	gc := wire.GenerationConfig
	if gc.MaxOutputTokens != 800 || !gc.ThinkingConfig.IncludeThoughts || gc.ThinkingConfig.ThinkingBudget != 2048 {
		t.Errorf("generationConfig: %+v", gc)
	}
	fd := wire.Tools[0].FunctionDeclarations[0]
	if fd.Name != "get_weather" || fd.ParametersJsonSchema["type"] != "object" {
		t.Errorf("function declaration: %+v", fd)
	}
	fcc := wire.ToolConfig.FunctionCallingConfig
	if fcc.Mode != "ANY" || !reflect.DeepEqual(fcc.AllowedFunctionNames, []string{"get_weather"}) {
		t.Errorf("toolConfig: %+v", fcc)
	}
	if len(wire.Contents) != 3 {
		t.Fatalf("contents: %d\n%s", len(wire.Contents), body)
	}
	model := wire.Contents[1]
	if model.Role != "model" || model.Parts[0].FunctionCall == nil {
		t.Fatalf("model turn: %+v", model)
	}
	// Synthetic ids never reach the wire.
	if model.Parts[0].FunctionCall.ID != "" || model.Parts[0].FunctionCall.Args["city"] != "SF" {
		t.Errorf("functionCall: %+v", model.Parts[0].FunctionCall)
	}
	toolTurn := wire.Contents[2]
	fr := toolTurn.Parts[0].FunctionResponse
	if toolTurn.Role != "user" || fr == nil || fr.ID != "" || fr.Name != "get_weather" || fr.Response["output"] != "sunny" {
		t.Errorf("functionResponse: %+v", fr)
	}
}

func TestSystemMessageRejected(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := newTestModel(t, server.URL)
	if d.Capabilities().SystemMessages {
		t.Error("Capabilities().SystemMessages = true")
	}
	_, err := d.Stream(context.Background(), &koine.LanguageRequest{Messages: []koine.Message{
		koine.UserText("hi"),
		koine.SystemText("terse"),
	}})
	if err == nil || !strings.Contains(err.Error(), "system messages are not supported") {
		t.Errorf("want unsupported error, got %v", err)
	}
	if body != nil {
		t.Errorf("request sent: %s", body)
	}
}

func TestOpeningSystemMessagesJoinTheSystemInstruction(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := newTestModel(t, server.URL)
	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		System:   "be brief",
		Messages: []koine.Message{koine.SystemText("terse"), koine.UserText("hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	for stream.Next() {
	}
	stream.Close()
	var wire struct {
		SystemInstruction struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"systemInstruction"`
		Contents []struct {
			Role string `json:"role"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode wire: %v", err)
	}
	var system []string
	for _, p := range wire.SystemInstruction.Parts {
		system = append(system, p.Text)
	}
	if want := []string{"be brief", "terse"}; !reflect.DeepEqual(system, want) {
		t.Errorf("system instruction = %v, want %v", system, want)
	}
	if len(wire.Contents) != 1 || wire.Contents[0].Role != "user" {
		t.Errorf("contents = %+v, want the user turn only", wire.Contents)
	}

	body = nil
	_, err = d.Stream(context.Background(), &koine.LanguageRequest{Messages: []koine.Message{
		{Role: koine.RoleSystem, Blocks: koine.Blocks{&koine.ImageBlock{MIMEType: "image/png", Data: []byte{1}}}},
		koine.UserText("hi"),
	}})
	if err == nil || !strings.Contains(err.Error(), "text only") {
		t.Errorf("want text-only error, got %v", err)
	}
	if body != nil {
		t.Errorf("request sent: %s", body)
	}
}

func TestThinkingRawRoundTrip(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := newTestModel(t, server.URL)

	rawJSON := `{"text":"pondering","thought":true,"thoughtSignature":"c2ln"}`
	req := &koine.LanguageRequest{
		Messages: []koine.Message{
			koine.UserText("hi"),
			{Role: koine.RoleAssistant, Blocks: koine.Blocks{
				&koine.ThinkingBlock{Text: "pondering", Signature: "c2ln", Raw: &koine.ProviderRaw{Provider: Name, Model: "gemini-test", JSON: json.RawMessage(rawJSON)}},
				&koine.TextBlock{Text: "Hello"},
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
		Contents []struct {
			Parts []map[string]any `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatal(err)
	}
	parts := wire.Contents[1].Parts
	if len(parts) != 2 {
		t.Fatalf("model parts: %+v", parts)
	}
	if parts[0]["thought"] != true || parts[0]["thoughtSignature"] != "c2ln" {
		t.Errorf("thought part resend = %+v", parts[0])
	}
}

func TestRawPartsReplayOnlyToTheModelThatMadeThem(t *testing.T) {
	fixture := slices.Clone(streamFixture)
	fixture[0] = strings.Replace(fixture[0], `"modelVersion":"gemini-test"`, `"modelVersion":"gemini-test-001"`, 1)
	server := sseServer(t, new(json.RawMessage), fixture...)
	resp, err := newTestModel(t, server.URL).Complete(context.Background(), &koine.LanguageRequest{Messages: []koine.Message{koine.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	stamped := 0
	for _, b := range resp.Message.Blocks {
		var raw *koine.ProviderRaw
		switch blk := b.(type) {
		case *koine.ThinkingBlock:
			raw = blk.Raw
		case *koine.ToolUseBlock:
			raw = blk.Raw
		default:
			continue
		}
		if raw == nil || raw.Model != "gemini-test" {
			t.Errorf("%T raw = %+v, want the model the request went to", b, raw)
			continue
		}
		stamped++
	}
	if stamped < 2 {
		t.Errorf("stamped raw blocks = %d, want the thinking and the tool call", stamped)
	}

	skip := base64.StdEncoding.EncodeToString([]byte("skip_thought_signature_validator"))
	cases := []struct {
		name  string
		model string
		want  []string
	}{
		{"same model", "gemini-test", []string{"thought c2ln", "call c2ln"}},
		{"another model", "gemini-other", []string{"call " + skip}},
		{"no model recorded", "", []string{"call " + skip}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var body json.RawMessage
			server := sseServer(t, &body, streamFixture...)
			raw := func(rawJSON string) *koine.ProviderRaw {
				return &koine.ProviderRaw{Provider: Name, Model: tc.model, JSON: json.RawMessage(rawJSON)}
			}
			req := &koine.LanguageRequest{Messages: []koine.Message{
				koine.UserText("weather?"),
				{Role: koine.RoleAssistant, Blocks: koine.Blocks{
					&koine.ThinkingBlock{Text: "T", Raw: raw(`{"text":"T","thought":true,"thoughtSignature":"c2ln"}`)},
					&koine.ToolUseBlock{ID: "call_1", Name: "get_weather", Input: json.RawMessage(`{"city":"SF"}`), Raw: raw(`{"functionCall":{"id":"call_1","name":"get_weather","args":{"city":"SF"}},"thoughtSignature":"c2ln"}`)},
				}},
				koine.ToolResultText("call_1", "sunny", false),
			}}
			if _, err := newTestModel(t, server.URL).Complete(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			var wire struct {
				Contents []struct {
					Parts []map[string]any `json:"parts"`
				} `json:"contents"`
			}
			if err := json.Unmarshal(body, &wire); err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, part := range wire.Contents[1].Parts {
				kind := "call"
				if part["thought"] == true {
					kind = "thought"
				}
				got = append(got, fmt.Sprintf("%s %v", kind, part["thoughtSignature"]))
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("model parts = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestFirstToolCallCarriesSignature(t *testing.T) {
	skip := base64.StdEncoding.EncodeToString([]byte("skip_thought_signature_validator"))
	native := func(id, rawJSON string) *koine.ToolUseBlock {
		return &koine.ToolUseBlock{ID: id, Name: "get_weather", Raw: &koine.ProviderRaw{Provider: Name, Model: "gemini-test", JSON: json.RawMessage(rawJSON)}}
	}
	foreign := func(id string) *koine.ToolUseBlock {
		return &koine.ToolUseBlock{ID: id, Name: "get_weather", Input: json.RawMessage(`{"city":"SF"}`), Raw: &koine.ProviderRaw{Provider: "openai", JSON: json.RawMessage(`{}`)}}
	}
	cases := []struct {
		name   string
		blocks koine.Blocks
		want   []any
	}{
		{"foreign call", koine.Blocks{foreign("a")}, []any{skip}},
		{"foreign call after text", koine.Blocks{&koine.TextBlock{Text: "Checking."}, foreign("a")}, []any{nil, skip}},
		{"foreign parallel calls", koine.Blocks{foreign("a"), foreign("b")}, []any{skip, nil}},
		{"native call", koine.Blocks{
			native("a", `{"functionCall":{"name":"get_weather"},"thoughtSignature":"c2ln"}`),
		}, []any{"c2ln"}},
		{"native parallel calls", koine.Blocks{
			native("a", `{"functionCall":{"name":"get_weather"},"thoughtSignature":"c2ln"}`),
			native("b", `{"functionCall":{"name":"get_weather"}}`),
		}, []any{"c2ln", nil}},
		{"native call without a signature", koine.Blocks{
			native("a", `{"functionCall":{"name":"get_weather"}}`),
		}, []any{skip}},
		{"foreign call after a native one", koine.Blocks{
			native("a", `{"functionCall":{"name":"get_weather"}}`), foreign("b"),
		}, []any{skip, nil}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var body json.RawMessage
			server := sseServer(t, &body, streamFixture...)
			results := koine.Message{Role: koine.RoleTool}
			for _, b := range tc.blocks {
				if call, ok := b.(*koine.ToolUseBlock); ok {
					results.Blocks = append(results.Blocks, koine.ToolResultText(call.ID, "sunny", false).Blocks...)
				}
			}
			req := &koine.LanguageRequest{Messages: []koine.Message{koine.UserText("weather?"), {Role: koine.RoleAssistant, Blocks: tc.blocks}, results}}
			if _, err := newTestModel(t, server.URL).Complete(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			var wire struct {
				Contents []struct {
					Parts []map[string]any `json:"parts"`
				} `json:"contents"`
			}
			if err := json.Unmarshal(body, &wire); err != nil {
				t.Fatal(err)
			}
			var got []any
			for _, part := range wire.Contents[1].Parts {
				got = append(got, part["thoughtSignature"])
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("model part signatures = %v, want %v", got, tc.want)
			}
			for _, part := range wire.Contents[2].Parts {
				if part["thoughtSignature"] != nil {
					t.Errorf("tool result part = %+v, want no signature", part)
				}
			}
		})
	}
}

func TestImageSignatureRoundTrip(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, `{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"iVBO"},"thoughtSignature":"c2ln"}]},"finishReason":"STOP","index":0}]}`)
	d := newTestModel(t, server.URL)

	req := &koine.LanguageRequest{Messages: []koine.Message{koine.UserText("draw")}}
	resp, err := d.Complete(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	img, ok := resp.Message.Blocks[0].(*koine.ImageBlock)
	if !ok || !reflect.DeepEqual(img.Data, []byte{0x89, 'P', 'N'}) || img.Raw == nil {
		t.Fatalf("image block = %#v", resp.Message.Blocks[0])
	}
	if raw := string(img.Raw.JSON); !strings.Contains(raw, `"thoughtSignature":"c2ln"`) || strings.Contains(raw, "iVBO") {
		t.Errorf("raw = %s, want the signature without the image bytes", raw)
	}

	req.Messages = append(req.Messages, resp.Message, koine.UserText("make it blue"))
	if _, err := d.Complete(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var wire struct {
		Contents []struct {
			Parts []map[string]any `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatal(err)
	}
	part := wire.Contents[1].Parts[0]
	inline, _ := part["inlineData"].(map[string]any)
	if part["thoughtSignature"] != "c2ln" || inline["data"] != "iVBO" || inline["mimeType"] != "image/png" {
		t.Errorf("image part resend = %+v", part)
	}
}

func TestToolResultWithoutMatchingCall(t *testing.T) {
	var body json.RawMessage
	server := sseServer(t, &body, streamFixture...)
	d := newTestModel(t, server.URL)

	_, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Messages: []koine.Message{koine.ToolResultText("orphan", "x", false)},
	})
	if err == nil || !strings.Contains(err.Error(), "no matching tool call") {
		t.Errorf("want missing tool call error, got %v", err)
	}
}

func TestErrorMapping(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"code":400,"message":"invalid argument","status":"INVALID_ARGUMENT"}}`)
	}))
	defer server.Close()
	d := newTestModel(t, server.URL)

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
	if kerr.Status != http.StatusBadRequest || kerr.Code != "INVALID_ARGUMENT" || kerr.Retryable() {
		t.Errorf("error = %#v", kerr)
	}
	if kerr.Message != "invalid argument" {
		t.Errorf("message = %q, want clean provider message", kerr.Message)
	}
}

func TestThinkingWire(t *testing.T) {
	budget := int32(128)
	cases := []struct {
		name     string
		thinking *koine.Thinking
		opts     map[string]any
		want     string
	}{
		{"effort maps to level", &koine.Thinking{Effort: koine.ThinkingHigh}, nil,
			`{"includeThoughts":true,"thinkingLevel":"HIGH"}`},
		{"none disables", &koine.Thinking{Effort: koine.ThinkingNone}, nil,
			`{"thinkingBudget":0}`},
		{"budget wins over effort", &koine.Thinking{Effort: koine.ThinkingHigh, BudgetTokens: 2048}, nil,
			`{"includeThoughts":true,"thinkingBudget":2048}`},
		{"provider options override", &koine.Thinking{Effort: koine.ThinkingHigh},
			map[string]any{Name: LanguageOptions{ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: &budget}}},
			`{"thinkingBudget":128}`},
	}
	for _, c := range cases {
		var body json.RawMessage
		server := sseServer(t, &body, streamFixture...)
		d := newTestModel(t, server.URL)
		stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
			Thinking:        c.thinking,
			ProviderOptions: c.opts,
			Messages:        []koine.Message{koine.UserText("hi")},
		})
		if err != nil {
			t.Fatal(err)
		}
		for stream.Next() {
		}
		stream.Close()

		var wire struct {
			GenerationConfig struct {
				ThinkingConfig json.RawMessage `json:"thinkingConfig"`
			} `json:"generationConfig"`
		}
		if err := json.Unmarshal(body, &wire); err != nil {
			t.Fatalf("%s: decode wire: %v\n%s", c.name, err, body)
		}
		if string(wire.GenerationConfig.ThinkingConfig) != c.want {
			t.Errorf("%s: thinkingConfig = %s, want %s", c.name, wire.GenerationConfig.ThinkingConfig, c.want)
		}
	}

	server := sseServer(t, new(json.RawMessage), streamFixture...)
	d := newTestModel(t, server.URL)
	if _, err := d.Stream(context.Background(), &koine.LanguageRequest{
		Thinking: &koine.Thinking{Effort: koine.ThinkingNone, BudgetTokens: 100},
		Messages: []koine.Message{koine.UserText("hi")},
	}); err == nil {
		t.Fatal("ThinkingNone with BudgetTokens: want error")
	}
}

func TestExtraBodyAndHeadersWire(t *testing.T) {
	var body json.RawMessage
	var header http.Header
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		header = r.Header.Clone()
		w.Header().Set("Content-Type", "text/event-stream")
		for _, c := range streamFixture {
			fmt.Fprintf(w, "data: %s\r\n\r\n", c)
		}
	}))
	t.Cleanup(server.Close)
	d := newTestModel(t, server.URL)
	stream, err := d.Stream(context.Background(), &koine.LanguageRequest{
		MaxTokens: 100,
		Thinking:  &koine.Thinking{Effort: koine.ThinkingHigh},
		Messages:  []koine.Message{koine.UserText("hi")},
		ProviderOptions: map[string]any{Name: LanguageOptions{
			ExtraBody: map[string]any{
				"generationConfig":      map[string]any{"maxOutputTokens": 7, "temperature": 0.5},
				"generationConfig.topK": 3,
			},
			ExtraHeaders: map[string]string{"X-Extra": "1", "X-Goog-Api-Key": "other"},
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
		GenerationConfig struct {
			MaxOutputTokens int             `json:"maxOutputTokens"`
			Temperature     float64         `json:"temperature"`
			TopK            *int            `json:"topK"`
			ThinkingConfig  json.RawMessage `json:"thinkingConfig"`
		} `json:"generationConfig"`
		DottedTopK int `json:"generationConfig.topK"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode wire: %v\n%s", err, body)
	}
	g := wire.GenerationConfig
	if g.MaxOutputTokens != 7 || g.Temperature != 0.5 || len(g.ThinkingConfig) == 0 {
		t.Errorf("generationConfig = %s; want the ExtraBody map merged into koine's, its values winning", body)
	}
	if g.TopK != nil || wire.DottedTopK != 3 {
		t.Errorf("body = %s; want the dotted key as a top-level field of its own", body)
	}
	if header.Get("X-Extra") != "1" || header.Get("X-Goog-Api-Key") != "test" {
		t.Errorf("X-Extra = %q, x-goog-api-key = %q; want the extra header and the client's API key", header.Get("X-Extra"), header.Get("X-Goog-Api-Key"))
	}
}

func TestRetry(t *testing.T) {
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		if requests%2 == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"error":{"code":503,"message":"busy","status":"UNAVAILABLE"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]},\"finishReason\":\"STOP\",\"index\":0}]}\r\n\r\n")
	}))
	defer server.Close()
	zero := 0.0
	for _, retry := range []bool{false, true} {
		requests = 0
		opts := []Option{WithAPIKey("test"), WithBaseURL(server.URL)}
		if retry {
			opts = append(opts, WithRetry(genai.HTTPRetryOptions{Attempts: new(int32(2)), InitialDelay: &zero, Jitter: &zero}))
		}
		p, err := New(context.Background(), opts...)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := p.LanguageModel("gemini-test").Complete(context.Background(), &koine.LanguageRequest{Messages: []koine.Message{koine.UserText("hi")}})
		if retry && (err != nil || resp.Message.Text() != "Hi" || requests != 2) {
			t.Errorf("with retry: err = %v, requests = %d", err, requests)
		}
		if !retry && (err == nil || requests != 1) {
			t.Errorf("without retry: err = %v, requests = %d", err, requests)
		}
	}
}

func TestStreamCutShort(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, buf, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		defer conn.Close()
		chunk := "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hel\"}]},\"index\":0}]}\r\n\r\n"
		fmt.Fprintf(buf, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n", len(chunk), chunk)
		buf.Flush()
	}))
	defer server.Close()

	_, err := newTestModel(t, server.URL).Complete(context.Background(), &koine.LanguageRequest{Messages: []koine.Message{koine.UserText("hi")}})
	if err == nil {
		t.Fatal("stream cut short: want error, got a response")
	}
}
