package sandbox

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
)

func TestDockerMultiInstanceContainerNaming(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	b := NewDockerBackend(DockerConfig{
		WorkspaceRoot: root,
		AuditRoot:     root,
		TaskNetPrefix: "artex-balanced-task-",
		EgressNet:     "artex-balanced-egress-net",
	})

	var mu sync.Mutex
	created := map[string]map[string]any{}

	fake := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "GET /networks/artex-balanced-task-2", "GET /networks/artex-balanced-egress-net":
			http.NotFound(w, r)
		case "POST /networks/create":
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"Id":"net-1"}`))
		case "GET /networks":
			_, _ = w.Write([]byte(`[{"Name":"artex-balanced-egress-net","Driver":"bridge","IPAM":{"Config":[{"Subnet":"172.19.0.0/16"}]}}]`))
		case "POST /networks/artex-balanced-egress-net/connect":
			w.WriteHeader(http.StatusNoContent)
		case "POST /containers/create":
			name := r.URL.Query().Get("name")
			var spec map[string]any
			_ = json.NewDecoder(r.Body).Decode(&spec)
			mu.Lock()
			created[name] = spec
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]string{"Id": "id-" + name})
		case "POST /containers/id-artex-balanced-egress-2/start",
			"POST /containers/id-artex-balanced-worker-2/start":
			w.WriteHeader(http.StatusNoContent)
		case "POST /containers/id-artex-balanced-worker-2/exec":
			_ = json.NewEncoder(w).Encode(map[string]string{"Id": "exec-1"})
		case "POST /exec/exec-1/start":
			w.WriteHeader(http.StatusOK)
		case "GET /exec/exec-1/json":
			_, _ = w.Write([]byte(`{"ExitCode":0,"Running":false}`))
		default:
			if r.Method == http.MethodDelete {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(fake.Close)
	transport := b.http.Transport.(*http.Transport)
	transport.DialContext = func(ctx context.Context, _, _ string) (net.Conn, error) {
		var d net.Dialer
		return d.DialContext(ctx, "tcp", fake.Listener.Addr().String())
	}
	t.Cleanup(transport.CloseIdleConnections)

	res, err := b.Exec(ctx, "2", ExecRequest{Argv: []string{"true"}, TimeoutMS: 1000})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("Exec = %+v, %v", res, err)
	}

	mu.Lock()
	defer mu.Unlock()
	proxySpec, ok := created["artex-balanced-egress-2"]
	if !ok {
		t.Fatalf("expected container artex-balanced-egress-2 to be created; created=%v", created)
	}
	workerSpec, ok := created["artex-balanced-worker-2"]
	if !ok {
		t.Fatalf("expected container artex-balanced-worker-2 to be created; created=%v", created)
	}
	for _, tc := range []struct {
		name string
		spec map[string]any
	}{
		{"proxy", proxySpec},
		{"worker", workerSpec},
	} {
		labels, _ := tc.spec["Labels"].(map[string]any)
		if got := labels[LabelNetPrefix]; got != "artex-balanced-task-" {
			t.Errorf("%s label %s = %v, want artex-balanced-task-", tc.name, LabelNetPrefix, got)
		}
	}
	var env []string
	for _, raw := range workerSpec["Env"].([]any) {
		env = append(env, raw.(string))
	}
	if !slices.Contains(env, "HTTP_PROXY=http://artex-balanced-egress-2:3128") {
		t.Errorf("worker Env missing scoped HTTP_PROXY: %v", env)
	}
	if !slices.Contains(env, "ALL_PROXY=socks5h://artex-balanced-egress-2:1080") {
		t.Errorf("worker Env missing scoped ALL_PROXY: %v", env)
	}
}

func TestDockerRecoverIgnoresOtherInstances(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	b := NewDockerBackend(DockerConfig{
		WorkspaceRoot: root,
		AuditRoot:     root,
		TaskNetPrefix: "artex-balanced-task-",
		EgressNet:     "artex-balanced-egress-net",
	})

	var mu sync.Mutex
	var removed []string

	fake := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "GET /containers/json":
			_ = json.NewEncoder(w).Encode([]any{
				// Another instance's containers (labeled) with same task ID "2".
				map[string]any{
					"Id": "other-labeled-proxy",
					"Labels": map[string]string{
						LabelManagedBy: ManagedByRunner,
						LabelTask:      "2",
						LabelComponent: ComponentProxy,
						LabelNetPrefix: "artex-task-",
					},
					"State": "running",
				},
				map[string]any{
					"Id": "other-labeled-worker",
					"Labels": map[string]string{
						LabelManagedBy: ManagedByRunner,
						LabelTask:      "2",
						LabelComponent: ComponentWorker,
						LabelNetPrefix: "artex-task-",
					},
					"State": "running",
				},
				// Another instance's legacy container (no LabelNetPrefix, only network membership).
				map[string]any{
					"Id": "other-legacy-proxy",
					"Labels": map[string]string{
						LabelManagedBy: ManagedByRunner,
						LabelTask:      "1",
						LabelComponent: ComponentProxy,
					},
					"NetworkSettings": map[string]any{
						"Networks": map[string]any{"artex-task-1": map[string]any{}},
					},
					"State": "running",
				},
				// Our own instance's containers (labeled).
				map[string]any{
					"Id": "own-proxy",
					"Labels": map[string]string{
						LabelManagedBy: ManagedByRunner,
						LabelTask:      "2",
						LabelComponent: ComponentProxy,
						LabelNetPrefix: "artex-balanced-task-",
					},
					"State": "running",
				},
				map[string]any{
					"Id": "own-worker",
					"Labels": map[string]string{
						LabelManagedBy: ManagedByRunner,
						LabelTask:      "2",
						LabelComponent: ComponentWorker,
						LabelNetPrefix: "artex-balanced-task-",
					},
					"State": "running",
				},
				// Our own instance's legacy container (no LabelNetPrefix, matched by network).
				map[string]any{
					"Id": "own-legacy-worker",
					"Labels": map[string]string{
						LabelManagedBy: ManagedByRunner,
						LabelTask:      "4",
						LabelComponent: ComponentWorker,
					},
					"NetworkSettings": map[string]any{
						"Networks": map[string]any{"artex-balanced-task-4": map[string]any{}},
					},
					"State": "running",
				},
			})
		default:
			if r.Method == http.MethodDelete {
				mu.Lock()
				removed = append(removed, r.URL.Path)
				mu.Unlock()
				w.WriteHeader(http.StatusNoContent)
				return
			}
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(fake.Close)
	transport := b.http.Transport.(*http.Transport)
	transport.DialContext = func(ctx context.Context, _, _ string) (net.Conn, error) {
		var d net.Dialer
		return d.DialContext(ctx, "tcp", fake.Listener.Addr().String())
	}
	t.Cleanup(transport.CloseIdleConnections)

	n, err := b.Recover(ctx)
	if err != nil {
		t.Fatalf("Recover error: %v", err)
	}
	if n != 2 {
		t.Fatalf("Recover count = %d, want 2 (tasks 2 and 4 only)", n)
	}
	b.mu.Lock()
	tc2 := b.tasks["2"]
	tc4 := b.tasks["4"]
	tc1 := b.tasks["1"]
	b.mu.Unlock()
	if tc1 != nil {
		t.Errorf("Recover adopted foreign task 1: %+v", tc1)
	}
	if tc2 == nil || tc2.workerID != "own-worker" {
		t.Errorf("task 2 recovered worker = %+v, want own-worker", tc2)
	}
	if tc4 == nil || tc4.workerID != "own-legacy-worker" {
		t.Errorf("task 4 recovered worker = %+v, want own-legacy-worker", tc4)
	}
	mu.Lock()
	defer mu.Unlock()
	if !slices.Equal(removed, []string{"/containers/own-proxy"}) {
		t.Errorf("Recover removed %v, want only [/containers/own-proxy]", removed)
	}
}

func TestTaskEgressProxyEndpointsAndHealthPrefix(t *testing.T) {
	if got := ContainerPrefix(""); got != "artex-" {
		t.Fatalf("ContainerPrefix(\"\") = %q, want artex-", got)
	}
	if got := ContainerPrefix(DefaultTaskNetPrefix); got != "artex-" {
		t.Fatalf("ContainerPrefix(default) = %q, want artex-", got)
	}
	if got := ContainerPrefix("artex-balanced-task-"); got != "artex-balanced-" {
		t.Fatalf("ContainerPrefix(artex-balanced-task-) = %q, want artex-balanced-", got)
	}

	want := []string{"http://artex-balanced-egress-13:3128", "socks5h://artex-balanced-egress-13:1080"}
	if got := TaskEgressProxyEndpoints("artex-balanced-task-", "13"); !slices.Equal(got, want) {
		t.Fatalf("TaskEgressProxyEndpoints = %v, want %v", got, want)
	}
	if got := TaskEgressProxyEndpoints("artex-balanced-task-", "../bad"); len(got) != 0 {
		t.Fatalf("invalid taskID returned %v, want empty", got)
	}

	b := NewDockerBackend(DockerConfig{TaskNetPrefix: "artex-balanced-task-"})
	fakeDocker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/_ping" {
			_, _ = w.Write([]byte("OK"))
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(fakeDocker.Close)
	transport := b.http.Transport.(*http.Transport)
	transport.DialContext = func(ctx context.Context, _, _ string) (net.Conn, error) {
		var d net.Dialer
		return d.DialContext(ctx, "tcp", fakeDocker.Listener.Addr().String())
	}
	t.Cleanup(transport.CloseIdleConnections)

	rs, err := NewRunnerServer("tok", "test", b)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(rs.Handler())
	t.Cleanup(srv.Close)

	h, err := NewClient(srv.URL, "tok").Health(context.Background())
	if err != nil {
		t.Fatalf("Health error: %v", err)
	}
	if h.TaskNetPrefix != "artex-balanced-task-" {
		t.Fatalf("Health.TaskNetPrefix = %q, want artex-balanced-task-", h.TaskNetPrefix)
	}
}
