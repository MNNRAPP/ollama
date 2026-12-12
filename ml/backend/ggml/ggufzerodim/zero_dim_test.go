package ggufzerodim_test

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"

	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/fs/gguf"
)

// Shapes whose second or later dimension is zero are divided into INT64_MAX
// by gguf_init_from_file_impl. A zero in the first dimension does not divide,
// but the loader must reject it too: every dimension has to be > 0 before
// that product check.
func TestGGUFZeroDimensionRejectedWithoutCrash(t *testing.T) {
	bin := buildLoader(t)

	shapes := [][]uint64{
		{1, 0},
		{1024, 0},
		{8, 0, 3},
		{1, 1, 0},
		{1, 1, 1, 0},
		{0},
		{0, 1},
	}
	for _, shape := range shapes {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			path := writeProductGGUF(t, shape)
			assertServerMetadataAccepts(t, path)
			got := runLoader(t, bin, path)
			if got != "rejected" {
				t.Fatalf("gguf_init_from_file(%v) = %q, want rejected without a signal", shape, got)
			}
		})
	}
}

func TestGGUFValidTensorStillLoads(t *testing.T) {
	bin := buildLoader(t)
	path := writeProductGGUF(t, []uint64{2, 3})
	got := runLoader(t, bin, path)
	if got != "loaded" {
		t.Fatalf("gguf_init_from_file(valid) = %q, want loaded", got)
	}
}

func TestGGUFNegativeDimensionRejectedWithoutCrash(t *testing.T) {
	bin := buildLoader(t)
	path := writeRawGGUF(t, []int64{4, -1})
	got := runLoader(t, bin, path)
	if got != "rejected" {
		t.Fatalf("gguf_init_from_file(negative) = %q, want rejected without a signal", got)
	}
}

// assertServerMetadataAccepts checks the two readers the server uses before
// llama.LoadModelFromFile. fs/ggml.Decode is llm.LoadModel / ggufLayers.
// fs/gguf.Open is Model.Capabilities, which treats a file with no pooling_type
// as a completion model and then schedules it.
func assertServerMetadataAccepts(t *testing.T, path string) {
	t.Helper()

	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	if _, err := ggml.Decode(f, 1024); err != nil {
		t.Fatalf("fs/ggml.Decode rejected the file before the C loader: %v", err)
	}

	meta, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("fs/gguf.Open rejected the file before scheduling: %v", err)
	}
	defer meta.Close()

	if meta.KeyValue("pooling_type").Valid() {
		t.Fatal("pooling_type is set, so the server would not treat this file as a completion model")
	}
	if arch := meta.KeyValue("general.architecture").String(); arch != "llama" {
		t.Fatalf("architecture = %q, want llama", arch)
	}
}

func writeProductGGUF(t *testing.T, shape []uint64) string {
	t.Helper()

	n := uint64(1)
	for _, d := range shape {
		n *= d
	}
	// float32 is 4 bytes per element. A zero dimension has no weight bytes.
	payload := bytes.NewBuffer(make([]byte, n*4))

	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	err = ggml.WriteGGUF(f, ggml.KV{
		"general.architecture": "llama",
	}, []*ggml.Tensor{{
		Name:     "token_embd.weight",
		Kind:     uint32(ggml.TensorTypeF32),
		Shape:    shape,
		WriterTo: payload,
	}})
	if err != nil {
		t.Fatal(err)
	}
	return path
}

func writeRawGGUF(t *testing.T, dims []int64) string {
	t.Helper()

	var buf bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binaryWrite(&buf, v); err != nil {
			t.Fatal(err)
		}
	}

	buf.WriteString("GGUF")
	write(uint32(3))
	write(int64(1))
	write(int64(1))

	key := "general.architecture"
	write(uint64(len(key)))
	buf.WriteString(key)
	write(uint32(8)) // GGUF string
	val := "llama"
	write(uint64(len(val)))
	buf.WriteString(val)

	name := "token_embd.weight"
	write(uint64(len(name)))
	buf.WriteString(name)
	write(uint32(len(dims)))
	for _, d := range dims {
		write(d)
	}
	write(uint32(0)) // GGML_TYPE_F32
	write(uint64(0))

	if pad := (32 - (buf.Len() % 32)) % 32; pad != 0 {
		buf.Write(make([]byte, pad))
	}

	path := filepath.Join(t.TempDir(), "negative.gguf")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func binaryWrite(buf *bytes.Buffer, v any) error {
	var tmp [8]byte
	switch n := v.(type) {
	case uint32:
		tmp[0] = byte(n)
		tmp[1] = byte(n >> 8)
		tmp[2] = byte(n >> 16)
		tmp[3] = byte(n >> 24)
		_, err := buf.Write(tmp[:4])
		return err
	case uint64:
		for i := 0; i < 8; i++ {
			tmp[i] = byte(n >> (8 * i))
		}
		_, err := buf.Write(tmp[:8])
		return err
	case int64:
		return binaryWrite(buf, uint64(n))
	default:
		return fmt.Errorf("unsupported %T", v)
	}
}

func runLoader(t *testing.T, bin, path string) string {
	t.Helper()

	cmd := exec.Command(bin, path)
	out, err := cmd.Output()
	if err != nil {
		if exit, ok := err.(*exec.ExitError); ok {
			if status, ok := exit.Sys().(syscall.WaitStatus); ok && status.Signaled() {
				t.Fatalf("loader process killed by signal %s (stderr: %s)", status.Signal(), exit.Stderr)
			}
			t.Fatalf("loader exited %v (stderr: %s)", exit.ExitCode(), exit.Stderr)
		}
		t.Fatal(err)
	}
	return strings.TrimSpace(string(out))
}

func buildLoader(t *testing.T) string {
	t.Helper()

	root := moduleRoot(t)
	src := filepath.Join(root, "ml", "backend", "ggml", "ggml", "src")
	inc := []string{
		"-I" + filepath.Join(root, "ml", "backend", "ggml", "ggml", "include"),
		"-I" + src,
		"-I" + filepath.Join(src, "ggml-cpu"),
	}
	defs := []string{
		"-D_GNU_SOURCE",
		"-D_XOPEN_SOURCE=600",
		"-DNDEBUG",
		"-DGGML_USE_CPU",
		`-DGGML_VERSION="0"`,
		`-DGGML_COMMIT="0"`,
	}

	dir := t.TempDir()
	out := filepath.Join(dir, "gguf_zero_dim")
	driver := filepath.Join(callerDir(t), "testdata", "driver.cpp")

	// gguf.cpp is the file that divides by the dimension. Release builds
	// compile C++ with -O3 (see .github/workflows/release.yaml).
	ggufObj := filepath.Join(dir, "gguf.o")
	compile(t, append([]string{"g++", "-std=c++17", "-O3", "-c", "-o", ggufObj}, append(append(defs, inc...), filepath.Join(src, "gguf.cpp"))...)...)

	objs := []string{ggufObj}
	units := []struct {
		compiler string
		file     string
	}{
		{"g++", driver},
		{"gcc", filepath.Join(src, "ggml.c")},
		{"g++", filepath.Join(src, "ggml.cpp")},
		{"gcc", filepath.Join(src, "ggml-quants.c")},
		{"gcc", filepath.Join(src, "ggml-alloc.c")},
		{"g++", filepath.Join(src, "ggml-backend.cpp")},
		{"g++", filepath.Join(src, "ggml-threading.cpp")},
	}
	for _, unit := range units {
		obj := filepath.Join(dir, filepath.Base(unit.file)+".o")
		args := []string{unit.compiler, "-O0", "-c", "-o", obj}
		if unit.compiler == "g++" {
			args = []string{unit.compiler, "-std=c++17", "-O0", "-c", "-o", obj}
		} else {
			args = []string{unit.compiler, "-std=c11", "-O0", "-c", "-o", obj}
		}
		args = append(args, defs...)
		args = append(args, inc...)
		args = append(args, unit.file)
		compile(t, args...)
		objs = append(objs, obj)
	}

	link := append([]string{"g++", "-O3", "-o", out}, objs...)
	link = append(link, "-pthread", "-lm")
	compile(t, link...)
	return out
}

func compile(t *testing.T, args ...string) {
	t.Helper()
	cmd := exec.Command(args[0], args[1:]...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%s: %v\n%s", strings.Join(args, " "), err, out)
	}
}

func moduleRoot(t *testing.T) string {
	t.Helper()
	dir := callerDir(t)
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("go.mod not found")
		}
		dir = parent
	}
}

func callerDir(t *testing.T) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	return filepath.Dir(file)
}
