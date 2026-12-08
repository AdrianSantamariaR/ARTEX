package hookvm

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/url"
	"reflect"
	"regexp"
	"strconv"
	"strings"
)

const regexpCompileCost = 32 << 10

func (e *vm) checkRepeat(elemLen, cnt int64) int {
	if cnt < 0 {
		e.failf("Repeat: negative count")
	}
	if cnt > 0 && elemLen > e.memLimit/cnt {
		e.fail(ErrMemoryLimit)
	}
	e.alloc(elemLen * cnt)
	return int(cnt)
}

// replacedLen is the length of s once its n matches of old become new, charged
// before the replacement is built: a long new string repeated over many matches
// can need far more than the budget.
func replacedLen(sLen, n, oldLen, newLen int) int64 {
	return int64(sLen) + int64(n)*(int64(newLen)-int64(oldLen))
}

func (e *vm) callPkg(pkg, fn string, args []any) any {
	need := func(n int) {
		if len(args) != n {
			e.failf("%s.%s expects %d arg(s)", pkg, fn, n)
		}
	}
	switch pkg {
	case "strings":
		switch fn {
		case "Contains", "HasPrefix", "HasSuffix", "Index", "TrimPrefix", "TrimSuffix", "Split", "Join", "Repeat":
			need(2)
			switch fn {
			case "Contains":
				return strings.Contains(e.str(args[0]), e.str(args[1]))
			case "HasPrefix":
				return strings.HasPrefix(e.str(args[0]), e.str(args[1]))
			case "HasSuffix":
				return strings.HasSuffix(e.str(args[0]), e.str(args[1]))
			case "Index":
				return int64(strings.Index(e.str(args[0]), e.str(args[1])))
			case "TrimPrefix":
				return strings.TrimPrefix(e.str(args[0]), e.str(args[1]))
			case "TrimSuffix":
				return strings.TrimSuffix(e.str(args[0]), e.str(args[1]))
			case "Split":
				a, sep := e.str(args[0]), e.str(args[1])
				parts := strings.Split(a, sep)
				e.alloc(int64(len(a)) + int64(len(parts))*16)
				out := make([]any, len(parts))
				for i, p := range parts {
					out[i] = p
				}
				return out
			case "Join":
				ss, sep := e.strSlice(args[0]), e.str(args[1])
				var est int64
				for _, p := range ss {
					est += int64(len(p) + len(sep))
				}
				e.alloc(est)
				return strings.Join(ss, sep)
			case "Repeat":
				s := e.str(args[0])
				return strings.Repeat(s, e.checkRepeat(int64(len(s)), e.int(args[1])))
			}
		case "ToLower", "ToUpper", "TrimSpace":
			need(1)
			s := e.str(args[0])
			if fn == "TrimSpace" {
				return strings.TrimSpace(s)
			}
			e.alloc(int64(len(s)))
			if fn == "ToLower" {
				return strings.ToLower(s)
			}
			return strings.ToUpper(s)
		case "ReplaceAll":
			need(3)
			s, old, repl := e.str(args[0]), e.str(args[1]), e.str(args[2])
			e.alloc(replacedLen(len(s), strings.Count(s, old), len(old), len(repl)))
			return strings.ReplaceAll(s, old, repl)
		}
	case "bytes":
		switch fn {
		case "Contains", "HasPrefix", "HasSuffix", "Equal", "Index", "Repeat":
			need(2)
			switch fn {
			case "Contains":
				return bytes.Contains(e.bytes(args[0]), e.bytes(args[1]))
			case "HasPrefix":
				return bytes.HasPrefix(e.bytes(args[0]), e.bytes(args[1]))
			case "HasSuffix":
				return bytes.HasSuffix(e.bytes(args[0]), e.bytes(args[1]))
			case "Equal":
				return bytes.Equal(e.bytes(args[0]), e.bytes(args[1]))
			case "Index":
				return int64(bytes.Index(e.bytes(args[0]), e.bytes(args[1])))
			case "Repeat":
				b := e.bytes(args[0])
				return bytes.Repeat(b, e.checkRepeat(int64(len(b)), e.int(args[1])))
			}
		case "TrimSpace", "ToLower", "ToUpper":
			need(1)
			b := e.bytes(args[0])
			e.alloc(int64(len(b)))
			if fn == "TrimSpace" {
				return append([]byte(nil), bytes.TrimSpace(b)...)
			}
			if fn == "ToLower" {
				return bytes.ToLower(b)
			}
			return bytes.ToUpper(b)
		case "ReplaceAll":
			need(3)
			b, old, repl := e.bytes(args[0]), e.bytes(args[1]), e.bytes(args[2])
			e.alloc(replacedLen(len(b), bytes.Count(b, old), len(old), len(repl)))
			return bytes.ReplaceAll(b, old, repl)
		}
	case "encoding/json":
		need(1)
		if fn == "Marshal" {
			before := e.memUsed
			accountJSONMarshal(e, args[0], 0)
			raw, err := json.Marshal(args[0])
			if err == nil {
				if extra := int64(len(raw)) - (e.memUsed - before); extra > 0 {
					e.alloc(extra)
				}
			}
			return multiVal{raw, err}
		}
		if fn == "Decode" {
			b := e.bytes(args[0])
			e.alloc(int64(len(b)) * 4)
			var dst any
			return multiVal{dst, json.Unmarshal(b, &dst)}
		}
	case "encoding/base64":
		need(1)
		enc := base64.StdEncoding
		if strings.HasPrefix(fn, "URL") {
			enc = base64.RawURLEncoding
		}
		if strings.HasSuffix(fn, "EncodeToString") {
			b := e.bytes(args[0])
			e.alloc(int64(enc.EncodedLen(len(b))))
			return enc.EncodeToString(b)
		}
		if strings.HasSuffix(fn, "DecodeString") {
			s := e.str(args[0])
			e.alloc(int64(len(s)))
			b, err := enc.DecodeString(s)
			return multiVal{b, err}
		}
	case "encoding/hex":
		need(1)
		if fn == "EncodeToString" {
			b := e.bytes(args[0])
			e.alloc(int64(len(b) * 2))
			return hex.EncodeToString(b)
		}
		if fn == "DecodeString" {
			s := e.str(args[0])
			e.alloc(int64(len(s)))
			b, err := hex.DecodeString(s)
			return multiVal{b, err}
		}
	case "net/url":
		need(1)
		switch fn {
		case "QueryEscape":
			out := url.QueryEscape(e.str(args[0]))
			e.alloc(int64(len(out)))
			return out
		case "QueryUnescape":
			out, err := url.QueryUnescape(e.str(args[0]))
			if err == nil {
				e.alloc(int64(len(out)))
			}
			return multiVal{out, err}
		case "ParseQuery":
			s := e.str(args[0])
			e.alloc(int64(len(s)) * 2)
			v, err := url.ParseQuery(s)
			return multiVal{map[string][]string(v), err}
		case "EncodeQuery":
			m, ok := args[0].(map[string][]string)
			if !ok {
				e.failf("url.EncodeQuery expects map[string][]string")
			}
			out := url.Values(m).Encode()
			e.alloc(int64(len(out)))
			return out
		}
	case "regexp":
		if len(args) < 2 {
			e.failf("regexp.%s expects at least 2 args", fn)
		}
		pat, s := e.str(args[0]), e.str(args[1])
		if len(pat) > DefaultMaxRegexBytes {
			e.failf("regexp pattern exceeds %d bytes", DefaultMaxRegexBytes)
		}
		e.alloc(regexpCompileCost + int64(len(pat))*32)
		re, err := regexp.Compile(pat)
		if err != nil {
			e.fail(err)
		}
		switch fn {
		case "MatchString":
			need(2)
			return multiVal{re.MatchString(s), nil}
		case "FindString":
			need(2)
			return re.FindString(s)
		case "ReplaceAllString":
			need(3)
			repl := e.str(args[2])
			// Each match becomes at most the template with every $ reference
			// expanded to the whole match, which bounds the result before it is built.
			var n, matched int64
			re.ReplaceAllStringFunc(s, func(m string) string {
				n++
				matched += int64(len(m))
				return ""
			})
			refs := int64(strings.Count(repl, "$"))
			e.alloc(int64(len(s)) - matched + n*int64(len(repl)) + refs*matched)
			return re.ReplaceAllString(s, repl)
		}
	case "crypto/sha256":
		need(1)
		sum := sha256.Sum256(e.bytes(args[0]))
		if fn == "Sum256" {
			return append([]byte(nil), sum[:]...)
		}
		if fn == "Sum256Hex" {
			return hex.EncodeToString(sum[:])
		}
	case "crypto/hmac":
		need(2)
		m := hmac.New(sha256.New, e.bytes(args[0]))
		m.Write(e.bytes(args[1]))
		sum := m.Sum(nil)
		if fn == "SHA256" {
			return sum
		}
		if fn == "SHA256Hex" {
			return hex.EncodeToString(sum)
		}
	case "strconv":
		need(1)
		switch fn {
		case "Atoi":
			n, err := strconv.Atoi(e.str(args[0]))
			return multiVal{int64(n), err}
		case "Itoa":
			return strconv.FormatInt(e.int(args[0]), 10)
		case "ParseBool":
			b, err := strconv.ParseBool(e.str(args[0]))
			return multiVal{b, err}
		case "FormatBool":
			return strconv.FormatBool(e.bool(args[0]))
		}
	case "errors":
		if fn == "New" {
			need(1)
			return errors.New(e.str(args[0]))
		}
	}
	e.failf("unsupported stdlib call %s.%s", pkg, fn)
	return nil
}

// accountJSONMarshal walks v and charges the VM memory budget and checks
// context cancellation *before* encoding/json.Marshal runs. Without this, a
// small DAG of aliased slices or maps (e.g. a = []any{a, a} repeated 20 times)
// expands exponentially inside json.Marshal before e.alloc ever executes.
func accountJSONMarshal(e *vm, v any, depth int) {
	if depth > 64 {
		e.fail(ErrMemoryLimit)
	}
	if e.ctx.Err() != nil {
		e.fail(ErrTimeout)
	}
	switch x := v.(type) {
	case nil:
		e.alloc(4)
	case string:
		e.alloc(int64(len(x)) + 2)
	case []byte:
		e.alloc(int64(base64.StdEncoding.EncodedLen(len(x))) + 2)
	case []any:
		e.alloc(int64(len(x)) + 2)
		for _, item := range x {
			accountJSONMarshal(e, item, depth+1)
		}
	case []string:
		e.alloc(int64(len(x)) + 2)
		for _, s := range x {
			e.alloc(int64(len(s)) + 2)
		}
	case []int64:
		e.alloc(int64(len(x))*8 + 2)
	case []int:
		e.alloc(int64(len(x))*8 + 2)
	case []float64:
		e.alloc(int64(len(x))*8 + 2)
	case []bool:
		e.alloc(int64(len(x))*6 + 2)
	case map[string]any:
		e.alloc(int64(len(x))*4 + 2)
		for k, val := range x {
			e.alloc(int64(len(k)) + 4)
			accountJSONMarshal(e, val, depth+1)
		}
	case map[string]string:
		e.alloc(int64(len(x))*4 + 2)
		for k, val := range x {
			e.alloc(int64(len(k)+len(val)) + 6)
		}
	case map[string][]string:
		e.alloc(int64(len(x))*4 + 2)
		for k, vals := range x {
			e.alloc(int64(len(k)) + 4)
			accountJSONMarshal(e, vals, depth+1)
		}
	case *Request:
		if x == nil {
			e.alloc(4)
			return
		}
		e.alloc(int64(len(x.Scheme)+len(x.Host)+len(x.Port)+len(x.Method)+len(x.Path)+len(x.RawQuery)) + 96)
		accountJSONMarshal(e, x.Headers, depth+1)
		accountJSONMarshal(e, x.Body, depth+1)
	case *Response:
		if x == nil {
			e.alloc(4)
			return
		}
		e.alloc(48)
		accountJSONMarshal(e, x.Headers, depth+1)
		accountJSONMarshal(e, x.Body, depth+1)
	default:
		accountJSONReflect(e, reflect.ValueOf(v), depth)
	}
}

func accountJSONReflect(e *vm, rv reflect.Value, depth int) {
	if depth > 64 {
		e.fail(ErrMemoryLimit)
	}
	if e.ctx.Err() != nil {
		e.fail(ErrTimeout)
	}
	if !rv.IsValid() {
		e.alloc(4)
		return
	}
	switch rv.Kind() {
	case reflect.Pointer, reflect.Interface:
		if rv.IsNil() {
			e.alloc(4)
			return
		}
		accountJSONReflect(e, rv.Elem(), depth+1)
	case reflect.String:
		e.alloc(int64(rv.Len()) + 2)
	case reflect.Slice, reflect.Array:
		if rv.Kind() == reflect.Slice && rv.Type().Elem().Kind() == reflect.Uint8 {
			e.alloc(int64(base64.StdEncoding.EncodedLen(rv.Len())) + 2)
			return
		}
		n := rv.Len()
		e.alloc(int64(n) + 2)
		for i := 0; i < n; i++ {
			accountJSONReflect(e, rv.Index(i), depth+1)
		}
	case reflect.Map:
		e.alloc(int64(rv.Len())*4 + 2)
		iter := rv.MapRange()
		for iter.Next() {
			accountJSONReflect(e, iter.Key(), depth+1)
			accountJSONReflect(e, iter.Value(), depth+1)
		}
	case reflect.Struct:
		rt := rv.Type()
		n := rt.NumField()
		e.alloc(int64(n)*4 + 2)
		for i := 0; i < n; i++ {
			f := rt.Field(i)
			if !f.IsExported() {
				continue
			}
			e.alloc(int64(len(f.Name)) + 4)
			accountJSONReflect(e, rv.Field(i), depth+1)
		}
	default:
		e.alloc(8)
	}
}
