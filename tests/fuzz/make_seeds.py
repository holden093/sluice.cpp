#!/usr/bin/env python3
"""Writes the seed corpora of the engine-parser fuzz targets into tests/fuzz/corpus/{gguf,profile,tokenizer}/.

Python 3, standard library only. It needs no model file: the GGUF seeds are written here, the profile seeds come from profiles/, the
examples in docs/runbook/settings.md and the string literals of tests/test_profile.c, and the tokenizer seeds from tests/data/ and from
the saved streams and requests of the server and agent fuzz corpora. The output is committed, so the replay tests need no Python.
Run it from the repository root: python3 -I tests/fuzz/make_seeds.py
"""
import glob, json, os, re, struct, sys

ROOT = os.getcwd()
OUT = os.path.join(ROOT, "tests/fuzz/corpus")
MAX_FILE = 64 * 1024

# ---- a GGUF writer -------------------------------------------------------------------------------------------------------------------

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
FMT = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<B", U64: "<Q", I64: "<q", F64: "<d"}


def s(x):
    b = x.encode() if isinstance(x, str) else x
    return struct.pack("<Q", len(b)) + b


def val(t, v):
    return s(v) if t == STR else struct.pack(FMT[t], v)


def kv(key, t, v, el=None):
    out = s(key) + struct.pack("<I", t)
    if t == ARR:
        out += struct.pack("<IQ", el, len(v)) + b"".join(val(el, x) for x in v)
    else:
        out += val(t, v)
    return out


def tensor(name, ne, typ, offset):
    return s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<IQ", typ, offset)


def gguf(kvs, tensors=(), data=b"", version=3, align=32):
    head = struct.pack("<IIQQ", 0x46554747, version, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(tensors)
    pad = (-len(head)) % align
    return head + b"\0" * pad + data


ROW = {0: 4, 1: 2, 30: 2}  # bytes per element for the plain types
BLOCK = {8: (32, 34), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 21: (256, 110), 23: (256, 136),
         29: (256, 56), 16: (256, 66), 17: (256, 74), 18: (256, 98), 22: (256, 82)}


def row_bytes(typ, n):
    if typ in ROW:
        return n * ROW[typ]
    per, size = BLOCK[typ]
    return n // per * size


def byte_chars():
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    out, extra = {}, 0
    for b in range(256):
        if b in keep:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return out


WORDS = ["the", " the", "and", " and", "ing", "tion", " of", " to", " in", "er", "on", "an", "re", "at", "en", "it", "is", "hello", " world",
         "def ", "int ", "return", "\n\n", "  ", "123", "'s", "'re", "你", "好"]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


def vocab_file(arch, pre, control_think, drop=(), extra_kv=()):
    bc = byte_chars()
    toks, types, merges = [], [], []

    def add(t, ty):
        if t not in toks:
            toks.append(t)
            types.append(ty)
    for b in range(256):
        add(bc[b], 1)
    for w in WORDS:
        cur = None
        for byte in w.encode():
            c = bc[byte]
            if cur is None:
                cur = c
                continue
            if cur + " " + c not in merges:
                merges.append(cur + " " + c)
            cur += c
            add(cur, 1)
    for i, sp in enumerate(SPECIALS):
        add(sp, 3 if i < 3 or control_think else 4)
    add("<|pad|>", 5)
    kvs = [kv("general.architecture", STR, arch), kv("tokenizer.ggml.model", STR, "gpt2")]
    if pre:
        kvs.append(kv("tokenizer.ggml.pre", STR, pre))
    if "tokens" not in drop:
        kvs.append(kv("tokenizer.ggml.tokens", ARR, toks, STR))
    if "types" not in drop:
        # The reader casts the token types to int32_t (src/tokenizer.c:142: finding 1 of F1-a), so their bytes start at a multiple of 4
        # in the file: a padding key of 0 to 3 bytes does it. Without it the strict undefined-behaviour check fires on the load.
        before = 24 + sum(len(k) for k in kvs)
        pad = 0
        while (before + 8 + 11 + 4 + 8 + pad + 8 + len("tokenizer.ggml.token_type") + 4 + 12) % 4:
            pad += 1
        kvs.append(kv("general.pad", STR, "x" * pad))
        kvs.append(kv("tokenizer.ggml.token_type", ARR, types, I32))
    if "merges" not in drop:
        kvs.append(kv("tokenizer.ggml.merges", ARR, merges, STR))
    if "eos" not in drop:
        kvs.append(kv("tokenizer.ggml.eos_token_id", U32, toks.index("<|im_end|>")))
    return gguf(kvs + list(extra_kv))


def gguf_seeds():
    seeds = {}
    seeds["empty"] = gguf([])
    seeds["scalars"] = gguf([kv("k.u8", U8, 200), kv("k.i8", I8, -5), kv("k.u16", U16, 65535), kv("k.i16", I16, -300), kv("k.u32", U32, 7),
                             kv("k.i32", I32, -7), kv("k.f32", F32, 1.5), kv("k.bool", BOOL, 1), kv("k.u64", U64, 1 << 40),
                             kv("k.i64", I64, -(1 << 40)), kv("k.f64", F64, 2.25)])
    seeds["strings"] = gguf([kv("general.name", STR, "a model"), kv("k.empty", STR, ""), kv("general.basename", STR, "Qwen3.6"),
                             kv("general.finetune", STR, "UD"), kv("general.size_label", STR, "35B-A3B"), kv("general.architecture", STR, "qwen35moe")])
    arrs = []
    for t, vs in ((U8, [1, 2, 3]), (I8, [-1]), (U16, [1, 2]), (I16, [-2]), (U32, [1, 2, 3]), (I32, [-1, 4]), (F32, [0.5]), (BOOL, [1, 0]),
                  (U64, [9]), (I64, [-9]), (F64, [1.0, 2.0]), (STR, ["a", "", "bcd"])):
        arrs.append(kv("arr.%d" % t, ARR, vs, t))
    arrs.append(kv("arr.empty", ARR, [], U32))
    arrs.append(kv("arr.empty_str", ARR, [], STR))
    seeds["arrays"] = gguf(arrs)
    seeds["alignment64"] = gguf([kv("general.alignment", U32, 64)], [tensor("t0", [32], 0, 0)], b"\0" * 256, align=64)
    for typ in sorted(list(ROW) + list(BLOCK)):
        n = 256
        size = row_bytes(typ, n)
        seeds["tensor_type%d" % typ] = gguf([kv("general.architecture", STR, "qwen35moe")], [tensor("blk.0.w", [n], typ, 0)], b"\1" * size)
    seeds["tensors_2d"] = gguf([], [tensor("a", [256, 2], 12, 0), tensor("b", [32, 2, 2], 8, 288), tensor("c", [4], 0, 424)],
                               b"\2" * (2 * 144 + 4 * 34 + 16))
    seeds["tensor_past_end"] = gguf([], [tensor("x", [256], 12, 1 << 20)], b"\0" * 64)
    seeds["tensor_4d"] = gguf([], [tensor("x", [2, 2, 2, 2], 0, 0)], b"\0" * 64)
    seeds["sampling_keys"] = gguf([kv("general.sampling.temp", F32, 0.7), kv("general.sampling.top_k", U32, 20), kv("general.sampling.top_p", F32, 0.95),
                                   kv("general.sampling.min_p", I32, 0)])
    seeds["sampling_wrong_types"] = gguf([kv("general.sampling.temp", STR, "hot"), kv("general.sampling.top_k", U8, 3)])
    seeds["split_one"] = gguf([kv("split.count", U16, 1), kv("split.no", U16, 0), kv("split.tensors.count", I32, 0)])
    seeds["split_two"] = gguf([kv("split.count", U16, 2), kv("split.no", U16, 0), kv("split.tensors.count", I32, 0)])
    seeds["split_second"] = gguf([kv("split.count", U16, 2), kv("split.no", U16, 1)])
    seeds["split_wrong_type"] = gguf([kv("split.count", STR, "2")])
    seeds["version2"] = gguf([], version=2)
    seeds["bad_magic"] = b"GGUX" + gguf([])[4:]
    seeds["bad_type"] = gguf([s("k") + struct.pack("<I", 99) + b"\0" * 8])
    seeds["bad_array_type"] = gguf([s("k") + struct.pack("<IIQ", ARR, 8 + 5, 1) + b"\0" * 8])
    seeds["truncated"] = gguf([kv("a", STR, "hello")])[:-3]
    seeds["tokenizer_qwen35"] = vocab_file("qwen35moe", "qwen35", 0)
    seeds["tokenizer_qwen4"] = vocab_file("qwen4exp", "qwen4", 1)
    seeds["tokenizer_no_pre"] = vocab_file("qwen35moe", None, 0)
    seeds["tokenizer_bad_pre"] = vocab_file("qwen35moe", "gpt2", 0)
    seeds["tokenizer_no_merges"] = vocab_file("qwen35moe", "qwen35", 0, drop=("merges",))
    seeds["tokenizer_no_types"] = vocab_file("qwen35moe", "qwen35", 0, drop=("types",))
    seeds["tokenizer_no_eos"] = vocab_file("qwen35moe", "qwen35", 0, drop=("eos",))
    seeds["tokenizer_bad_arch"] = vocab_file("llama", "qwen35", 0)
    seeds["tokenizer_no_arch_pre"] = vocab_file("llama", None, 0)
    return seeds


# ---- profile and config seeds --------------------------------------------------------------------------------------------------------

def c_literals(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    lit = r'"(?:[^"\\\n]|\\.)*"'
    for m in re.finditer(r"%s(?:\s*%s)*" % (lit, lit), text):
        parts = re.findall(lit, m.group(0))
        raw = "".join(p[1:-1] for p in parts)
        try:
            yield bytes(raw, "utf-8").decode("unicode_escape").encode("latin-1", "replace").decode("utf-8", "replace")
        except Exception:
            continue


def profile_seeds():
    seeds = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "profiles/*.profile"))):
        seeds["profile_" + os.path.basename(p)] = b"\x00" + open(p, "rb").read()
    # the fenced examples of the runbook that look like a profile or a config file
    doc = open(os.path.join(ROOT, "docs/runbook/settings.md"), encoding="utf-8").read()
    for i, m in enumerate(re.finditer(r"```(?:\w*)\n(.*?)```", doc, re.S)):
        body = m.group(1)
        if re.search(r"^\s*(\[|[a-z_.]+ *=)", body, re.M) and len(body) < MAX_FILE:
            seeds["runbook_%d_config" % i] = b"\x01" + body.encode()
            seeds["runbook_%d_profile" % i] = b"\x00" + body.encode()
    # the texts of the unit tests: the first byte tries each format
    n = 0
    seen = set()
    for lit in c_literals(os.path.join(ROOT, "tests/test_profile.c")):
        if "=" not in lit and "[" not in lit:
            continue
        if lit in seen or len(lit) > 4000:
            continue
        seen.add(lit)
        seeds["unit_%03d_profile" % n] = b"\x00" + lit.encode()
        seeds["unit_%03d_config" % n] = b"\x01" + lit.encode()
        n += 1
    cfg = open(os.path.join(ROOT, "tests/test_config.sh"), encoding="utf-8").read()
    for i, m in enumerate(re.finditer(r"<<'?EOF'?\n(.*?)\nEOF", cfg, re.S)):
        body = m.group(1).replace("$model", "/m/model.gguf").replace("$name", "Some-Model")
        if "=" in body:
            seeds["test_config_%d" % i] = b"\x01" + body.encode() + b"\n"
    # hand-written forms: every value kind, escapes, sections, errors
    seeds["hand_values"] = b"\x00temp = 0.7\ntop_k = 40\ntop_p = 0.9\nmin_p = 0.05\npresence_penalty = 1.5\ndraft_max = 3\ncache_mib = 4096\nthink = off\n"
    seeds["hand_escapes"] = b"\x00chat.user_prefix = <|im_start|>user\\n\\t\\\\\nstop_tokens = <|im_end|>, <|endoftext|>\n"
    seeds["hand_sections"] = b"\x00temp = 1\n[preset a]\ntemp = 0.6\n[preset  b ]\ntop_k = 1\nthink = on\n"
    seeds["hand_config_models"] = b"\x01model = ~/m.gguf\npreset = coder\nctx = 4096\nthreads = 4\ndevice = gpu\ntools = ask\nmem_target_gib = 12.5\n[model Qwen3.6]\ntemp = 0.5\n[model Qwen4-UD]\nidle_release = 30\n"
    seeds["err_no_equals"] = b"\x00just text\n"
    seeds["err_unknown_key"] = b"\x00nosuch = 1\n"
    seeds["err_bad_escape"] = b"\x00chat.user_prefix = a\\q\n"
    seeds["err_dup_section"] = b"\x00[preset a]\n[preset a]\n"
    seeds["err_unclosed"] = b"\x00[preset a\n"
    seeds["err_number"] = b"\x00temp = 1e999\n"
    seeds["err_whole"] = b"\x00top_k = 1.5\n"
    seeds["err_effort"] = b"\x00chat.effort_line = x {effort}\nchat.efforts = a, b\nchat.effort_off = c\neffort = a\n"
    seeds["err_refused_key"] = b"\x01prompt = hi\n"
    seeds["crlf"] = b"\x00temp = 1\r\ntop_k = 2\r\n"
    seeds["empty"] = b"\x00"
    seeds["empty_config"] = b"\x01"
    return seeds


# ---- tokenizer seeds -----------------------------------------------------------------------------------------------------------------

def json_strings(path):
    raw = open(path, "rb").read().decode("utf-8", "replace")
    for m in re.finditer(r'"(?:text|content|reasoning_content|arguments|thinking|name)"\s*:\s*"((?:[^"\\]|\\.)*)"', raw):
        try:
            yield json.loads('"%s"' % m.group(1))
        except Exception:
            continue


def tokenizer_seeds():
    seeds = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "tests/data/*.txt")) + glob.glob(os.path.join(ROOT, "tests/data/qwen4/*.txt"))):
        data = open(p, "rb").read()
        base = os.path.relpath(p, os.path.join(ROOT, "tests/data")).replace("/", "_")
        for i in range(0, len(data), 8192):
            seeds["%s_%d" % (base, i // 8192)] = data[i:i + 8192]
    for p in sorted(glob.glob(os.path.join(ROOT, "profiles/*.profile"))):
        for line in open(p, encoding="utf-8"):
            m = re.match(r"^(chat|tool)\.\w+ *= *(.+)$", line.rstrip("\n")) or re.match(r"^(stop_tokens|render_tokens) *= *(.+)$", line.rstrip("\n"))
            if m:
                seeds["tmpl_%s_%d" % (os.path.basename(p), len(seeds))] = m.group(2).replace("\\n", "\n").encode()
    for d in ("tests/server/fuzz/corpus/request", "tests/agent/fuzz/corpus"):
        for p in sorted(glob.glob(os.path.join(ROOT, d, "*"))):
            for i, t in enumerate(json_strings(p)):
                if len(t) > 3:
                    seeds["json_%s_%s_%d" % (d.split("/")[1], os.path.basename(p), i)] = t.encode()
    seeds["chat"] = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n".encode()
    seeds["tools"] = b"<tool_call>\n<function=read>\n<parameter=path>\nsrc/a.c\n</parameter>\n</function>\n</tool_call><tool_response>\nok\n</tool_response>"
    seeds["scripts"] = "English, Русский, 中文, 日本語, 한국어, العربية, עברית, ไทย, हिन्दी".encode()
    seeds["emoji"] = "\U0001F600 \U0001F44D\U0001F3FD \U0001F468‍\U0001F469‍\U0001F467 \U0001F1E9\U0001F1EA ❤️".encode()
    seeds["combining"] = "é ä ñ क्ष ก้ Z͜͡͝".encode()
    seeds["numbers_punct"] = b"3.14159 1,000,000 x**2 + y_1 != 0; a->b, c::d ... ?! 'tis it's we're I'll they've don't 0x1F"
    seeds["whitespace"] = b"a  b\t\tc\n\n\nd \n e\r\nf \r\n\r\n  \xc2\xa0\xe2\x80\x83x"
    seeds["invalid_utf8"] = b"ok \xff\xfe bad \xc3 lone \x80 cont \xe2\x82 cut \xf0\x9f\x98 end \xed\xa0\x80 surrogate \xc0\x80 overlong \xf8\x88\x80\x80\x80"
    seeds["empty"] = b""
    seeds["nul"] = b"a\x00b\x00\x00c"
    seeds["special_edges"] = b"<|im_start|><|im_end|><|im_start|>x<think></think><|endoftext|><|im_st"
    seeds["tilde"] = b"~"
    seeds["tilde_and_z"] = b"a ~ b ~~ c z \xe2\x80\xa6 ~"
    seeds["long_word"] = b"a" * 3000
    seeds["long_spaces"] = b" " * 2000 + b"x" + b"\n" * 500
    return seeds


def write(target, seeds):
    d = os.path.join(OUT, target)
    os.makedirs(d, exist_ok=True)
    total = 0
    for name, data in sorted(seeds.items()):
        data = data[:MAX_FILE]
        with open(os.path.join(d, re.sub(r"[^A-Za-z0-9_.-]", "_", name)), "wb") as f:
            f.write(data)
        total += len(data)
    print("%s: %d files, %d bytes" % (target, len(seeds), total))
    if total > 2 * 1024 * 1024:
        sys.exit("corpus of %s is over 2 MiB" % target)


if __name__ == "__main__":
    write("gguf", gguf_seeds())
    write("profile", profile_seeds())
    write("tokenizer", tokenizer_seeds())
