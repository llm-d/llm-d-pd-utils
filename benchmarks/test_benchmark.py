import itertools
import logging
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import types
import unittest
from contextlib import ExitStack, contextmanager
from math import prod
from unittest import mock

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MISSING, DEFAULT = object(), object()
NAMES = ("torch", "zmq", "nixl", "nixl._api", "benchmarks", "benchmarks.benchmark")
ORIGINALS = {n: sys.modules.get(n, MISSING) for n in NAMES}
PACKAGE = sys.modules.get("benchmarks")
PACKAGE_BENCHMARK = (
    PACKAGE.__dict__.get("benchmark", MISSING) if PACKAGE is not None else MISSING
)
SYS_PATH = list(sys.path)
patch = mock.patch.object
REAL_BARRIER = threading.Barrier


class T(list):
    __sub__ = lambda self, v: T(x - v for x in self)
    __le__ = lambda self, v: T(x <= v for x in self)
    numel = lambda self: len(self)
    element_size = lambda self: 2


def full(shape, value, device=None, dtype=None):
    out = T([value] * prod(shape))
    out.shape, out.device, out.dtype = tuple(shape), device, dtype
    return out


TORCH_STATE = {"cuda": False, "count": 0}
FAKE_TORCH = types.SimpleNamespace()
FAKE_TORCH.bfloat16, FAKE_TORCH.float16 = "bfloat16", "float16"
FAKE_TORCH.float32, FAKE_TORCH.Tensor, FAKE_TORCH.full = "float32", T, full
FAKE_TORCH.cuda = types.SimpleNamespace()
FAKE_TORCH.cuda.is_available = lambda: TORCH_STATE["cuda"]
FAKE_TORCH.cuda.device_count = lambda: TORCH_STATE["count"]
FAKE_TORCH.abs = lambda t: T(abs(v) for v in t)
FAKE_TORCH.all = lambda t: all(bool(v) for v in t)
FAKE_TORCH.mean = lambda t: sum(t) / len(t) if t else 0.0


def after(events, item, error=None, value=None):
    events is not None and events.append(item)
    error is not None and (_ for _ in ()).throw(error)
    return value


def socket(incoming=(), events=None, errors=None):
    ev, errors = ([] if events is None else events), (errors or {})
    s = mock.MagicMock()
    s.incoming = list(incoming)
    for n in ("bind", "connect", "setsockopt", "send"):
        getattr(s, n).side_effect = errors.get(n)
    s.recv.side_effect = errors.get("recv") or (lambda: s.incoming.pop(0))
    s.close.side_effect = lambda: after(ev, ("socket.close",), errors.get("close"))
    return s


def context(events=None, term_error=None, sock=None):
    ev, c = ([] if events is None else events), mock.MagicMock()
    c.socket.return_value = sock or socket(events=ev)
    c.term.side_effect = lambda: after(ev, ("context.term",), term_error)
    return c


def descs(tensors):
    d = types.SimpleNamespace(tensors=tensors)
    d.trim = lambda: d
    return d


def agent(role="peer", events=None, errors=None, **opts):
    ev, err = ([] if events is None else events), dict(errors or {})
    st = types.SimpleNamespace()
    st.role, st.name, st.meta = role, f"stored-{role}", role.encode()
    st.tensors = st.initial = st.descs = None
    st.handles, st.remotes, st.init, st.serial = [], [], [], []
    st.transfers, st.checks, st.remote_calls = [], [], []
    st.handle = DEFAULT
    st.ts = list(opts.get("ts", ()))
    st.xs = list(opts.get("xs", ()))
    st.rs = list(opts.get("rs", ()))
    ag = mock.MagicMock()
    ag.state = st

    def reg(t):
        st.tensors, st.initial, st.descs = t, [list(x) for x in t], descs(t)
        return st.descs

    def xfer(handle):
        st.transfers.append(handle)
        status = st.ts.pop(0) if st.ts else "DONE"
        if hasattr(handle, "args") and status in ("PROC", "DONE"):
            op, local, remote, _, _ = handle.args
            src, dst = (local, remote) if op == "WRITE" else (remote, local)
            for left, right in zip(src.tensors, dst.tensors):
                right[:] = left
        return status

    def dial(name, val=None):
        return after(None, None, err.get(name), val)

    def clean(name):
        return lambda val: after(ev, (name, val), err.get(name))

    ag.register_memory.side_effect = reg
    ag.get_agent_metadata.side_effect = lambda: dial("get_agent_metadata", st.meta)
    ag.add_remote_agent.side_effect = lambda r: dial(
        "add_remote_agent", (st.remotes.append(r.decode()), r)[1]
    )
    for n in ("remove_remote_agent", "deregister_memory", "release_xfer_handle"):
        getattr(ag, n).side_effect = clean(n)
    ag.get_serialized_descs.side_effect = lambda d: (st.serial.append(d), d)[1]
    ag.deserialize_descs.side_effect = lambda d: d
    init = lambda *a: (
        st.init.append(a),
        st.handles.append(h := types.SimpleNamespace(args=a)),
        h if st.handle is DEFAULT else st.handle,
    )[2]
    ag.initialize_xfer.side_effect = init
    ag.transfer.side_effect = xfer
    ag.check_xfer_state.side_effect = lambda h: (
        st.checks.append(h),
        st.xs.pop(0) if st.xs else "DONE",
    )[1]
    ag.check_remote_xfer_done.side_effect = lambda p, u: (
        st.remote_calls.append((p, u)),
        st.rs.pop(0) if st.rs else True,
    )[1]
    return ag


def args_for(role, op, iters=1, threads=1, device="cpu"):
    raw = (
        f"--role {role} --operation {op} --device {device} --iters {iters} "
        f"--threads {threads} --num-blocks 1 --num-layers 1 --block-size 2 "
        "--hidden-dim 2 --host 127.0.0.1 --port 5555"
    )
    return _bm.parse_args(raw.split())


def dataset(role, op):
    return _bm.create_dataset(role, op, "cpu", 1, 1, 2, 2)


def teardown(handle, desc, peer="peer-abc123-0"):
    head = [("release_xfer_handle", handle), ("deregister_memory", desc)]
    return head + [("remove_remote_agent", peer), ("socket.close",), ("context.term",)]


def run_pair(env, op):
    return _bm.start_agent_pair(
        env.agent_name, "cpu", op, env.uid, env.args, threading.Barrier(1)
    )


def install_modules():
    sys.modules.update({"torch": FAKE_TORCH, "zmq": FAKE_ZMQ, "nixl": FAKE_NIXL})
    sys.modules["nixl._api"] = FAKE_NIXL_API


def restore_modules():
    for n, v in ORIGINALS.items():
        if v is MISSING:
            sys.modules.pop(n, None)
        else:
            sys.modules[n] = v
    parent = sys.modules.get("benchmarks")
    if parent is not None:
        if PACKAGE_BENCHMARK is MISSING:
            parent.__dict__.pop("benchmark", None)
        else:
            parent.__dict__["benchmark"] = PACKAGE_BENCHMARK


def tearDownModule():
    restore_modules()
    sys.path[:] = SYS_PATH


def raises(test, exc, fn, *args, match="", **kwargs):
    with test.assertRaisesRegex(exc, match):
        fn(*args, **kwargs)


FAKE_ZMQ = types.SimpleNamespace(PAIR=1, LINGER=2, Context=context)
FAKE_NIXL_API = types.SimpleNamespace(nixl_agent=object)
FAKE_NIXL = types.SimpleNamespace(_api=FAKE_NIXL_API)
install_modules()
IMPORT_CWD, CWD = tempfile.mkdtemp(prefix="benchmark-import-"), os.getcwd()
os.chdir(IMPORT_CWD)
try:
    from benchmarks import benchmark as _bm
finally:
    os.chdir(CWD)
IMPORTED = (sorted(os.listdir(IMPORT_CWD)), len(_bm.logger.handlers))
shutil.rmtree(IMPORT_CWD, ignore_errors=True)


@contextmanager
def pair_env(role, op, incoming=None, iters=1, **opts):
    uid, ev, ticks = "abc123-0", [], itertools.count(1)
    sock = socket(incoming or [], ev, opts.get("socket_errors"))
    ctx = context(ev, opts.get("term_error"), sock)
    ag = agent(f"{role}-{uid}", ev, opts.get("errors"))
    stack = ExitStack()

    def use(target, **kw):
        stack.enter_context(patch(_bm, target, **kw))

    with stack:
        use("nixl_agent", return_value=ag)
        use("time", new=types.SimpleNamespace(perf_counter=lambda: float(next(ticks))))
        if "setup_error" in opts:
            use("setup_zmq", side_effect=opts["setup_error"])
        else:
            use("setup_zmq", return_value=(sock, ctx))
        if "dataset_error" in opts or "override" in opts:
            use(
                "create_dataset",
                side_effect=opts.get("dataset_error"),
                return_value=opts.get("override"),
            )
        if "xfer_error" in opts:
            use("initialize_xfer_metadata", side_effect=opts["xfer_error"])
        yield types.SimpleNamespace(
            args=args_for(role, op, iters),
            agent_name=f"{role}-{uid}",
            uid=uid,
            agent=ag,
            sock=sock,
            context=ctx,
            events=ev,
        )


def pair_run(test, role, op, incoming=None, exc=None, message="", **opts):
    with pair_env(role, op, incoming, **opts) as env:
        if exc:
            raises(test, exc, run_pair, env, op, match=message)
        else:
            assert run_pair(env, op) > 0.0
    return env


BARRIERS = []


def make_barrier(parties):
    b = REAL_BARRIER(parties)
    b.abort = mock.Mock(wraps=b.abort)
    BARRIERS.append(b)
    return b


def failing_worker(agent_name, device, op, uid, args, barrier):
    assert not agent_name.endswith("-0"), "barrier boom"
    barrier.wait(timeout=1.0)
    return 2.0


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._null_handler = logging.NullHandler()
        _bm.logger.addHandler(cls._null_handler)

    @classmethod
    def tearDownClass(cls):
        _bm.logger.removeHandler(cls._null_handler)

    def setUp(self):
        TORCH_STATE.update(cuda=False, count=0)

    def test_import_and_restore(self):
        assert IMPORTED == ([], 0)
        saved = sys.modules["benchmarks.benchmark"]
        restore_modules()
        try:
            for n, v in ORIGINALS.items():
                assert sys.modules.get(n, MISSING) is v
            if PACKAGE is not None:
                assert sys.modules.get("benchmarks") is PACKAGE
                assert PACKAGE.__dict__.get("benchmark", MISSING) is PACKAGE_BENCHMARK
        finally:
            install_modules()
            sys.modules["benchmarks.benchmark"] = saved
            if PACKAGE is not None:
                PACKAGE.__dict__["benchmark"] = saved

    def test_validation_dataset_and_args(self):
        vr, vo = _bm.validate_role, _bm.validate_operation
        assert (vr("peer-a"), vr("creator-a")) == ("peer", "creator")
        assert (vo("READ"), vo("WRITE")) == ("READ", "WRITE")
        for fn, bad in [(vr, "xpeer-a"), (vr, "some-peer-a"), (vo, "COPY")]:
            raises(self, ValueError, fn, bad)
        for role, op in [
            ("creator-a", "WRITE"),
            ("peer-a", "WRITE"),
            ("peer-a", "READ"),
            ("creator-a", "READ"),
        ]:
            assert _bm.is_source(role, op) == (
                role.startswith("peer") != (op == "WRITE")
            )
        _bm.validate_args(args_for("peer", "READ"))
        for role, op, iters in [
            ("peer", "READ", "0"),
            ("peer", "READ", "-1"),
            ("bogus", "READ", "1"),
            ("peer", "COPY", "1"),
        ]:
            args = _bm.parse_args(["--role", role, "--operation", op, "--iters", iters])
            raises(self, ValueError, _bm.validate_args, args)
        for role, op, value, dtype in [
            ("creator-a", "WRITE", 1.0, None),
            ("peer-a", "WRITE", 0.0, None),
            ("peer-a", "READ", 1.0, None),
            ("creator-a", "READ", 0.0, "float16"),
        ]:
            data = _bm.create_dataset(role, op, "cpu", 2, 1, 2, 2, dtype)
            assert all(list(x) == [value] * 8 for x in data)
            assert all(
                x.shape == (1, 2, 2, 2)
                and x.device == "cpu"
                and x.dtype == (dtype or "bfloat16")
                for x in data
            )
        for role, op in (("xpeer-a", "WRITE"), ("creator-a", "COPY")):
            raises(self, ValueError, _bm.create_dataset, role, op, "cpu", 1, 1, 2, 2)
        good = T([1.0] * 8)
        for data, err in [
            ([good], ""),
            ([T([0.0] * 8)], "Block 0 validation failed"),
            ([T([0.0, 2.0] * 4)], "Block 0 validation failed"),
            ([good, T([1.0] * 7 + [0.0])], "Block 1 validation failed"),
        ]:
            if err:
                raises(
                    self, AssertionError, _bm.validate_received_dataset, data, match=err
                )
            else:
                _bm.validate_received_dataset(data)

    def test_setup_and_create_agents(self):
        for role, method in [("peer-a", "bind"), ("creator-a", "connect")]:
            sock, ctx = _bm.setup_zmq("127.0.0.1", 5555, role)
            getattr(sock, method).assert_called_once_with("tcp://127.0.0.1:5555")
            assert not sock.close.called and not ctx.term.called
        for method in ("bind", "connect", "setsockopt"):
            ev = []
            err = {method: OSError(method)}
            ctx = context(ev, sock=socket(events=ev, errors=err))
            with patch(_bm.zmq, "Context", return_value=ctx):
                raises(
                    self,
                    OSError,
                    _bm.setup_zmq,
                    "127.0.0.1",
                    5555,
                    "peer-a" if method == "bind" else "creator-a",
                )
            assert ev == [("socket.close",), ("context.term",)]
        raises(self, ValueError, _bm.setup_zmq, "127.0.0.1", 5555, "xpeer-a")
        for role, remote, peer in [
            ("creator-a", b"peer-a", "peer-a"),
            ("peer-a", b"creator-a", "creator-a"),
        ]:
            sock, ag = socket([remote]), agent(role)
            with patch(_bm, "nixl_agent", return_value=ag):
                res, pname, ds = _bm.create_nixl_agents(role, [T([1.0] * 8)], sock)
            assert res is ag and pname == peer
            assert [list(x) for x in ds.tensors] == [[1.0] * 8]
            calls = [c[0] for c in sock.mock_calls]
            want = ["send", "recv"] if role.startswith("creator") else ["recv", "send"]
            assert (ag.state.remotes, calls) == ([peer], want)
        for role, remote, msg in [
            ("creator-a", b"creator-wrong", "Peer name mismatch for role=creator"),
            ("peer-a", b"peer-wrong", "Peer name mismatch for role=peer"),
        ]:
            for failing in (None, "remove_remote_agent", "deregister_memory"):
                ev = []
                sock = socket([remote], ev)
                err = {failing: RuntimeError("x")} if failing else None
                ag = agent(role, ev, err)
                with patch(_bm, "nixl_agent", return_value=ag):
                    raises(
                        self,
                        AssertionError,
                        _bm.create_nixl_agents,
                        role,
                        [T([1.0] * 8)],
                        sock,
                        match=msg,
                    )
                assert ev == [
                    ("remove_remote_agent", remote.decode()),
                    ("deregister_memory", ag.state.descs),
                ]
        for role, target, method, keeps in [
            ("creator-a", "agent", "get_agent_metadata", False),
            ("creator-a", "socket", "send", False),
            ("creator-a", "socket", "recv", False),
            ("creator-a", "agent", "add_remote_agent", False),
            ("peer-a", "socket", "recv", False),
            ("peer-a", "agent", "add_remote_agent", False),
            ("peer-a", "socket", "send", True),
        ]:
            ev, failures = [], {method: RuntimeError("boom")}
            remote = b"peer-a" if role.startswith("creator") else b"creator-a"
            sock = socket([remote], ev, failures if target == "socket" else None)
            ag = agent(role, ev, failures if target == "agent" else None)
            with patch(_bm, "nixl_agent", return_value=ag):
                raises(
                    self,
                    RuntimeError,
                    _bm.create_nixl_agents,
                    role,
                    [T([1.0] * 8)],
                    sock,
                    match="boom",
                )
            expected = [("remove_remote_agent", remote.decode())] if keeps else []
            assert ev == expected + [("deregister_memory", ag.state.descs)]
        with patch(_bm, "nixl_agent") as factory:
            raises(self, ValueError, _bm.create_nixl_agents, "xpeer-a", [], socket())
        factory.assert_not_called()

    def test_xfer_and_transfer(self):
        for op in ("WRITE", "READ"):
            lv, rv = ([0.0] * 8, [1.0] * 8) if op == "READ" else ([1.0] * 8, [0.0] * 8)
            local, remote = [T(lv)], [T(rv)]
            ld, rd = descs(local), descs(remote)
            ag, sock = agent("creator-abc123-0"), socket([rd])
            handle = _bm.initialize_xfer_metadata(
                "creator-abc123-0", op, ag, "peer-abc123-0", ld, sock
            )
            assert handle is ag.state.handles[0]
            assert ag.state.init == [(op, ld, rd, "peer-abc123-0", "abc123-0")]
            assert [list(local[0]), list(remote[0])] == [lv, rv]
        for bad in (None, 0, ""):
            ag = agent("creator-a")
            ag.state.handle = bad
            raises(
                self,
                RuntimeError,
                _bm.initialize_xfer_metadata,
                "creator-a",
                "WRITE",
                ag,
                "peer-a",
                descs([T([1.0] * 8)]),
                socket([descs([T([1.0] * 8)])]),
                match="initialize transfer handle",
            )
        for inc, err in [([b"START"], ""), ([b"BOGUS"], "unexpected message")]:
            ag, sock, ds = agent("peer-a"), socket(inc), descs([T([1.0] * 8)])
            if not err:
                assert (
                    _bm.initialize_xfer_metadata(
                        "peer-a", "READ", ag, "creator-a", ds, sock
                    )
                    is None
                )
                assert ag.state.serial == [ds]
                assert sock.send.call_args == mock.call(ds)
            else:
                raises(
                    self,
                    RuntimeError,
                    _bm.initialize_xfer_metadata,
                    "peer-a",
                    "READ",
                    ag,
                    "creator-a",
                    ds,
                    sock,
                    match=err,
                )
                sock.send.assert_not_called()
        states = [
            (["PROC"], ["PROC", "DONE"], "", 2),
            (["DONE"], [], "", 0),
            (["ERR"], ["DONE"], "state: ERR", 0),
            (["PROC"], ["PROC", "ERR"], "state: ERR", 2),
            (["BOGUS"], [], "state: BOGUS", 0),
            (["PROC"], ["BOGUS"], "state: BOGUS", 1),
        ]
        for ts, xs, err, checks in states:
            ag, handle = agent(ts=ts, xs=xs), object()
            if err:
                raises(
                    self,
                    RuntimeError,
                    _bm.start_transfer,
                    "creator-abc123-0",
                    ag,
                    handle,
                    "peer-abc123-0",
                    match=err,
                )
            else:
                _bm.start_transfer("creator-abc123-0", ag, handle, "peer-abc123-0")
            assert (ag.state.transfers, len(ag.state.checks)) == ([handle], checks)
        ag = agent(rs=[False, False, True])
        _bm.start_transfer("peer-abc123-0", ag, None, "creator-abc123-0")
        assert (ag.state.remote_calls, ag.state.transfers) == (
            [("creator-abc123-0", b"abc123-0")] * 3,
            [],
        )

    def test_cleanup_helpers(self):
        handle, ds = object(), object()
        with patch(_bm.logger, "exception") as log_exc:
            _bm.cleanup_transfer(None, handle, ds)
        assert not log_exc.called
        both = [("release_xfer_handle", handle), ("deregister_memory", ds)]
        rows = [
            (handle, ds, {}, both),
            (handle, ds, {"release_xfer_handle": RuntimeError("x")}, both),
            (handle, ds, {"deregister_memory": RuntimeError("x")}, both),
            (handle, None, {}, [("release_xfer_handle", handle)]),
            (None, ds, {}, [("deregister_memory", ds)]),
            (None, None, {}, []),
        ]
        for h, d, failures, expected in rows:
            ev = []
            _bm.cleanup_transfer(agent(events=ev, errors=failures), h, d)
            assert ev == expected
        for peer, expected in [
            (None, []),
            ("creator-a", [("remove_remote_agent", "creator-a")]),
        ]:
            ev = []
            ag = agent(events=ev)
            _bm.cleanup_agent(ag, peer)
            assert ev == expected and all(e[1] != ag.state.name for e in ev)
        ev = []
        ag = agent(events=ev, errors={"remove_remote_agent": RuntimeError("x")})
        _bm.cleanup_agent(ag, "peer-a")
        assert ev == [("remove_remote_agent", "peer-a")]
        for name, err in [
            ("socket_none", None),
            ("context_none", None),
            ("close_error", RuntimeError("x")),
            ("term_error", RuntimeError("x")),
        ]:
            ev = []
            if name == "socket_none":
                sock, ctx = None, context(ev)
            elif name == "context_none":
                sock, ctx = socket(events=ev), None
            else:
                sock = socket(
                    events=ev, errors={"close": err} if name == "close_error" else None
                )
                ctx = context(ev, err if name == "term_error" else None)
            with patch(_bm.logger, "exception") as log_exc:
                _bm.cleanup_zmq(sock, ctx)
            if name == "socket_none":
                expected = [("context.term",)]
            elif name == "context_none":
                expected = [("socket.close",)]
            else:
                expected = [("socket.close",), ("context.term",)]
            assert ev == expected
            if name in ("socket_none", "context_none"):
                assert not log_exc.called

    def test_start_agent_pair_flows(self):
        remote = dataset("peer-abc123-0", "READ")
        inc = [b"peer-abc123-0", descs(remote)]
        env = pair_run(self, "creator", "READ", inc, iters=2)
        ag = env.agent
        assert (ag.state.initial, [list(x) for x in ag.state.tensors]) == (
            [[0.0] * 8],
            [[1.0] * 8],
        )
        assert ag.state.init == [
            ("READ", ag.state.descs, inc[1], "peer-abc123-0", "abc123-0")
        ]
        assert sum(c[0] == "transfer" for c in ag.method_calls) == 2
        assert env.events == teardown(ag.state.handles[0], ag.state.descs)
        remote = dataset("peer-abc123-0", "WRITE")
        inc = [b"peer-abc123-0", descs(remote)]
        env = pair_run(self, "creator", "WRITE", inc)
        assert (env.agent.state.initial, [list(x) for x in remote]) == (
            [[1.0] * 8],
            [[1.0] * 8],
        )
        assert env.agent.state.init == [
            ("WRITE", env.agent.state.descs, inc[1], "peer-abc123-0", "abc123-0")
        ]
        for role, op, x in [
            ("peer", "WRITE", [b"creator-abc123-0", b"START"]),
            ("creator", "READ", [b"peer-abc123-0", descs([T([0.0] * 8)])]),
        ]:
            env = pair_run(
                self, role, op, x, AssertionError, "Block 0 validation failed"
            )
            assert env.sock.close.called and env.context.term.called
        for role, op, x in [
            ("peer", "READ", [b"creator-abc123-0", b"START"]),
            ("creator", "WRITE", [b"peer-abc123-0", descs([T([0.0] * 8)])]),
        ]:
            pair_run(self, role, op, x, override=[T([0.0] * 8)])
        for name, opt, exc, msg in [
            ("setup", {"setup_error": OSError("bind failed")}, OSError, "bind failed"),
            ("dataset", {"dataset_error": ValueError("boom")}, ValueError, "boom"),
            (
                "xfer",
                {"xfer_error": RuntimeError("xfer boom")},
                RuntimeError,
                "xfer boom",
            ),
            (
                "nixl",
                {"errors": {"get_agent_metadata": RuntimeError("meta boom")}},
                RuntimeError,
                "meta boom",
            ),
        ]:
            inc = [b"peer-abc123-0", descs([T([1.0] * 8)])]
            env = pair_run(self, "creator", "WRITE", inc, exc, msg, **opt)
            ds = env.agent.state.descs
            if name == "setup":
                expected = []
            elif name == "dataset":
                expected = [("socket.close",), ("context.term",)]
            elif name == "xfer":
                expected = [
                    ("deregister_memory", ds),
                    ("remove_remote_agent", "peer-abc123-0"),
                    ("socket.close",),
                    ("context.term",),
                ]
            else:
                expected = [
                    ("deregister_memory", ds),
                    ("socket.close",),
                    ("context.term",),
                ]
            assert env.events == expected
        inc = [b"peer-abc123-0", descs([T([0.0] * 8)])]
        for failing in (
            "release_xfer_handle",
            "deregister_memory",
            "remove_remote_agent",
            "close",
            "term",
        ):
            failures = (
                {failing: RuntimeError("x")}
                if failing
                in ("release_xfer_handle", "deregister_memory", "remove_remote_agent")
                else None
            )
            sock_err = {"close": RuntimeError("x")} if failing == "close" else None
            term_err = RuntimeError("x") if failing == "term" else None
            env = pair_run(
                self,
                "creator",
                "WRITE",
                inc,
                errors=failures,
                socket_errors=sock_err,
                term_error=term_err,
            )
            assert env.events == teardown(
                env.agent.state.handles[0], env.agent.state.descs
            )

    def test_main_runtime(self):
        hook, created = threading.excepthook, []
        init = logging.FileHandler.__init__
        old = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="benchmark-test-") as tmp:
            os.chdir(tmp)
            try:

                def record(handler, *args, **kwargs):
                    init(handler, *args, **kwargs)
                    created.append(handler)

                with (
                    patch(logging.FileHandler, "__init__", record),
                    patch(_bm, "start_agent_pair", return_value=1.5) as pm,
                ):
                    for _ in range(2):
                        _bm.main(
                            ["--role", "peer", "--operation", "READ", "--device", "cpu"]
                        )
                assert (len(created), pm.call_count) == (2, 2)
                assert all(h.stream is None for h in created)
                assert any(n.endswith(".log") for n in os.listdir(tmp))
                assert isinstance(pm.call_args.args[5], threading.Barrier)
                assert not any(
                    isinstance(h, logging.FileHandler) for h in _bm.logger.handlers
                )
                assert threading.excepthook is hook
                for iters in ("0", "-1"):
                    with (
                        patch(logging, "FileHandler") as hm,
                        patch(_bm, "start_agent_pair", return_value=1.0) as pm,
                    ):
                        raises(
                            self,
                            ValueError,
                            _bm.main,
                            ["--role", "peer", "--operation", "READ", "--iters", iters],
                        )
                    hm.assert_not_called()
                    pm.assert_not_called()
                for exc, kind, msg in [
                    (RuntimeError("worker boom"), RuntimeError, "worker boom"),
                    (KeyboardInterrupt("interrupt"), KeyboardInterrupt, "interrupt"),
                ]:
                    with patch(_bm, "start_agent_pair", side_effect=exc):
                        raises(
                            self,
                            kind,
                            _bm.main,
                            ["--role", "creator", "--operation", "WRITE"],
                            match=msg,
                        )
                BARRIERS.clear()
                with (
                    patch(threading, "Barrier", make_barrier),
                    patch(_bm, "start_agent_pair", side_effect=failing_worker),
                ):
                    raises(
                        self,
                        AssertionError,
                        _bm.main,
                        ["--role", "peer", "--operation", "READ", "--threads", "2"],
                        match="barrier boom",
                    )
                assert BARRIERS[0].abort.call_count >= 1
                assert threading.excepthook is hook
            finally:
                os.chdir(old)
                for handler in _bm.logger.handlers[:]:
                    if isinstance(handler, logging.FileHandler):
                        _bm.logger.removeHandler(handler)
                        handler.close()


if __name__ == "__main__":
    unittest.main()
