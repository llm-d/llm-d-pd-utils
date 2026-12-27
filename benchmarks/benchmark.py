import argparse
import logging
import secrets
import string
import threading
import time
from datetime import datetime

import torch
import zmq
from nixl._api import nixl_agent

logger = logging.getLogger("benchmark")
ALL_EXCEPTIONS = (BaseException,)


def get_uuid(length: int = 8) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def setup_logging() -> logging.Logger:
    logger.setLevel(logging.INFO)
    log_format = logging.Formatter(
        "%(asctime)s - %(threadName)s - %(levelname)s - %(message)s"
    )
    has_console_handler = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(log_format)
        logger.addHandler(console_handler)
    return logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Nixl")
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to run the benchmark on"
    )
    parser.add_argument(
        "--num-blocks", type=int, default=100, help="Number of blocks to create"
    )
    parser.add_argument(
        "--num-layers", type=int, default=32, help="Number of layers in each block"
    )
    parser.add_argument(
        "--block-size", type=int, default=256, help="Size of each block"
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=1024, help="Hidden dimension of each block"
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="Number of parallel threads to run"
    )
    parser.add_argument(
        "--iters", type=int, default=1, help="Number of transfer iters to run"
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", help="Data type of the blocks"
    )
    parser.add_argument(
        "--role",
        type=str,
        required=True,
        help="Role of the agent ('creator' or 'peer')",
    )
    parser.add_argument(
        "--operation",
        type=str,
        required=True,
        help="Operation to perform ('READ' or 'WRITE')",
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host for ZMQ socket"
    )
    parser.add_argument("--port", type=int, default=5555, help="Port for ZMQ socket")
    return parser.parse_args(argv)


def validate_role(role: str) -> str:
    if role.startswith("peer"):
        return "peer"
    if role.startswith("creator"):
        return "creator"
    raise ValueError(f"Invalid role: {role}")


def validate_operation(operation: str) -> str:
    if operation not in ("READ", "WRITE"):
        raise ValueError(f"Invalid operation: {operation}")
    return operation


def is_source(role: str, operation: str) -> bool:
    normalized_role = validate_role(role)
    normalized_operation = validate_operation(operation)
    if normalized_operation == "WRITE":
        return normalized_role == "creator"
    return normalized_role == "peer"


def validate_args(args: argparse.Namespace) -> None:
    validate_role(args.role)
    validate_operation(args.operation)
    if args.iters <= 0:
        raise ValueError(f"Number of iterations must be positive, got {args.iters}")


def setup_zmq(host: str, port: int, role: str) -> tuple:
    normalized_role = validate_role(role)
    context = zmq.Context()
    zmq_socket = None
    try:
        zmq_socket = context.socket(zmq.PAIR)
        if normalized_role == "peer":
            zmq_socket.bind(f"tcp://{host}:{port}")
        else:
            zmq_socket.connect(f"tcp://{host}:{port}")
            zmq_socket.setsockopt(zmq.LINGER, 0)
    except ALL_EXCEPTIONS:
        cleanup_zmq(zmq_socket, context)
        raise
    logger.info(f"Initialized ZMQ socket(port {port}) for role: {role}")
    return zmq_socket, context


def create_dataset(
    role: str,
    operation: str,
    device: str,
    num_blocks: int = 100,
    num_layers: int = 32,
    block_size: int = 256,
    hidden_dim: int = 1024,
    dtype=None,
) -> list:
    validate_role(role)
    validate_operation(operation)
    resolved_dtype = torch.bfloat16 if dtype is None else dtype
    logger.info(
        f"Creating dataset with {num_blocks} blocks, {num_layers} layers, block_size {block_size}, hidden_dim {hidden_dim}"
    )
    block_shape = (num_layers, 2, block_size, hidden_dim)
    value = 1 if is_source(role, operation) else 0
    dataset = []
    for _ in range(num_blocks):
        dataset.append(
            torch.full(block_shape, value, device=device, dtype=resolved_dtype)
        )
    logger.info(f"Dataset creation completed with {len(dataset)} blocks")
    return dataset


def create_nixl_agents(role: str, tensors: list, zmq_socket) -> tuple:
    normalized_role = validate_role(role)
    logger.info(f"Creating Nixl agent for role: {role}")
    agent = None
    register_descs = None
    peer_name = None
    try:
        agent = nixl_agent(role)
        register_descs = agent.register_memory(tensors)
        local_meta = agent.get_agent_metadata()
        if normalized_role == "creator":
            zmq_socket.send(local_meta)
            remote_meta = zmq_socket.recv()
            peer_name = agent.add_remote_agent(remote_meta).decode("utf-8")
            logger.info(f"Creator added peer: {peer_name}")
            if not peer_name.startswith("peer"):
                raise AssertionError("Peer name mismatch for role=creator")
        else:
            remote_meta = zmq_socket.recv()
            peer_name = agent.add_remote_agent(remote_meta).decode("utf-8")
            logger.info(f"Peer added creator: {peer_name}")
            zmq_socket.send(local_meta)
            if not peer_name.startswith("creator"):
                raise AssertionError("Peer name mismatch for role=peer")
    except ALL_EXCEPTIONS:
        cleanup_agent(agent, peer_name)
        cleanup_transfer(agent, None, register_descs)
        raise
    return agent, peer_name, register_descs


def initialize_xfer_metadata(
    role: str,
    operation: str,
    agent,
    peer_name: str,
    register_descs,
    zmq_socket,
):
    normalized_role = validate_role(role)
    validate_operation(operation)
    logger.info(f"Initializing transfer metadata for {role} with operation {operation}")
    local_xfer_descs = register_descs.trim()
    transfer_handle = None
    if normalized_role == "peer":
        message = zmq_socket.recv().decode("utf-8")
        if message != "START":
            raise RuntimeError(f"{role} received unexpected message: {message}")
        logger.info(f"{role} received START message")
        zmq_socket.send(agent.get_serialized_descs(local_xfer_descs))
    else:
        zmq_socket.send(b"START")
        logger.info(f"{role} sent START message to {peer_name}")
        remote_meta = zmq_socket.recv()
        remote_xfer_descs = agent.deserialize_descs(remote_meta)
        uid = role.split("-", 1)[-1]
        transfer_handle = agent.initialize_xfer(
            operation, local_xfer_descs, remote_xfer_descs, peer_name, uid
        )
        if not transfer_handle:
            raise RuntimeError(f"Failed to initialize transfer handle for {role}")
    return transfer_handle


def start_transfer(role: str, agent, transfer_handle, peer_name: str) -> None:
    normalized_role = validate_role(role)
    logger.info(f"Starting transfer for {role}")
    if normalized_role == "creator":
        state = agent.transfer(transfer_handle)
        while state == "PROC":
            state = agent.check_xfer_state(transfer_handle)
        if state == "DONE":
            logger.info("Transfer finished in creator")
            return
        raise RuntimeError(f"NIXL transfer failed with state: {state}")
    uid = peer_name.split("-", 1)[-1]
    while not agent.check_remote_xfer_done(peer_name, uid.encode("utf-8")):
        continue
    logger.info("Transfer finished in peer")


def validate_received_dataset(dataset: list) -> None:
    for index, block in enumerate(dataset):
        if not bool(torch.all(torch.abs(block - 1) <= 1e-3)):
            raise AssertionError(f"Block {index} validation failed")


def cleanup_transfer(agent, transfer_handle, register_descs) -> None:
    if agent is None:
        return
    if transfer_handle is not None:
        try:
            agent.release_xfer_handle(transfer_handle)
        except Exception:
            logger.exception("Failed to release transfer handle")
    if register_descs is not None:
        try:
            agent.deregister_memory(register_descs)
        except Exception:
            logger.exception("Failed to deregister memory")


def cleanup_agent(agent, peer_name: str | None) -> None:
    if agent is None or peer_name is None:
        return
    try:
        agent.remove_remote_agent(peer_name)
    except Exception:
        logger.exception("Failed to remove remote agent")


def cleanup_zmq(zmq_socket, context) -> None:
    if zmq_socket is not None:
        try:
            zmq_socket.close()
        except Exception:
            logger.exception("Failed to close ZMQ socket")
    if context is not None:
        try:
            context.term()
        except Exception:
            logger.exception("Failed to terminate ZMQ context")


def start_agent_pair(
    agent_name: str,
    device: str,
    op: str,
    uid: str,
    args: argparse.Namespace,
    start_barrier: threading.Barrier,
) -> float:
    validate_args(args)
    validate_operation(op)
    logger.info(
        f"Starting nixl agent pair {agent_name} on {device} with operation {op}"
    )
    port_index = int(uid.split("-")[-1])
    agent = None
    register_descs = None
    transfer_handle = None
    peer_name = None
    zmq_socket = None
    context = None
    try:
        zmq_socket, context = setup_zmq(args.host, args.port + port_index, agent_name)
        dataset = create_dataset(
            agent_name,
            op,
            device,
            num_blocks=args.num_blocks,
            num_layers=args.num_layers,
            block_size=args.block_size,
            hidden_dim=args.hidden_dim,
            dtype=getattr(torch, args.dtype),
        )
        agent, peer_name, register_descs = create_nixl_agents(
            agent_name, dataset, zmq_socket
        )
        start = time.perf_counter()
        transfer_handle = initialize_xfer_metadata(
            agent_name,
            op,
            agent,
            peer_name,
            register_descs,
            zmq_socket,
        )
        end = time.perf_counter()
        logger.info(f"Time to initialize transfer metadata: {end - start:.2f} seconds")
        start_barrier.wait()
        size = dataset[0].numel() * dataset[0].element_size() * len(dataset) / 1e9
        transfer_speed = 0.0
        for iteration in range(args.iters):
            start = time.perf_counter()
            start_transfer(agent_name, agent, transfer_handle, peer_name)
            end = time.perf_counter()
            transfer_time = end - start
            transfer_speed = size / transfer_time
            logger.info(f"Round {iteration}: Transfer speed: {transfer_speed:.2f} GB/s")
        if not is_source(agent_name, op):
            validate_received_dataset(dataset)
            logger.info("Passed correctness check!")
        return transfer_speed
    finally:
        cleanup_transfer(agent, transfer_handle, register_descs)
        cleanup_agent(agent, peer_name)
        cleanup_zmq(zmq_socket, context)
        logger.info(f"Agent pair {agent_name} completed")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_args(args)
    setup_logging()
    log_format = logging.Formatter(
        "%(asctime)s - %(threadName)s - %(levelname)s - %(message)s"
    )
    file_handler = logging.FileHandler(
        f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)
    try:
        devices = []
        if args.device == "cpu":
            devices = ["cpu"]
        elif torch.cuda.is_available():
            logger.info(f"CUDA is available with {torch.cuda.device_count()} device(s)")
            for i in range(torch.cuda.device_count()):
                devices.append(f"cuda:{i}")
        else:
            logger.warning("CUDA is not available, falling back to CPU")
            devices = ["cpu"]

        logger.info(f"Starting benchmark with {args.threads} threads")
        logger.info(f"Using devices: {devices}")

        start_barrier = threading.Barrier(args.threads)
        bandwidths = []
        bandwidths_lock = threading.Lock()
        errors = []
        errors_lock = threading.Lock()

        def start_agents_test(agent_name: str, device: str, op: str, uid: str) -> None:
            try:
                transfer_speed = start_agent_pair(
                    agent_name, device, op, uid, args, start_barrier
                )
            except ALL_EXCEPTIONS as exc:
                with errors_lock:
                    errors.append(exc)
                start_barrier.abort()
                return
            with bandwidths_lock:
                bandwidths.append(transfer_speed)

        threads = []
        for i in range(args.threads):
            agent_name = f"{args.role}-{get_uuid()}-{i}"
            uid = f"{get_uuid()}-{i}"
            thread = threading.Thread(
                target=start_agents_test,
                args=(agent_name, devices[i % len(devices)], args.operation, uid),
                name=f"AgentPair-{i}",
            )
            threads.append(thread)

        for thread in threads:
            thread.start()
            logger.info(f"Started thread {thread.name}")

        for thread in threads:
            thread.join()
            logger.info(f"Thread {thread.name} completed")

        if errors:
            raise errors[0]

        total_speed = sum(bandwidths)
        average_speed = total_speed / len(bandwidths) if bandwidths else 0.0
        logger.info("All threads completed successfully")
        logger.info(f"Total transfer speed across all threads: {total_speed:.2f} GB/s")
        logger.info(f"Average transfer speed per thread: {average_speed:.2f} GB/s")
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
