"""Unary gRPC transport using standard protobuf Struct messages."""

from concurrent.futures import ThreadPoolExecutor

import grpc
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Struct


def serve(service, host, port):
    def rerank(message, context):
        try:
            request = MessageToDict(message)
        except (ValueError, RecursionError):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "invalid ranking request")

        k = request.get("top_k")
        if isinstance(k, float) and k.is_integer():
            request["top_k"] = int(k)

        try:
            return ParseDict(service(request), Struct())
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        except Exception:
            context.abort(grpc.StatusCode.INTERNAL, "ranking failed")

    method = grpc.unary_unary_rpc_method_handler(
        rerank,
        request_deserializer=Struct.FromString,
        response_serializer=Struct.SerializeToString,
    )
    with ThreadPoolExecutor(max_workers=8) as workers:
        server = grpc.server(workers)
        server.add_generic_rpc_handlers(
            (grpc.method_handlers_generic_handler("barnardia.v1.Reranker", {"Rerank": method}),)
        )
        if not server.add_insecure_port(f"{host}:{port}"):
            raise OSError("could not bind the gRPC address")
        server.start()
        try:
            server.wait_for_termination()
        finally:
            server.stop(0).wait()
