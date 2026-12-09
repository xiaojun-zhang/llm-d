# SGLang CPU and GPU Encode + GPU PD Profile

This profile extends the [common E-disaggregation guide](../README.md) with an SGLang E/PD deployment that runs Encode workers on the host CPUs (Intel Xeon with AMX) and on a GPU, with the llm-d Router choosing the Encode worker of each request by device class.

## Overview

The reference deployment serves `Qwen/Qwen3-VL-8B-Instruct` with one NVIDIA GPU Encode worker, four CPU Encode workers (one per NUMA node), and four NVIDIA GPU PD workers. It follows the topology of the LMSYS [Heterogeneous CPU + GPU EPD Disaggregation](https://www.lmsys.org/blog/2026-06-01-hetero-epd) study, where vision encoding on otherwise idle host CPUs relieves the GPU Encode worker.

This differs from the [SGLang XPU Encode + GPU PD profile](./sglang-xpu-encode-gpu-pd.md):

* The llm-d Router selects one Encode worker for each multimodal request, in addition to the PD worker.
* The Router keeps the CPU Encode workers as candidates only while their share of the in-flight requests stays below a configured ratio to the GPU Encode worker's.
* The PD worker sends all media items of a request to the Encode worker that the Router named, instead of dividing them across its `--encoder-urls`.

Text-only requests skip the Encode workers.

> [!IMPORTANT]
> Router-selected Encode workers need two components that are not part of a release:
>
> * the llm-d Router `device-aware-weighted-filter` plugin, in the `ghcr.io/llm-d/llm-d-router-endpoint-picker:main` image that the router values select; and
> * an SGLang PD image that supports `SGLANG_ENCODER_ROUTING_HEADER` (see [Image Provenance](#image-provenance)).
>
> A PD image without that support ignores the variable and divides each request's media items across all Encode workers, so that every request waits for the CPU Encode workers. In validation, this division served fewer requests per second than the same deployment without CPU Encode workers: slightly fewer with an L40S GPU Encode worker, and about a third as many with an H200 GPU Encode worker.

## Reference Configuration

| Setting | Value |
| --- | --- |
| Model | `Qwen/Qwen3-VL-8B-Instruct` |
| Topology | 1 GPU Encode + 4 CPU Encode + 4 PD |
| CPU Encode worker | 32 CPUs and 64 GiB per replica, bound to one NUMA node, vision attention `amx_attn` |
| GPU Encode worker | 1 NVIDIA GPU |
| PD workers | 1 NVIDIA GPU each, TP=1 |
| Validated hardware | 5 NVIDIA L40S GPUs and 2 Intel Xeon 6747P CPUs (4 NUMA nodes) in one node |
| Encoder discovery | Static StatefulSet DNS names in `--encoder-urls` on the PD workers; the Router discovers the same pods by label |
| Encode selection | llm-d Router `device-aware-weighted-filter`, `acceleratorToCPURatio: 6` |
| Embedding transfer | SGLang `zmq_to_scheduler` |

> [!NOTE]
> The PD workers use `--disable-radix-cache` so that benchmark comparisons with random images are free of prefix cache effects. Remove this option for workloads that benefit from prefix reuse.

The Encode StatefulSets and the headless `encode` Service provide these stable endpoints:

```text
encode-gpu-0.encode:8000
encode-cpu-0.encode:8000
encode-cpu-1.encode:8000
encode-cpu-2.encode:8000
encode-cpu-3.encode:8000
```

## Architecture

```text
Client -> Proxy -> llm-d Router -> GPU PD worker (x-llm-d-encoder-hosts-ports: <Encode pod IP>:8000)
                                      |
                                      +-- HTTP encode work, all media items --> the selected Encode worker
                                      |                                         (GPU, or CPU on one NUMA node)
                                      +<-------------- ZMQ embeddings -----------+
                                      |
                                      +-- prefill + decode --> Response
```

1. The decode scheduling profile selects a PD worker with the queue and KV-cache utilization scorers.
2. For a multimodal request, the encode scheduling profile selects one Encode worker: `encode-filter` keeps the Encode workers, `device-aware-weighted-filter` keeps either the CPU class or the GPU class, and `active-request-scorer` with `max-score-picker` picks the least-loaded worker of that class.
3. The Router names the selected Encode worker in the `x-llm-d-encoder-hosts-ports` request header as `<pod IP>:8000`, replacing any value the client sent.
4. The PD worker reads the header named by `SGLANG_ENCODER_ROUTING_HEADER`, matches it against its `--encoder-urls`, whose host names it resolves, and sends all media items of the request to that Encode worker. A header that names none of the `--encoder-urls` leaves the request with the division across all Encode workers.
5. The Encode worker sends the embeddings to the PD scheduler through `zmq_to_scheduler`, and the PD worker runs prefill and decode.

### Device-Aware Encode Selection

With `C` CPU Encode workers, `A` GPU Encode workers, and ratio `R` (`acceleratorToCPURatio`), the filter keeps the CPU class while the CPU class has fewer in-flight requests than `GPU in-flight requests * C / (R * A)`, in integer arithmetic. An idle pool starts on the GPU class. A request counts as in flight on its Encode worker from its selection until its response completes. This is the budget of the Dynamo device-aware encoder router, where `DYN_ENCODER_CUDA_TO_CPU_RATIO` sets `R`. The LMSYS study uses `R = 12`, and the reference configuration `R = 6`; [Tuning](#tuning) explains the choice.

Under sustained load each CPU Encode worker carries `1/R` of the in-flight requests of the GPU Encode worker, so the CPU class holds `C / (R * A + C)` of the in-flight requests: two fifths with the reference configuration. With requests sent one at a time, the GPU Encode worker serves all of them; with `R = 6` and four CPU Encode workers, a CPU Encode worker receives a request only while the GPU Encode worker has at least two requests in flight.

## Manifest Composition

The profile composes the shared headless Service with one StatefulSet per Encode device class and the default single-host PD recipe:

```text
modelserver/hetero/sglang/
|-- common/
|   |-- kustomization.yaml
|   |-- encode-service.yaml
|   |-- cpu-encoder/
|   |   |-- kustomization.yaml
|   |   `-- encode-statefulset.yaml
|   `-- gpu-encoder/
|       |-- kustomization.yaml
|       `-- encode-statefulset.yaml
`-- e-pd/
    `-- cpu-gpu-encode-gpu-pd/
        |-- kustomization.yaml
        `-- patch-pd.yaml
```

Guide, model, and engine labels are shared by all workloads. Accelerator and role labels remain workload-specific:

| Workload | Accelerator variant | Accelerator vendor | Engine | Role |
| --- | --- | --- | --- | --- |
| CPU Encode | `cpu` | `intel` | `sglang` | `encode` |
| GPU Encode | `gpu` | `nvidia` | `sglang` | `encode` |
| PD | `gpu` | `nvidia` | `sglang` | `decode` |

The `device-aware-weighted-filter` identifies CPU Encode workers by the `llm-d.ai/accelerator-variant: cpu` label.

The CPU Encode container binds SGLang to the physical cores and the memory of one NUMA node with `numactl`, with one OpenMP thread per physical core up to the CPU limit, and passes the container arguments to SGLang. When the pod's CPUs lie in one NUMA node, as with the kubelet static CPU Manager policy and NUMA alignment, it uses that node. Otherwise the replicas take the NUMA nodes in turn by StatefulSet ordinal. The container log names the binding on its first line, for example `NUMA node 1: 16 OpenMP threads on CPUs [...]`.

## Select This Profile

Complete the repository checkout and common environment setup in [Prerequisites](../README.md#prerequisites), then set:

```bash
export RELEASE_NAME="sglang-cpu-gpu-encode-gpu-pd"
export NAMESPACE="llm-d-sglang-cpu-gpu-e-pd"
export MODEL_NAME="Qwen/Qwen3-VL-8B-Instruct"
export TOPOLOGY="e-pd"
export ROUTER_VALUES="${REPO_ROOT}/guides/${GUIDE_PATH}/router/sglang/e-pd-device-aware.values.yaml"
export MODEL_SERVER_PATH="${REPO_ROOT}/guides/${GUIDE_PATH}/modelserver/hetero/sglang/e-pd/cpu-gpu-encode-gpu-pd"
export MONITORING_COMPONENT="monitoring"
export ROUTER_INFERENCE_POOL_CREATE="false"
```

`TOPOLOGY` selects the accelerator values file that the common router installation layers on top of `ROUTER_VALUES`; for `ACCELERATOR=gpu` that file sets nothing.

After setting these variables, finish the [common prerequisites](../README.md#complete-common-prerequisites), then use the common [installation instructions](../README.md#installation-instructions), [verification workflow](../README.md#verification), and [cleanup command](../README.md#cleanup). In standalone mode, EPP discovers the PD and Encode pods directly through `router.modelServers.matchLabels`, so this profile does not create an `InferencePool`. Gateway mode still requires an `InferencePool` and the corresponding Kubernetes permissions.

## Cluster Requirements

The cluster must provide:

* at least five schedulable NVIDIA GPUs exposed as `nvidia.com/gpu`: four for the PD workers and one for the GPU Encode worker;
* Intel Xeon CPUs with AMX (4th Gen Xeon Scalable or later) on the nodes that run the CPU Encode workers, with 32 allocatable CPUs and 64 GiB of memory for each CPU Encode worker;
* a namespace whose Pod Security admission allows the `SYS_NICE` capability, which the CPU Encode workers add so that `numactl` can set the memory policy; the `baseline` and `restricted` Pod Security Standards do not allow it;
* pod-to-pod connectivity from the PD workers to Encode port 8000 and from the Encode workers to dynamic ZMQ receive ports on the PD pods;
* outbound access to Hugging Face Hub from the model-server pods unless the model is available from a local cache; and
* outbound access from Encode workers to remote media URLs used in requests, unless clients use data URLs or cluster-local media URLs.

For CPU Encode workers with exclusive cores and local memory, configure the kubelet on those nodes with the `static` [CPU Manager policy](https://kubernetes.io/docs/tasks/administer-cluster/cpu-management-policies/), the `single-numa-node` [Topology Manager policy](https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/), and optionally the `Static` [Memory Manager policy](https://kubernetes.io/docs/tasks/administer-cluster/memory-manager/).
The CPU Encode workers request equal integer CPUs and memory, so they run in the Guaranteed QoS class that these policies require. Without these policies, the CPU Encode workers share the node's CPUs with other pods.

The CPU Encode workers prefer the nodes that run PD workers, because each image's embeddings reach the PD worker over TCP. Size the CPU requests and limits of `statefulset/encode-cpu` to fit in one NUMA node of those nodes, and set its replica count to the number of NUMA nodes that serve as Encode workers; [Tuning](#tuning) lists the related changes.

Verify the accelerator resources before installation:

```bash
if kubectl auth can-i list nodes >/dev/null 2>&1; then
  kubectl get nodes \
    -o custom-columns='NAME:.metadata.name,NVIDIA_GPUS:.status.allocatable.nvidia\.com/gpu,CPUS:.status.allocatable.cpu'
else
  echo "Skipping node inspection: the current identity cannot list cluster-scoped Node resources."
fi
```

This check is informational. Namespace-scoped users can deploy the profile without permission to read cluster-scoped Node objects.

## Image Provenance

| Role | Image |
| --- | --- |
| GPU PD and GPU Encode | `docker.io/lmsysorg/sglang:v0.5.23` |
| CPU Encode | `docker.io/lmsysorg/sglang:v0.5.23-xeon` |
| llm-d Router EPP | `ghcr.io/llm-d/llm-d-router-endpoint-picker:main` |

The SGLang images come from the shared `gpu-sglang/release` and `cpu-sglang/release` image components. The Encode and PD workers exchange SGLang-internal embedding data, so they must run the same SGLang release.

To run the PD workers on an SGLang image that supports `SGLANG_ENCODER_ROUTING_HEADER`, replace the image of the `modelserver` container of `deployment/decode` in a local overlay. An `images` entry for `docker.io/lmsysorg/sglang` would also replace the CPU Encode image.

<!-- llm-d-cicd:skip start -->
```yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - <path to guides/multimodal-serving/e-disaggregation>/modelserver/hetero/sglang/e-pd/cpu-gpu-encode-gpu-pd
patches:
  - target:
      kind: Deployment
      name: decode
    patch: |-
      - op: replace
        path: /spec/template/spec/containers/0/image
        value: <SGLang image that supports SGLANG_ENCODER_ROUTING_HEADER>
```
<!-- llm-d-cicd:skip end -->

> [!IMPORTANT]
> The profile was validated end to end in the reference topology on one node with NVIDIA L40S GPUs and two Intel Xeon 6747P CPUs, and with three PD workers on one node with NVIDIA H200 GPUs and two Intel Xeon Platinum 8558P CPUs. Both nodes have four NUMA nodes of 24 cores.
>
> Site-local settings supplied placement, GPU allocation through DRA, the model cache, and the EPP image, and turned off EPP metrics authentication. The PD workers ran `docker.io/lmsysorg/sglang:v0.5.23` with SGLang support for `SGLANG_ENCODER_ROUTING_HEADER` applied to its Python sources, and the EPP image was built from the llm-d Router change that adds `device-aware-weighted-filter`. The Encode images and the SGLang arguments other than the model path matched the portable profile.

## Profile Verification

After following the common installation workflow, wait for the workers:

```bash
kubectl rollout status "deployment/${RELEASE_NAME}-epp" \
  -n "${NAMESPACE}" --timeout=10m
kubectl rollout status statefulset/encode-gpu \
  -n "${NAMESPACE}" --timeout=45m
kubectl rollout status statefulset/encode-cpu \
  -n "${NAMESPACE}" --timeout=45m
kubectl rollout status deployment/decode \
  -n "${NAMESPACE}" --timeout=45m
kubectl get pods -n "${NAMESPACE}" -o wide
```

Confirm the NUMA binding of each CPU Encode worker. Each one runs on the physical cores of one NUMA node (`Cpus_allowed_list`), with its memory bound to that node (`bind:<node>`):

```bash
for ordinal in 0 1 2 3; do
  kubectl exec "encode-cpu-${ordinal}" -n "${NAMESPACE}" -c modelserver -- \
    sh -c 'grep Cpus_allowed_list /proc/1/status; grep -o -m1 "bind:[0-9]*" /proc/1/numa_maps'
done
```

Send the multimodal request of the common [verification workflow](../README.md#2-send-test-requests), then confirm that the PD worker sent its media to the Encode worker that the Router selected:

```bash
kubectl logs -l llm-d.ai/role=decode -n "${NAMESPACE}" -c modelserver \
  --since=10m --tail=-1 --prefix \
  | grep 'mm items to 1 encoder(s).*selected by the router'
```

A PD image without router-selected Encode worker support logs `Dispatching 1 mm items to 5 encoder(s)` without the `selected by the router` suffix. The PD worker matches the Router's pod IP against the host names of its `--encoder-urls`, which it resolves when it starts. After an Encode worker restarts with a new pod IP, the requests that name it take the division across all Encode workers until the PD worker resolves the host names again, which a request with an unmatched header starts at most once every 5 seconds, and the PD worker logs `Routed encoder hints ... name no registered encoder`.

To see the device-class decisions, install the Router with `--set router.epp.flags.v=4`; the EPP then logs `Selected endpoint device class` with the in-flight requests of both classes for each multimodal request.

## Tuning

* `acceleratorToCPURatio` approximates how many times faster the GPU Encode worker encodes a request than one CPU Encode worker. It depends on the CPU, the GPU, and the media; compare tail time to first token at nearby values under the target load.
  In the validation, the value closest to that factor did best. On the L40S node, the reference value `6` had the lowest P99 time to first token at every request rate and the highest mean throughput over the rates, compared with `4`, `8`, and `12`. On the H200 node, `16` did better than `8`. [When to Use This Profile](#when-to-use-this-profile) gives the factor of each node.
* To change the number of CPU Encode workers, update the `encode-cpu` replica count, the `--encoder-urls`, and the endpoints of the `wait-for-encoders` init container in `patch-pd.yaml`.
* With the kubelet static CPU Manager policy, a CPU Encode worker runs one OpenMP thread per physical core of its exclusive CPUs: 32 CPUs on a host with two hardware threads per core run 16 threads. Without that policy, it runs one thread on each physical core of its NUMA node, up to its CPU limit.

## When to Use This Profile

This profile is intended for workloads where:

* requests contain several or high-resolution images;
* multimodal encoding on the GPU Encode workers limits time to first token or throughput; and
* the GPU nodes have Xeon CPUs with AMX that are otherwise idle.

Performance gains are model-, hardware-, and workload-dependent. The validation used the requests of the LMSYS study: eight 1920x1080 images, 128 input tokens, and 256 output tokens each, at 1 to 2 requests per second.

* An L40S GPU Encode worker encoded a request about five times faster than a CPU Encode worker on one NUMA node of a Xeon 6747P. This profile served 1.4 to 1.5 times the requests per second of the same deployment without CPU Encode workers, with 1.6 to 1.8 times lower P99 time to first token. With the study's ratio of 12, it served about 1.2 times the requests per second, with 1.2 to 1.3 times lower P99 time to first token.
* An H200 GPU Encode worker encoded a request about 17 times faster than a CPU Encode worker on one NUMA node of a Xeon Platinum 8558P. With `acceleratorToCPURatio` 8 and 16, the CPU Encode workers gave no consistent gain.

Compare this deployment with GPU-only Encode workers using a representative workload before production use.

## Limitations

* This is a fixed example for `Qwen/Qwen3-VL-8B-Instruct`; it does not establish support or a performance benefit for other models or workloads.
* Encoder membership is static. Changing a StatefulSet replica count also requires updating the PD workers' `--encoder-urls`.
* The Router selects an Encode worker only for requests whose media it detects, such as OpenAI-compatible Chat Completions. Other multimodal requests, such as SGLang `/generate` requests with `image_data`, take the division across all Encode workers.
* The Router counts in-flight requests per EPP replica. The chart runs one EPP replica.
* `SGLANG_ENCODER_ROUTING_HEADER` applies to SGLang's Python HTTP server; the Rust HTTP server (`SGLANG_RUST_SERVER=1`) does not read it.
* A forward on a CPU Encode worker blocks its HTTP server, so the Encode workers have TCP probes and the PD workers run without encoder health checks (`SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL=0`). A PD worker does not detect an unresponsive Encode worker.
* When the Router is unreachable, the proxy fails open to the pods that `router.modelServers.matchLabels` selects, which include the Encode workers. Requests that reach an Encode worker fail, because Encode workers do not serve the OpenAI API. In Gateway mode, the `InferencePool` selects the Encode workers in the same way.
* Each 1920x1080 image yields about 66 MB of embeddings, which the Encode workers send to the PD workers over TCP. The E-to-PD path does not configure RDMA.
* The Router buffers request bodies up to 32 MiB by default (`--max-request-body-size`), which limits the number of embedded high-resolution images per request.
* The Encode workers expose metrics, but this profile does not include an Encode-specific PodMonitor.
* Hardware sizing, network policy, persistent model caching, autoscaling, and production availability policy remain deployment-specific.

## References

* [Heterogeneous CPU + GPU EPD Disaggregation (LMSYS)](https://www.lmsys.org/blog/2026-06-01-hetero-epd)
* [llm-d Router architecture](https://github.com/llm-d/llm-d-router/blob/main/docs/architecture.md)
* [SGLang EPD disaggregation](https://docs.sglang.io/docs/advanced_features/epd_disaggregation)
* [SGLang CPU servers](https://docs.sglang.io/docs/hardware-platforms/cpu_server)
