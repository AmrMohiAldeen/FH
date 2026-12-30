# Limitations

- Post-quantization accuracy was not evaluated. INT8 and INT16 size results do not establish acceptable model accuracy.
- The C implementation estimates byte footprint and does not emit a compressed stream. End-to-end decompression and bit-for-bit round-trip correctness were not tested in this run.
- FPC includes three-bit pattern tags; BDI mode-selector metadata is omitted. Oracle BDI/FPC selector and framing overhead are omitted.
- Per-tensor quantization scale metadata, tensor shape/index metadata, container headers and alignment beyond measured block padding are not included.
- Activations were captured from 100 deterministic CIFAR-10 test inputs. Results may differ for other datasets, batch sizes or distribution shifts.
- Module hooks do not directly capture functional nonlinearities without `nn.Module` objects.
- Activation totals are observed tensor volume, not peak live memory. Tensor lifetimes and reuse were not modeled.
- No encode/decode latency, throughput, bandwidth, power or energy measurements were collected.
- No hardware speed or energy conclusion follows from the footprint measurements alone.
- The combined weights + activations quantity is a derived comparison index, not a directly measured hardware memory quantity.
