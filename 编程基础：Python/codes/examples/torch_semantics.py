"""CPU checks require torch; CUDA inspection is conditional, never a benchmark."""

import numpy as np
import torch


def main() -> None:
    source = torch.tensor([1.0, 2.0], requires_grad=True)
    copied = source.clone()
    detached = source.detach()
    independent = source.detach().clone()
    assert copied.data_ptr() != source.data_ptr() and copied.requires_grad
    assert detached.data_ptr() == source.data_ptr() and not detached.requires_grad
    assert independent.data_ptr() != source.data_ptr() and not independent.requires_grad
    copied.sum().backward()
    assert source.grad.tolist() == [1.0, 1.0]
    with torch.inference_mode():
        assert not (source * 2).requires_grad
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    shared = torch.from_numpy(array)
    shared[0, 0] = 10
    assert array[0, 0] == 10
    np.testing.assert_array_equal(shared.numpy(), array)
    print(
        {"torch": torch.__version__, "cpu_checks": "passed", "cuda": torch.cuda.is_available()}
    )
    if torch.cuda.is_available():
        print(
            {
                "allocated": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
            }
        )


if __name__ == "__main__":
    main()
